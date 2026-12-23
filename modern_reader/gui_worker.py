"""Cancellable, bounded worker processes for the desktop application.

Workers only read images. The controller publishes plain events; only the Tk
thread updates widgets or writes exported results. Cancel terminates isolated
readers, so a native decoder cannot leave the interface waiting for its timeout.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, replace
import multiprocessing as mp
import queue
import threading
import time

from .models import DecodeResult, ReaderConfig


@dataclass(frozen=True)
class DecodeTask:
    id: str
    path: str
    roi: tuple[int, int, int, int] | None = None


def _worker(tasks, events, configuration):
    try:
        import cv2
        from .reader import CodeReader, normalize_input
        cv2.setNumThreads(1)
        config = ReaderConfig(**configuration)
        readers = {False: CodeReader(config), True: CodeReader(replace(config, multi_code_policy="all"))}
        while True:
            group = tasks.get()
            if group is None:
                break
            first = group[0]
            events.put(("started", first.id, None))
            io_started = time.perf_counter()
            try:
                image = normalize_input(first.path)
                load_error = None
            except (ValueError, OSError, TypeError, cv2.error) as exc:
                image, load_error = None, str(exc)
            io_s = time.perf_counter() - io_started
            for index, task in enumerate(group):
                if index:
                    events.put(("started", task.id, None))
                try:
                    result = (DecodeResult(status="invalid_input", diagnostics=[load_error]) if load_error
                              else readers[task.roi is None].read_detailed(image, roi=task.roi))
                except Exception as exc:
                    result = DecodeResult(status="error", diagnostics=[f"{type(exc).__name__}: {exc}"])
                result.timings_ms["file_io"] = io_s * 1000 if index == 0 else 0.0
                result.elapsed_s += io_s if index == 0 else 0.0
                result.metrics["image_reads"] = int(index == 0)
                events.put(("result", task.id, result))
            del image
            events.put(("group_done", first.id, None))
    except Exception as exc:
        events.put(("fatal", None, f"{type(exc).__name__}: {exc}"))


class DecodeSession:
    def __init__(self, events: queue.Queue):
        self.events = events
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, tasks: list[DecodeTask], config: ReaderConfig, workers=2):
        if not tasks:
            raise ValueError("Chưa có ảnh để đọc")
        if workers < 1:
            raise ValueError("Số tiến trình phải lớn hơn 0")
        with self._lock:
            if self.running:
                raise RuntimeError("Một lượt đọc khác đang chạy")
            self._cancel.clear()
            self._thread = threading.Thread(target=self._run, args=(list(tasks), config, workers), daemon=True)
            self._thread.start()

    def cancel(self):
        self._cancel.set()

    def join(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self, tasks, config, workers):
        context = mp.get_context("spawn")
        input_queue = context.Queue(maxsize=workers * 2)
        output_queue = context.Queue()
        processes = []
        active = set()
        grouped = {}
        for task in tasks:
            grouped.setdefault(task.path, []).append(task)
        pending = deque(grouped.values())
        cancelled = False
        failed = False
        try:
            for _ in range(min(workers, len(tasks))):
                process = context.Process(target=_worker, args=(input_queue, output_queue, asdict(config)), daemon=True)
                process.start()
                processes.append(process)
            while pending or active:
                if self._cancel.is_set():
                    cancelled = True
                    break
                while pending and len(active) < len(processes):
                    group = pending.popleft()
                    input_queue.put(group)
                    active.add(group[0].id)
                try:
                    kind, item_id, payload = output_queue.get(timeout=0.1)
                except queue.Empty:
                    dead = [process for process in processes if process.exitcode is not None]
                    if dead:
                        raise RuntimeError("Tiến trình đọc ảnh đã kết thúc bất thường")
                    continue
                if kind == "fatal":
                    raise RuntimeError(payload)
                if kind == "group_done":
                    active.discard(item_id)
                    continue
                self.events.put((kind, item_id, payload))
        except Exception as exc:
            failed = True
            self.events.put(("error", None, str(exc)))
        finally:
            if not cancelled and not failed:
                for _ in processes:
                    input_queue.put(None)
            else:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
            for process in processes:
                process.join(timeout=2.0)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=1.0)
                process.close()
            for channel in (input_queue, output_queue):
                channel.cancel_join_thread()
                channel.close()
            self.events.put(("done", None, {"cancelled": cancelled, "failed": failed}))
