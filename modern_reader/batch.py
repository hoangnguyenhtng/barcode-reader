"""Ordered, memory-bounded batch processing with one reusable reader per worker."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator

from .models import DecodeResult, ReaderConfig


_WORKER_READER = None


def _initialize_worker(config):
    global _WORKER_READER
    import cv2
    from .reader import CodeReader
    cv2.setNumThreads(1)
    _WORKER_READER = CodeReader(ReaderConfig(**config))


def _read_path(path):
    return str(path), _WORKER_READER.read_detailed(path)


def read_many(paths: Iterable[str | Path], *, config: ReaderConfig | None = None,
              workers: int = 1) -> Iterator[tuple[str, DecodeResult]]:
    """Yield results in input order. At most 2*workers images are submitted ahead.

    Paths are sent to processes instead of copying 20 MP pixel arrays over IPC.
    Windows callers using workers>1 must call from an if __name__ == '__main__' block.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    config = config or ReaderConfig()
    if workers == 1:
        from .reader import CodeReader
        reader = CodeReader(config)
        for path in paths:
            yield str(path), reader.read_detailed(path)
        return
    iterator = iter(paths)
    with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_worker,
                             initargs=(asdict(config),)) as executor:
        pending = []
        for _ in range(workers * 2):
            try:
                pending.append(executor.submit(_read_path, next(iterator)))
            except StopIteration:
                break
        while pending:
            future = pending.pop(0)
            yield future.result()
            try:
                pending.append(executor.submit(_read_path, next(iterator)))
            except StopIteration:
                pass
