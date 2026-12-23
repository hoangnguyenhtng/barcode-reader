"""Isolated, lazy integration of the existing Data Matrix recovery algorithms.

The original module and its public functions are never monkey-patched. An isolated
module instance receives the compatibility adapter, a bounded PSF cache and a
per-call RS cache. This keeps previously implemented hard-image algorithms usable.
"""
from __future__ import annotations

from collections import OrderedDict
import importlib.util
from pathlib import Path
import sys
import threading
import time

from .runtime import ACTIVE_CALL, check_budget
from .zxing_adapter import decode_legacy_zxing


_LOCK = threading.Lock()
_ENGINES = {}


def recover_user_roi(engine, image, config, state, trace):
    """Screen the user's complete crop before a detector can cut it into fragments.

    All views are derived from this crop. The existing grid decoder still owns
    geometry refinement, deconvolution, ECC and independent verification.
    """
    dm_enabled = any(name.upper() in {"DATAMATRIX", "ALL"} for name in config.formats)
    if config.max_level < 8 or not config.enable_grid_resampling or not dm_enabled:
        return None
    height, width = image.shape[:2]
    orientation = "vert" if height > width * 1.15 else "horiz" if width > height * 1.15 else "iso"
    remaining = state.deadline - time.perf_counter()
    if remaining <= 0:
        state.check()
    screen_deadline = time.monotonic() + min(6.0, remaining * 0.20)

    def views():
        yield "full", image, (False, False, False, False)
        # A broad ROI may include a carrier's triangle or outer frame. Reuse its
        # bounded, image-based core detector, without ever reading outside the ROI.
        for name, view, touches in engine._crop_carrier_core(image, True)[:1]:
            yield name, view, touches

    for name, view, touches in views():
        state.check()
        if time.monotonic() >= screen_deadline:
            break
        screen = engine._screen_roi_for_level8(view, config, pad_orient=orientation,
                                               touches_frame=touches, deadline=screen_deadline)
        if screen is None:
            continue
        top = screen["ranked_ns"][0]
        # Require both strong border evidence and a timing pattern. A triangle
        # can score well as a box while failing the actual module timing check.
        if screen["box"]["box_score"] < 2.2 or top["score"] < 0.65 or top["tim"] < 0.50:
            continue
        trace.append(f"user_roi:{name}:{orientation}:N={top['symbol_n']}:tim={top['tim']:.2f}")
        remaining = state.deadline - time.perf_counter()
        recovery_deadline = time.monotonic() + remaining * 0.80
        recovered = engine._run_level8_9_on_screened(screen, config, recovery_deadline, trace)
        if recovered is not None and recovered.ok:
            recovered.method = f"user_roi:{name}:{recovered.method}"
            return recovered
    return None


class _ArrayCache(OrderedDict):
    def __init__(self, max_bytes: int = 96 * 1024 * 1024):
        super().__init__()
        self.max_bytes = max_bytes
        self.total_bytes = 0
        self.sizes = {}

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        size = sum(getattr(item, "nbytes", 0) for item in value)
        if key in self:
            self.total_bytes -= self.sizes.pop(key)
            super().__delitem__(key)
        if size > self.max_bytes:
            return
        while self and self.total_bytes + size > self.max_bytes:
            old_key, _ = super().popitem(last=False)
            self.total_bytes -= self.sizes.pop(old_key)
        super().__setitem__(key, value)
        self.sizes[key] = size
        self.total_bytes += size


def get_engine(*, accelerated=True):
    if accelerated in _ENGINES:
        return _ENGINES[accelerated]
    with _LOCK:
        if accelerated in _ENGINES:
            return _ENGINES[accelerated]
        path = Path(__file__).resolve().parents[1] / "read_code_final.py"
        name = "_modern_reader_recovery_engine" if accelerated else "_compatible_barcode_engine"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load recovery engine: {path}")
        engine = importlib.util.module_from_spec(spec)
        sys.modules[name] = engine
        try:
            spec.loader.exec_module(engine)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        engine._decode_zxing_all = decode_legacy_zxing
        if not accelerated:
            _ENGINES[accelerated] = engine
            return engine
        from .ecc import install
        install(engine)
        from .deconvolution import install as install_deconvolution
        install_deconvolution(engine)
        engine._PSF_DESIGN_CACHE = _ArrayCache()
        original_rs = engine._rs_decode_errors_erasures

        def cached_rs(message, nsym, erase_pos=None):
            check_budget()
            state = ACTIVE_CALL.get()
            if state is None:
                return original_rs(message, nsym, erase_pos)
            key = (nsym, tuple(message), tuple(() if erase_pos is None else erase_pos))
            if key in state.rs_cache:
                state.metrics["rs_cache_hits"] = state.metrics.get("rs_cache_hits", 0) + 1
                return state.rs_cache[key]
            state.metrics["rs_evaluations"] = state.metrics.get("rs_evaluations", 0) + 1
            result = original_rs(message, nsym, erase_pos)
            if len(state.rs_cache) >= 4096:
                state.rs_cache.popitem(last=False)
            state.rs_cache[key] = result
            return result

        engine._rs_decode_errors_erasures = cached_rs
        # Check deadlines inside numerical optimizers as well as between stages.
        original_minimize = engine.minimize

        def budgeted_minimize(fun, *args, **kwargs):
            def objective(*values):
                check_budget()
                return fun(*values)
            return original_minimize(objective, *args, **kwargs)

        engine.minimize = budgeted_minimize
        original_pads = engine._fast_locate_pad_cores

        def cached_pads(image, is_color=True, max_pads=2):
            state = ACTIVE_CALL.get()
            if state is not None and state.image is not None and state.pads is not None:
                same_pixels = (image.shape == state.image.shape and image.strides == state.image.strides
                               and image.__array_interface__["data"][0] == state.image.__array_interface__["data"][0])
                if same_pixels:
                    return state.pads[:max_pads]
            return original_pads(image, is_color=is_color, max_pads=max_pads)

        engine._fast_locate_pad_cores = cached_pads
        from .localization import install_recovery_localization
        install_recovery_localization(engine)
        _ENGINES[accelerated] = engine
        return engine
