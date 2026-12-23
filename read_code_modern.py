from __future__ import annotations

# Limit nested native parallelism for CLI/process pools, not for library importers.
if __name__ == "__main__":
    import os
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_name, "1")

from modern_reader import CodeReader, DecodeResult, Detection, ReaderConfig, read_code, read_code_detailed
from modern_reader.batch import read_many

__all__ = ["CodeReader", "ReaderConfig", "DecodeResult", "Detection", "read_code", "read_code_detailed", "read_many"]

if __name__ == "__main__":
    from modern_reader.cli import main
    raise SystemExit(main())
