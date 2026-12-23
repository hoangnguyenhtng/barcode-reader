"""Modern industrial barcode reader, retaining the original recovery engine."""
from .models import DecodeResult, Detection, ReaderConfig
from .reader import CodeReader, read_code, read_code_detailed

__all__ = ["CodeReader", "ReaderConfig", "DecodeResult", "Detection", "read_code", "read_code_detailed"]
__version__ = "2.0.0"
