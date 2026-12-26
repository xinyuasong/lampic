__version__ = "0.7.11"

# macOS: load PyAV and OpenCV together once, without their harmless duplicate-class warning (see _quiet)
from . import _quiet  # noqa: E402,F401
