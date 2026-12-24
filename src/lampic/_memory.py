"""Whether an error is the computer's. Apart from the video decoder, so that the light install, without OpenCV, can ask."""
from __future__ import annotations

import errno


def out_of_memory(e: BaseException) -> bool:
    """E says that this computer is short of memory, which says nothing about the video. PyAV, OpenCV and Windows each
    have their own way."""
    return (isinstance(e, MemoryError) or getattr(e, "errno", None) == errno.ENOMEM or getattr(e, "winerror", None) in (8, 14, 1455)
            or "Insufficient memory" in str(e) or "Cannot allocate memory" in str(e))
