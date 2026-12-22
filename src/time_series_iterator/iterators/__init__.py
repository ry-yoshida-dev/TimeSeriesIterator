from typing import TYPE_CHECKING, cast

from .image import ImageIterator
from .signal import (
    ArraySignalSource,
    ConcatenatedSignalSource,
    DelimitedTextSignalSource,
    NumpyFileSignalSource,
    SignalFileFormat,
    SignalIterator,
    SignalSource,
)

if TYPE_CHECKING:
    from .video import VideoBackend, VideoIterationParameters, VideoIterator

_VIDEO_NAMES = frozenset({"VideoBackend", "VideoIterationParameters", "VideoIterator"})


def __getattr__(name: str) -> object:
    # The video iterator imports torch, so it loads on first use.
    if name in _VIDEO_NAMES:
        from . import video

        return cast(object, getattr(video, name))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ArraySignalSource",
    "ConcatenatedSignalSource",
    "DelimitedTextSignalSource",
    "ImageIterator",
    "NumpyFileSignalSource",
    "SignalFileFormat",
    "SignalIterator",
    "SignalSource",
    "VideoBackend",
    "VideoIterationParameters",
    "VideoIterator",
]
