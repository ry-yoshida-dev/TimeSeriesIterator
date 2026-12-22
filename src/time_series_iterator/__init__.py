"""
Time series iterator module for handling image, video and numeric signal iteration.

This module provides iterators for time series data including images, videos and
numeric signals, with support for configurable parameters and different indexing schemes.
"""

from typing import TYPE_CHECKING, cast

from .iterator import TimeSeriesIterator
from .iterators import (
    ArraySignalSource,
    ConcatenatedSignalSource,
    DelimitedTextSignalSource,
    ImageIterator,
    NumpyFileSignalSource,
    SignalFileFormat,
    SignalIterator,
    SignalSource,
)
from .parameters import TimeSeriesIterationParameters
from .types import NumericArray, is_tensor
from .utils import IndexBase, SourceType

if TYPE_CHECKING:
    from .iterators import VideoBackend, VideoIterationParameters, VideoIterator

_VIDEO_NAMES = frozenset({"VideoBackend", "VideoIterationParameters", "VideoIterator"})


def __getattr__(name: str) -> object:
    # The video iterator imports torch, so it loads on first use.
    if name in _VIDEO_NAMES:
        from . import iterators

        return cast(object, getattr(iterators, name))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "TimeSeriesIterator",
    "TimeSeriesIterationParameters",
    "ArraySignalSource",
    "ConcatenatedSignalSource",
    "DelimitedTextSignalSource",
    "IndexBase",
    "ImageIterator",
    "NumpyFileSignalSource",
    "SignalFileFormat",
    "SignalIterator",
    "SignalSource",
    "VideoBackend",
    "VideoIterationParameters",
    "VideoIterator",
    "SourceType",
    "NumericArray",
    "is_tensor",
]
