from __future__ import annotations

import math
from typing import Self, override

import numpy as np
from id_manager import IDManager
from video_handler import (
    VideoFrame,
    VideoFrameReader,
    VideoReaderFactory,
    VideoReadParameters,
)

from ...parameters import TimeSeriesIterationParameters
from ...types import NumericArray
from ...utils import SourceType
from ..file import FileTimeSeriesIterator
from .frame_location import VideoFrameLocation
from .parameters import VideoIterationParameters


class VideoIterator(FileTimeSeriesIterator, source_type=SourceType.VIDEO):
    """
    Iterator for videos saved in a directory.

    Attributes
    ----------
    file_id_manager: IDManager
        The manager for the file index of the video files.
    start_frame_index: int
        The start frame index of the video files.
    _end_frame_ids: list[int]
        The end frame ids of the video files.
    _cumulative_end_frame_ids: list[int]
        The cumulative end frame ids of the video files.
    _random_access_readers: dict[int, VideoFrameReader[VideoFrame]]
        Readers serving `get_sample`, keyed by file index, opened on first use
        and kept open until `close`.
    """

    def __init__(self, paths: list[str], params: VideoIterationParameters) -> None:
        """
        Initialize the VideoIterator.

        Parameters
        ----------
        paths: list[str]
            The paths to the video files.
        params: VideoIterationParameters
            The parameters for the iteration of the time series data.
        """
        self._video_params: VideoIterationParameters = params
        super().__init__(params=params, paths=paths)
        # manager for the file index of the video files.
        self.file_id_manager: IDManager = IDManager(
            current_id=self.params.start_video_file_index,
            step=1,
        )
        # manager for the frame index of the video files.
        self._reader_factory: VideoReaderFactory = self.params.reader_factory
        self.video_reader: VideoFrameReader[VideoFrame] | None = None
        self._random_access_readers: dict[int, VideoFrameReader[VideoFrame]] = {}
        self.start_frame_index: int = self.params.offset_start_id
        self._end_frame_ids: list[int] = self._get_end_frame_ids()
        self._cumulative_end_frame_ids: list[int] = [
            int(value) for value in np.cumsum(self._end_frame_ids)
        ]

    def _get_end_frame_ids(self) -> list[int]:
        """
        Get the end frame ids of the video files to access the each frame of the video files.

        Returns
        -------
        list[int]: The end frame ids of the video files.
        """
        # Files before the start file hold no frame of the sequence.
        end_frame_ids: list[int] = [0] * self.params.start_video_file_index
        for path in self.paths[self.params.start_video_file_index :]:
            with self._reader_factory.build(path) as video_reader:
                end_frame_ids.append(video_reader.metadata.frame_count)
        return end_frame_ids

    def _open_next_reader(self) -> bool:
        """
        Replace the current video reader with one for the next video file.

        Returns
        -------
        bool: Whether a video file remained to open.
        """
        file_index = self.file_id_manager.next_id()
        if file_index >= len(self.paths):
            return False

        if self.video_reader is not None:
            self.video_reader.release()

        self.video_reader = self._reader_factory.build(
            self.paths[file_index],
            VideoReadParameters(
                start_frame=self.start_frame_index,
                frame_step=self.params.sampling_freq,
            ),
        )

        # update the start index of the video reader to ensure that the reading the frame of next video file is correct.
        self._update_start_index()
        return True

    @override
    def _next_data(self) -> NumericArray | None:
        """
        Get the next data from the video iterator.

        Returns
        -------
        NumericArray | None: The next data from the video iterator.

        Raises
        ------
        StopIteration: If the end of the video is reached.
        """
        while True:
            if self.video_reader is None or self.video_reader.is_exhausted:
                if not self._open_next_reader():
                    return None
                continue

            frame = next(self.video_reader, None)
            if frame is not None:
                return frame

    @override
    def _skip_data(self) -> bool:
        """
        Advance one frame without decoding it.

        Mirrors `_next_data`'s file-rollover loop exactly, but asks the reader
        to skip the frame instead of decoding it.

        Returns
        -------
        bool: Whether a frame remained to skip.
        """
        while True:
            if self.video_reader is None or self.video_reader.is_exhausted:
                if not self._open_next_reader():
                    return False
                continue

            try:
                self.video_reader.skip()
            except StopIteration:
                continue
            return True

    def _update_start_index(self) -> None:
        """
        Update the start index of the video reader to ensure that the reading the frame of next video file is correct.
        """
        if self.video_reader is None:
            return
        frame_count = self.video_reader.metadata.frame_count
        sampling_freq = self.params.sampling_freq
        # No step falls in this file when the start lies past its end.
        step_count = max(
            0, math.ceil((frame_count - self.start_frame_index) / sampling_freq)
        )
        self.start_frame_index += step_count * sampling_freq - frame_count

    @override
    def close(self) -> None:
        """Release the sequential reader and every cached random-access reader."""
        if self.video_reader is not None:
            self.video_reader.release()
            self.video_reader = None
        for random_access_reader in self._random_access_readers.values():
            random_access_reader.release()
        self._random_access_readers.clear()

    def __del__(self) -> None:
        self.close()

    @override
    def __len__(self) -> int:
        return self.end_frame_id

    @property
    @override
    def params(self) -> VideoIterationParameters:
        """The parameters for the iteration of the video files."""
        return self._video_params

    @classmethod
    @override
    def from_paths(
        cls,
        paths: list[str],
        params: TimeSeriesIterationParameters | None = None,
    ) -> Self:
        """
        Build an iterator reading the video files of one scene, in order.

        Parameters
        ----------
        paths: list[str]
            The paths to the video files.
        params: TimeSeriesIterationParameters | None
            The parameters, which must be a `VideoIterationParameters`, or None
            for the defaults.

        Returns
        -------
        Self: The iterator.

        Raises
        ------
        TypeError: If params is not a VideoIterationParameters.
        """
        if params is None:
            return cls(paths=paths, params=VideoIterationParameters())
        if not isinstance(params, VideoIterationParameters):
            raise TypeError(
                "SourceType.VIDEO requires VideoIterationParameters, "
                + f"got {type(params).__name__}"
            )
        return cls(paths=paths, params=params)

    @property
    def end_frame_id(self) -> int:
        """Total number of frames from the start file to the last one."""
        return self._cumulative_end_frame_ids[-1]

    @property
    @override
    def end_time_id(self) -> int:
        return (
            self.end_frame_id - 1
        ) * self.params.pre_sampled_freq + self.params.index_base.value

    def _locate_frame(self, frame_index: int) -> VideoFrameLocation:
        """
        Resolve a frame index spanning every video file into one file's frame.

        Parameters
        ----------
        frame_index: int
            Zero-based index counted across the video files in order.

        Returns
        -------
        VideoFrameLocation: The file holding the frame, and its index there.

        Raises
        ------
        ValueError: If the index lies past the last frame of the last file.
        """
        previous_end_frame_id = 0
        for file_index, end_frame_id in enumerate(self._cumulative_end_frame_ids):
            if frame_index < end_frame_id:
                return VideoFrameLocation(
                    file_index=file_index,
                    frame_index=frame_index - previous_end_frame_id,
                )
            previous_end_frame_id = end_frame_id
        raise ValueError(
            f"Frame index is out of range, given: {frame_index}, "
            + f"max: {self.end_frame_id - 1}"
        )

    def _random_access_reader_for(
        self, file_index: int
    ) -> VideoFrameReader[VideoFrame]:
        """
        Return the reader serving random access into one video file.

        Opening a reader costs far more than reading one frame from an open
        one, so each file's reader is opened on first use and kept until
        `close`. It is separate from the iteration reader, so random access
        never disturbs iteration.

        Parameters
        ----------
        file_index: int
            Index into `paths` of the file to read.

        Returns
        -------
        VideoFrameReader[VideoFrame]: The file's random-access reader.
        """
        random_access_reader = self._random_access_readers.get(file_index)
        if random_access_reader is None:
            random_access_reader = self._reader_factory.build(self.paths[file_index])
            self._random_access_readers[file_index] = random_access_reader
        return random_access_reader

    @override
    def get_sample(self, time_id: int) -> NumericArray:
        """
        Read the frame at an arbitrary time id, without advancing iteration.

        The file's reader stays open after the read, so repeated random access
        into the same file pays the cost of opening it only once.

        Parameters
        ----------
        time_id: int
            A time id as yielded by `__next__`.

        Returns
        -------
        NumericArray: The frame stored at `time_id`.

        Raises
        ------
        ValueError: If the time id addresses no stored frame.
        """
        location = self._locate_frame(self.sample_index_of(time_id))
        return self._random_access_reader_for(location.file_index).read_frame_at(
            location.frame_index
        )

    @override
    def __str__(self) -> str:
        return f"VideoIterator(paths[0]={self.paths[0]}, params={self.params})"

    @property
    def fps(self) -> float:
        """Frame rate of the videos, from ``raw_sampling_rate``."""
        return self.params.raw_sampling_rate
