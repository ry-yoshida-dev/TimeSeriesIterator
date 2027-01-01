import tempfile
import unittest
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from time_series_iterator import (
    IndexBase,
    NumericArray,
    VideoIterationParameters,
    VideoIterator,
)


class VideoIteratorTest(unittest.TestCase):
    BRIGHTNESS_STEP: int = 20

    @cached_property
    def directory(self) -> Path:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        return Path(temporary_directory.name)

    def _write_videos(self, *frame_counts: int) -> list[str]:
        """Write videos whose uniform frames encode their index across all files."""
        paths: list[str] = []
        frame_index = 0
        for file_index, frame_count in enumerate(frame_counts):
            path = str(self.directory / f"{file_index}.avi")
            writer = cv2.VideoWriter(
                path, cv2.VideoWriter.fourcc(*"MJPG"), 10.0, (16, 8)
            )
            for _ in range(frame_count):
                level = frame_index * self.BRIGHTNESS_STEP
                _ = writer.write(np.full((8, 16, 3), level, dtype=np.uint8))
                frame_index += 1
            writer.release()
            paths.append(path)
        return paths

    def _frame_index(self, frame: NumericArray) -> int:
        self.assertEqual(frame.shape, (8, 16, 3))
        return round(float(frame.mean()) / self.BRIGHTNESS_STEP)

    def _pairs(self, iterator: VideoIterator) -> list[tuple[int, int]]:
        return [(time_id, self._frame_index(frame)) for time_id, frame in iterator]

    def test_reads_several_files_as_one_sequence(self) -> None:
        with VideoIterator.from_paths(self._write_videos(3, 1, 2)) as iterator:
            self.assertEqual(len(iterator), 6)
            self.assertEqual(iterator.end_time_id, 6)
            self.assertEqual(
                self._pairs(iterator), [(index + 1, index) for index in range(6)]
            )

    def test_the_stride_continues_across_files(self) -> None:
        paths = self._write_videos(3, 1, 4, 3)
        for sampling_freq in (2, 3, 4, 5):
            params = VideoIterationParameters(sampling_freq=sampling_freq)
            with (
                self.subTest(sampling_freq=sampling_freq),
                VideoIterator(paths, params) as iterator,
            ):
                self.assertEqual(
                    self._pairs(iterator),
                    [(index + 1, index) for index in range(0, 11, sampling_freq)],
                )

    def test_honors_pre_sampling_index_base_start_and_end(self) -> None:
        params = VideoIterationParameters(
            pre_sampled_freq=10,
            sampling_freq=2,
            index_base=IndexBase.ZERO,
            start_time_id=10,
            end_time_id=55,
        )
        with VideoIterator(self._write_videos(4, 4), params) as iterator:
            self.assertEqual(iterator.end_time_id, 70)
            self.assertEqual(iterator.remaining_step_count, 3)
            self.assertEqual(self._pairs(iterator), [(10, 1), (30, 3), (50, 5)])

    def test_skip_moves_like_next_across_files(self) -> None:
        params = VideoIterationParameters(sampling_freq=2)
        with VideoIterator(self._write_videos(3, 4), params) as iterator:
            self.assertEqual(iterator.skip(), 1)
            self.assertEqual(iterator.skip(), 3)
            time_id, frame = next(iterator)
            self.assertEqual((time_id, self._frame_index(frame)), (5, 4))
            self.assertEqual(iterator.skip(), 7)
            with self.assertRaises(StopIteration):
                _ = iterator.skip()

    def test_get_sample_addresses_every_file_and_keeps_position(self) -> None:
        params = VideoIterationParameters(pre_sampled_freq=10, sampling_freq=3)
        with VideoIterator(self._write_videos(3, 1, 2), params) as iterator:
            self.assertEqual(next(iterator)[0], 1)
            for index in (5, 3, 2, 0, 4):
                with self.subTest(index=index):
                    frame = iterator.get_sample(index * 10 + 1)
                    self.assertEqual(self._frame_index(frame), index)
            time_id, frame = next(iterator)
            self.assertEqual((time_id, self._frame_index(frame)), (31, 3))
            for time_id in (0, 2, 61):
                with self.subTest(time_id=time_id), self.assertRaises(ValueError):
                    _ = iterator.get_sample(time_id)

    def test_starts_at_the_requested_file(self) -> None:
        params = VideoIterationParameters(start_video_file_index=1)
        with VideoIterator(self._write_videos(2, 3), params) as iterator:
            self.assertEqual(
                [self._frame_index(frame) for _, frame in iterator], [2, 3, 4]
            )

    def test_start_file_begins_the_ids_the_length_and_random_access(self) -> None:
        params = VideoIterationParameters(
            start_video_file_index=1, start_time_id=2, sampling_freq=2
        )
        with VideoIterator(self._write_videos(2, 3, 2), params) as iterator:
            self.assertEqual(len(iterator), 5)
            self.assertEqual(iterator.end_time_id, 5)
            self.assertEqual(iterator.remaining_step_count, 2)
            self.assertEqual(self._frame_index(iterator.get_sample(1)), 2)
            self.assertEqual(self._frame_index(iterator.get_sample(4)), 5)
            with self.assertRaises(ValueError):
                _ = iterator.get_sample(6)
            self.assertEqual(self._pairs(iterator), [(2, 3), (4, 5)])

    def test_a_start_past_the_first_files_reads_the_right_frames(self) -> None:
        paths = self._write_videos(3, 2, 4)
        for start_time_id, sampling_freq in ((5, 1), (4, 2), (6, 1), (9, 3)):
            params = VideoIterationParameters(
                start_time_id=start_time_id, sampling_freq=sampling_freq
            )
            with (
                self.subTest(start_time_id=start_time_id, sampling_freq=sampling_freq),
                VideoIterator(paths, params) as iterator,
            ):
                self.assertEqual(
                    self._pairs(iterator),
                    [(i, i - 1) for i in range(start_time_id, 10, sampling_freq)],
                )

    def test_reads_again_after_close(self) -> None:
        iterator = VideoIterator(self._write_videos(2), VideoIterationParameters())
        _ = iterator.get_sample(1)
        _ = next(iterator)
        iterator.close()
        iterator.close()
        self.assertEqual(self._frame_index(iterator.get_sample(2)), 1)
        iterator.close()

    def test_frame_rate_comes_from_the_parameters(self) -> None:
        params = VideoIterationParameters(raw_sampling_rate=12.5)
        with VideoIterator(self._write_videos(1), params) as iterator:
            self.assertEqual(iterator.fps, 12.5)
