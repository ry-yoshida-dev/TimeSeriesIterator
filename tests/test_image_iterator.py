import tempfile
import unittest
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from time_series_iterator import (
    ImageIterator,
    IndexBase,
    NumericArray,
    TimeSeriesIterationParameters,
)


class ImageIteratorTest(unittest.TestCase):
    @cached_property
    def directory(self) -> Path:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        return Path(temporary_directory.name)

    def _write_images(self, count: int) -> list[str]:
        """Write uniform images whose brightness is their position in the sequence."""
        paths: list[str] = []
        for index in range(count):
            path = str(self.directory / f"{index}.png")
            _ = cv2.imwrite(path, np.full((2, 3, 3), index, dtype=np.uint8))
            paths.append(path)
        return paths

    def _brightness(self, image: NumericArray) -> int:
        self.assertEqual(image.shape, (2, 3, 3))
        return int(image[0, 0, 0])

    def test_iterates_every_image_in_order_by_default(self) -> None:
        with ImageIterator.from_paths(self._write_images(3)) as iterator:
            pairs = [(time_id, self._brightness(image)) for time_id, image in iterator]
        self.assertEqual(pairs, [(1, 0), (2, 1), (3, 2)])

    def test_honors_sampling_start_end_and_index_base(self) -> None:
        params = TimeSeriesIterationParameters(
            pre_sampled_freq=10,
            sampling_freq=2,
            index_base=IndexBase.ZERO,
            start_time_id=10,
            end_time_id=55,
        )
        iterator = ImageIterator(self._write_images(7), params)
        self.assertEqual(iterator.end_time_id, 60)
        self.assertEqual(iterator.remaining_step_count, 3)
        self.assertEqual(
            [(time_id, self._brightness(image)) for time_id, image in iterator],
            [(10, 1), (30, 3), (50, 5)],
        )
        self.assertEqual(iterator.remaining_step_count, 0)

    def test_skip_steps_over_an_image_without_reading_it(self) -> None:
        paths = self._write_images(3)
        _ = Path(paths[0]).write_bytes(b"not an image")
        iterator = ImageIterator(paths, TimeSeriesIterationParameters(sampling_freq=2))
        self.assertEqual(iterator.skip(), 1)
        time_id, image = next(iterator)
        self.assertEqual((time_id, self._brightness(image)), (3, 2))
        with self.assertRaises(StopIteration):
            _ = iterator.skip()

    def test_get_sample_reads_any_stored_image_and_keeps_position(self) -> None:
        iterator = ImageIterator(
            self._write_images(4),
            TimeSeriesIterationParameters(pre_sampled_freq=10, sampling_freq=2),
        )
        self.assertEqual(self._brightness(iterator.get_sample(31)), 3)
        self.assertEqual(self._brightness(iterator.get_sample(1)), 0)
        self.assertEqual(next(iterator)[0], 1)
        for time_id in (0, 5, 41):
            with self.subTest(time_id=time_id), self.assertRaises(ValueError):
                _ = iterator.get_sample(time_id)

    def test_get_sample_rejects_an_unreadable_image(self) -> None:
        paths = self._write_images(2)
        _ = Path(paths[1]).write_bytes(b"not an image")
        iterator = ImageIterator(paths, TimeSeriesIterationParameters())
        with self.assertRaisesRegex(ValueError, "1.png"):
            _ = iterator.get_sample(2)

    def test_an_unreadable_image_is_named_and_can_be_skipped(self) -> None:
        paths = self._write_images(3)
        _ = Path(paths[1]).write_bytes(b"not an image")
        iterator = ImageIterator(paths, TimeSeriesIterationParameters())
        self.assertEqual(next(iterator)[0], 1)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "1.png"):
                _ = next(iterator)
        self.assertEqual(iterator.skip(), 2)
        time_id, image = next(iterator)
        self.assertEqual((time_id, self._brightness(image)), (3, 2))
        with self.assertRaises(StopIteration):
            _ = next(iterator)

    def test_rejects_missing_paths(self) -> None:
        params = TimeSeriesIterationParameters()
        with self.assertRaises(ValueError):
            _ = ImageIterator([], params)
        paths = [*self._write_images(1), str(self.directory / "missing.png")]
        with self.assertRaisesRegex(FileNotFoundError, "missing.png"):
            _ = ImageIterator(paths, params)

    def test_frame_rate_comes_from_the_parameters(self) -> None:
        iterator = ImageIterator(
            self._write_images(1), TimeSeriesIterationParameters(raw_sampling_rate=12.5)
        )
        self.assertEqual(iterator.fps, 12.5)
