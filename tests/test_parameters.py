import unittest

from time_series_iterator import IndexBase, TimeSeriesIterationParameters


class TimeSeriesIterationParametersTest(unittest.TestCase):
    def test_rejects_sampling_frequencies_below_one(self) -> None:
        for frequency in (0, -1):
            with self.subTest(frequency=frequency):
                with self.assertRaisesRegex(ValueError, "at least 1"):
                    _ = TimeSeriesIterationParameters(sampling_freq=frequency)
                with self.assertRaisesRegex(ValueError, "at least 1"):
                    _ = TimeSeriesIterationParameters(pre_sampled_freq=frequency)

    def test_rejects_a_start_below_the_index_base(self) -> None:
        with self.assertRaisesRegex(ValueError, "index base"):
            _ = TimeSeriesIterationParameters(start_time_id=0)
        self.assertEqual(
            TimeSeriesIterationParameters(
                index_base=IndexBase.ZERO, start_time_id=0
            ).offset_start_id,
            0,
        )

    def test_rejects_a_start_off_the_pre_sampled_grid(self) -> None:
        with self.assertRaisesRegex(ValueError, "pre-sampled grid"):
            _ = TimeSeriesIterationParameters(pre_sampled_freq=5, start_time_id=5)
        self.assertEqual(
            TimeSeriesIterationParameters(
                pre_sampled_freq=5, start_time_id=11
            ).offset_start_id,
            2,
        )

    def test_rejects_an_end_that_is_neither_unset_nor_after_the_start(self) -> None:
        for end_time_id in (0, -2, 3):
            with self.subTest(end_time_id=end_time_id), self.assertRaises(ValueError):
                _ = TimeSeriesIterationParameters(
                    start_time_id=4, end_time_id=end_time_id
                )

    def test_end_is_an_inclusive_upper_bound(self) -> None:
        params = TimeSeriesIterationParameters(start_time_id=4, end_time_id=4)
        self.assertTrue(params.is_set_end_time_id)
        self.assertFalse(params.is_exceeded_end_time_id(4))
        self.assertTrue(params.is_exceeded_end_time_id(5))

    def test_the_first_frame_can_be_the_end_but_zero_cannot(self) -> None:
        self.assertTrue(TimeSeriesIterationParameters(end_time_id=1).is_set_end_time_id)
        with self.assertRaises(ValueError):
            _ = TimeSeriesIterationParameters(
                index_base=IndexBase.ZERO, start_time_id=0, end_time_id=0
            )

    def test_an_unset_end_is_never_exceeded(self) -> None:
        params = TimeSeriesIterationParameters()
        self.assertFalse(params.is_set_end_time_id)
        self.assertFalse(params.is_exceeded_end_time_id(10**9))

    def test_both_sampling_frequencies_multiply(self) -> None:
        params = TimeSeriesIterationParameters(pre_sampled_freq=5, sampling_freq=3)
        self.assertEqual(params.actual_sampling_freq, 15)
