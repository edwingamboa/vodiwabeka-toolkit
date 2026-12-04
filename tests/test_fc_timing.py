import pytest
pytest.importorskip("skforecast")
import unittest

import pandas as pd

from vodiwabeka.forecasting.timing import add_interval_timing, availability_slack_minutes


class IntervalTimingTests(unittest.TestCase):
    def test_elapsed_time_across_repeated_german_hour_and_partial_block(self):
        # The two local 02:00 hours must retain different physical issue times.
        origins = pd.to_datetime(['2025-10-26 00:45Z', '2025-10-26 01:45Z',
                                  '2025-10-26 01:45Z'])
        leads = [1, 1, 6]
        starts = origins + pd.to_timedelta([15 * h for h in leads], unit='min')
        frame = pd.DataFrame({'origin': origins, 'timestamp': starts,
                              'horizon': leads, 'prediction': [1., 2., 3.]})
        result = add_interval_timing(frame)
        pd.testing.assert_frame_equal(result[frame.columns], frame)
        self.assertEqual(result.issue_time.iloc[1] - result.issue_time.iloc[0], pd.Timedelta(hours=1))
        self.assertEqual(result.target_interval_start.iloc[0], result.issue_time.iloc[0])
        self.assertEqual(result.target_interval_end.iloc[2] - result.issue_time.iloc[2], pd.Timedelta(minutes=90))
        self.assertEqual(result.issue_time.iloc[0].tz_convert('Europe/Berlin').hour, 2)
        self.assertEqual(result.issue_time.iloc[1].tz_convert('Europe/Berlin').hour, 3)

    def test_incomplete_aggregate_and_misaligned_horizon_rejected(self):
        issue = pd.to_datetime(['2025-01-01 00:15Z'])
        self.assertEqual(availability_slack_minutes(issue - pd.Timedelta(minutes=15), issue)[0], 0)
        with self.assertRaisesRegex(ValueError, 'ends after'):
            availability_slack_minutes(issue, issue)
        with self.assertRaisesRegex(ValueError, 'provenance'):
            availability_slack_minutes([pd.NaT], issue)
        frame = pd.DataFrame({'origin': issue, 'timestamp': issue + pd.Timedelta(minutes=15), 'horizon': [2]})
        with self.assertRaisesRegex(ValueError, 'horizons'):
            add_interval_timing(frame)
