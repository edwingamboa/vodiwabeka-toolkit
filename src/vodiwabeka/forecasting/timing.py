# Ported unchanged from the research code of "Reading the Signals of Aeration"
# (pdm_aeration_wwtps/interval_timing.py, commit c84de0c).
"""Timing contract for PCS 7 means labeled by interval start.

Availability is nominal: an aggregate is complete at interval end. Additional
publication latency is unknown and is not inferred from the export.
"""
import pandas as pd

INTERVAL = pd.Timedelta(minutes=15)
TIMING_CONTRACT = {
    'aggregation': 'mean',
    'timestamp_convention': 'interval_start',
    'interval_minutes': 15,
    'issue_time': 'last_history_interval_start + 15 minutes',
    'source_available_time': 'source_interval_start + 15 minutes',
    'additional_publication_latency': 'unknown; assumed zero for nominal audit',
    'horizon_definition': 'target interval end minus issue time, in 15-minute steps',
}


def add_interval_timing(frame):
    """Keep legacy keys/predictions and add explicit physical timing columns."""
    result = frame.copy()
    origin = pd.DatetimeIndex(result.origin)
    start = pd.DatetimeIndex(result.timestamp)
    if origin.hasnans or start.hasnans:
        raise ValueError('Missing interval timestamps.')
    issue = origin + INTERVAL
    end = start + INTERVAL
    elapsed = pd.to_timedelta(result.horizon.to_numpy() * 15, unit='min')
    if not ((start >= issue).all() and (end - issue == elapsed).all()):
        raise ValueError('Forecast intervals disagree with origins or horizons.')
    result['issue_time'] = issue
    result['target_interval_start'] = start
    result['target_interval_end'] = end
    return result


def availability_slack_minutes(source_start, issue_time):
    """Reject aggregates not yet complete; return nominal availability margin."""
    source = pd.DatetimeIndex(source_start)
    issue = pd.DatetimeIndex(issue_time)
    if len(source) != len(issue) or source.hasnans or issue.hasnans:
        raise ValueError('Incomplete source availability provenance.')
    slack = (issue - (source + INTERVAL)).total_seconds() / 60
    if (slack < 0).any():
        raise ValueError('Source aggregate ends after forecast issue time.')
    return slack
