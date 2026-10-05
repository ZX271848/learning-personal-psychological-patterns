"""Flatten numeric observation fields without constructing new measurements.

This is raw relative to the shared observation adapter, not raw sensor waveforms.
Lists keep their source indices. History keeps separate calendar lags. Strings
(including sleep timestamps/types), identifiers and provenance are not features.
"""
from datetime import date
import math

import numpy as np


def numeric_leaves(value, path, out):
    if isinstance(value, dict):
        for key, child in value.items():
            numeric_leaves(child, f'{path}.{key}', out)
    elif isinstance(value, list):
        for i, child in enumerate(value):
            numeric_leaves(child, f'{path}[{i}]', out)
    elif type(value) in (int, float) and math.isfinite(value):
        out[path] = float(value)


def raw_features(obs):
    out = {}

    def day(row, prefix):
        numeric_leaves(row.get('weekday'), f'{prefix}.weekday', out)
        wearable = row.get('wearable', {})
        for section in ('measurements', 'hourly', 'sleep_events'):
            numeric_leaves(wearable.get(section), f'{prefix}.wearable.{section}', out)

    day(obs, 'D')
    current = date.fromisoformat(obs['date'])
    seen = set()
    for row in obs.get('history', []):
        lag = (current - date.fromisoformat(row['date'])).days
        if not 1 <= lag <= 7 or lag in seen:
            raise ValueError('Expected distinct prior calendar days within D-7..D-1')
        seen.add(lag)
        day(row, f'D-{lag}')
    return out


class RawEncoder:
    """Training-only numeric column vocabulary and pooled median imputation."""
    def fit(self, rows):
        self.names = sorted({k for row in rows for k, v in row['features'].items()
                             if v is not None and math.isfinite(v)})
        if not self.names:
            raise ValueError('No observed numeric training columns')
        matrix = self.raw(rows)
        self.global_medians = np.array([np.median(col[np.isfinite(col)]) for col in matrix.T])
        return self

    def raw(self, rows):
        return np.array([[row['features'].get(k, np.nan) for k in self.names]
                         for row in rows], dtype=float)

    def transform(self, rows):
        matrix = self.raw(rows)
        return np.where(np.isfinite(matrix), matrix, self.global_medians)

    def snapshot(self):
        return {'kind': 'raw_numeric_flattening', 'names': self.names,
                'global_medians': self.global_medians.tolist()}
