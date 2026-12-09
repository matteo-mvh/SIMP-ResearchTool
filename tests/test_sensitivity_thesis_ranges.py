"""Regression checks for thesis defaults and constrained structural LHS."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from model.sensitivity_config import default_ranges, parse_job, suggested_range
from model.shared_eqn import Parameters
from scripts.sensitivity_runner import lhs_file


class ThesisRangesTests(unittest.TestCase):
    @patch("model.user_defaults.load_settings", return_value={"values": {}, "ranges": {}})
    def test_default_configuration_is_valid(self, _settings):
        base, ranges, _ = parse_job({'workers': 1})
        self.assertEqual(base, Parameters())
        self.assertEqual(ranges, default_ranges())
        self.assertEqual(ranges['N_wc'], [1, 2000])
        self.assertEqual(ranges['mu_M'], [0.17, 0.55])
        self.assertEqual(ranges['K_I_P'], [30, 120])
        self.assertEqual(suggested_range('H'), (0.5, 10.0))
        for fixed in ('H', 'I_0', 'P_ref'):
            self.assertNotIn(fixed, ranges)

    def test_joint_sampling_is_valid_balanced_and_reproducible(self):
        _, ranges, _ = parse_job({'workers': 1})
        keys = list(ranges)
        n = 60
        with tempfile.TemporaryDirectory() as tmp:
            a = lhs_file(Path(tmp)/'a.npy', n, ranges, 42)
            b = lhs_file(Path(tmp)/'b.npy', n, ranges, 42)
            np.testing.assert_array_equal(a, b)
            pairs, counts = np.unique(a[:, [keys.index('gamma'), keys.index('beta')]], axis=0, return_counts=True)
            np.testing.assert_array_equal(pairs, [[0, 1], [1, 1], [1, 2]])
            np.testing.assert_array_equal(counts, [20, 20, 20])
            for i, key in enumerate(keys):
                if key not in ('gamma', 'beta'):
                    lo, hi = ranges[key]
                    np.testing.assert_array_equal(np.sort(np.floor((a[:, i]-lo)/(hi-lo)*n)), np.arange(n))
            from dataclasses import asdict
            for row in a:
                Parameters(**{**asdict(Parameters()), **dict(zip(keys, row))})
            del row, a, b

    def test_invalid_single_switch_range_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_job({'ranges': json.dumps({'gamma': [0, 1]}), 'beta': 2})

    def test_optional_depth_is_valid(self):
        r = default_ranges()
        r['H'] = list(suggested_range('H'))
        _, parsed, _ = parse_job({'ranges': json.dumps(r), 'workers': 1})
        self.assertEqual(parsed['H'], [0.5, 10])


if __name__ == '__main__':
    unittest.main()
