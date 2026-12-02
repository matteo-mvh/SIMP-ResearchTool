import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from model import user_defaults as u
from model.shared_eqn import Parameters
from model.parameter_metadata import parameter_schema
from model.sensitivity_config import default_ranges, suggested_range
from model.continuation_config import job_schema

class ParameterSettingsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.p = patch.object(u, 'PATH', Path(self.tmp.name) / 'settings.json')
        self.p.start(); self.addCleanup(self.p.stop)
    def test_reference_unchanged(self):
        self.assertEqual(u.default_values()['H'], Parameters().H)
        self.assertEqual(job_schema(1)['x_max']['default'], 200.)
    def test_roundtrip(self):
        u.save_settings({'values': {'H': 6, 'mu_M': .3}, 'ranges': {'N_wc': [10, 800], 'H': [2, 8]}})
        self.assertEqual(parameter_schema()['mu_M']['default'], .3)
        self.assertEqual(float(job_schema(1)['depths']['default']), 6)
        self.assertEqual(job_schema(1)['x_max']['default'], 800)
        self.assertEqual(default_ranges()['N_wc'], [10, 800])
        self.assertEqual(suggested_range('H'), (2, 8))
        self.assertNotEqual(Parameters().H, 6)
        self.assertNotIn('H', default_ranges())
    def test_invalid_is_not_saved(self):
        for data in ({'values': {'H': 0}}, {'values': {'alpha_G': 2}}, {'values': {'gamma': 0, 'beta': 2}}, {'ranges': {'N_wc': [8, 2]}}, {'ranges': {'P_ref': [0, 1]}}, {'values': {'mu_M': float('nan')}}):
            with self.assertRaises(ValueError): u.save_settings(data)
        self.assertFalse(u.PATH.exists())
    def test_reset(self):
        u.save_settings({'values': {'H': 8}})
        u.save_settings({})
        self.assertEqual(u.default_values(), u.reference_values())
