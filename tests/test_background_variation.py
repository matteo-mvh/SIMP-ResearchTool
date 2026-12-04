import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from model.seagrass_config import FIXED_BACKGROUND, relative_range, parse
from app.seagrass_form import SeagrassForm


class BackgroundVariationTests(unittest.TestCase):
    def test_large_percentages_and_parse(self):
        for percent in (150, 300, 1000):
            bounds = relative_range('mu_S', .1, percent)
            self.assertEqual(bounds[0], 0)
            self.assertAlmostEqual(bounds[1], .1*(1+percent/100))
            _, ranges, *_ = parse('seagrass_environment', {'ranges': json.dumps({'mu_S': bounds})})
            self.assertEqual(list(ranges['mu_S']), bounds)
        self.assertEqual(relative_range('mu_S', .1, 20), [.08000000000000002, .12])

    def test_validity_and_fixed_controls(self):
        for percent in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):relative_range('mu_S', .1, percent)
        for key in FIXED_BACKGROUND:
            self.assertIsNone(relative_range(key, 1, 0))
            with self.assertRaises(ValueError):relative_range(key, 1, 150)
        for key in ('k_S', 'm_S', 'm_M', 'K_I_M', 'K_I_S', 'K_I_P', 'K_N_M', 'K_N_P', 'K_G_S', 'P_ref'):
            with self.assertRaisesRegex(ValueError, 'positive'):relative_range(key, .1, 150)
        with self.assertRaises(ValueError):relative_range('alpha_G', .5, 150)
        with self.assertRaises(ValueError):relative_range('mu_S', 0, 150)
        with self.assertRaises(ValueError):relative_range('mu_S', 1e308, 1000)

    def test_global_form_action(self):
        value = Mock()
        form = SimpleNamespace(global_percent=Mock(get=lambda: '1000'), rows={
            'mu_S': (Mock(get=lambda: True), Mock(get=lambda: '.1'), value, None, None, None)})
        with patch('app.seagrass_form.messagebox.showerror') as error:
            SeagrassForm.apply_percent(form)
            error.assert_not_called()
        value.set.assert_called_once_with('1000.0')

    def test_installer_and_exact_rollback(self):
        root = Path(__file__).resolve().parents[1]
        from scripts.update_background_variation import patch as patch_source, CONFIG, FORM
        import ast
        tree = ast.parse((root/'updates/update_seagrass_paired_analysis.py').read_text(encoding='utf-8'))
        helper = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id=='PERCENT_HELPER' for t in n.targets))
        scope = {'math': __import__('math'), 'ENV': FIXED_BACKGROUND[:-2]}
        exec(helper, scope)
        self.assertEqual(scope['relative_range']('mu_S', .1, 1000), [0, 1.1])
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            originals = {}
            for name, changes in zip(('model/seagrass_config.py', 'app/seagrass_form.py'), (CONFIG, FORM)):
                originals[name] = patch_source((root/name).read_text(encoding='utf-8'), [(new, old) for old, new in changes]).replace('\n', '\r\n').encode('utf-8')
                (target/name).parent.mkdir(exist_ok=True)
                (target/name).write_bytes(originals[name])
            command = [sys.executable, str(root/'scripts/update_background_variation.py')]
            subprocess.run(command, cwd=tmp, check=True, capture_output=True)
            subprocess.run(command+['--rollback'], cwd=tmp, check=True, capture_output=True)
            for name, data in originals.items():self.assertEqual((target/name).read_bytes(), data)
