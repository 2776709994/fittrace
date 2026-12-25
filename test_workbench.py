import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from workbench import make_workspace
from grader import grade_workspace
from fittrace import read

ROOT = Path(__file__).resolve().parent


class WorkbenchChecks(unittest.TestCase):
    def test_clean_workspace_naive_fit_passes(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d) / 'clean'
            t = read(ROOT / 'tasks' / 'Rat43.json')
            make_workspace(t, ws, unit_trap=False)
            p = subprocess.run([sys.executable, str(ws / 'initial_fit.py')], cwd=str(ws), capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            res = grade_workspace(ROOT, ws, read(ws / 'answer.json'))
            self.assertTrue(res['passed'], res)

    def test_unit_trap_naive_fit_fails_and_corrected_passes(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d) / 'unit_mm'
            t = read(ROOT / 'tasks' / 'Rat43.json')
            make_workspace(t, ws, unit_trap=True)
            p = subprocess.run([sys.executable, str(ws / 'initial_fit.py')], cwd=str(ws), capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            naive = grade_workspace(ROOT, ws, read(ws / 'answer.json'))
            self.assertFalse(naive['passed'])
            k = read(ROOT / 'private' / 'Rat43.json')
            good = grade_workspace(ROOT, ws, {'p': k['ref']['p']})
            self.assertTrue(good['passed'], good)

    def test_grader_cli_subprocess(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d) / 'clean'
            t = read(ROOT / 'tasks' / 'Misra1a.json')
            make_workspace(t, ws)
            p = subprocess.run([sys.executable, str(ws / 'initial_fit.py')], cwd=str(ws), capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            import json
            ans = (ws / 'answer.json').read_text(encoding='utf-8')
            g = subprocess.run([sys.executable, str(ROOT / 'grader.py'), str(ROOT), str(ws), ans], capture_output=True, text=True, timeout=60)
            self.assertEqual(g.returncode, 0, g.stderr)
            self.assertTrue(json.loads(g.stdout)['passed'])


if __name__ == '__main__':
    unittest.main()
