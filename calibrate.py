"""Grader calibration matrix: distinguish correct, alternative, partial and failed submissions."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from fittrace import read, fit, report
from workbench import make_workspace
from grader import grade_workspace

ROOT = Path(__file__).resolve().parent


def run_calibration():
    report_rows = []
    with tempfile.TemporaryDirectory(prefix='fittrace_cal_') as d:
        for name in ['Gauss1', 'Rat43', 'Misra1a']:
            t = read(ROOT / 'tasks' / (name + '.json'))
            k = read(ROOT / 'private' / (name + '.json'))
            z, _ = fit(t, t['starts'][1], 'lm')
            import numpy as np
            p_lm = np.exp(z).tolist()
            ref_p = k['ref']['p']
            cases = {
                'reference_solution': {'p': ref_p},
                'alternative_solver_lm': {'p': p_lm},
                'tampered_sse_partial': dict(report(t, ref_p), p=ref_p, sse=0.0),
                'unit_scale_distorted': {'p': [p * (0.001 if i == 1 else 1.0) for i, p in enumerate(ref_p)]},
                'invalid_nonpositive': {'p': [-1.0] * len(ref_p)},
            }
            if name.startswith('Gauss'):
                cases['alternative_peak_order_swap'] = {'p': ref_p[:2] + ref_p[5:] + ref_p[2:5]}
            for variant, trap in [('clean', False), ('unit_mm', True)]:
                ws = Path(d) / f'{name}_{variant}'
                make_workspace(t, ws, unit_trap=trap)
                proc = subprocess.run([sys.executable, str(ws / 'initial_fit.py')], cwd=str(ws), capture_output=True, text=True, timeout=60)
                if proc.returncode == 0:
                    cases_here = dict(cases)
                    cases_here['starter_script_naive'] = read(ws / 'answer.json')
                else:
                    cases_here = cases
                for cname, payload in cases_here.items():
                    res = grade_workspace(ROOT, ws, payload)
                    report_rows.append(dict(task=name, variant=variant, case=cname, passed=res['passed'], checks=res['checks'], evidence=res['evidence']))
    # assert discriminative power for core calibration categories
    by = {(r['task'], r['variant'], r['case']): r for r in report_rows}
    for key, r in by.items():
        if r['case'] in ('reference_solution', 'alternative_solver_lm'):
            assert r['passed'], ('reference/alternative should pass', key, r)
        if r['case'] in ('tampered_sse_partial', 'invalid_nonpositive'):
            assert not r['passed'], ('partial/invalid must fail', key, r)
        if r['case'] == 'tampered_sse_partial':
            assert r['checks']['fit'] is True and r['checks']['consistent'] is False, ('partial distinction missing', key, r)
        if r['case'] == 'invalid_nonpositive':
            assert r['checks']['valid'] is False, key
        if r['variant'] == 'unit_mm' and r['case'] == 'starter_script_naive':
            assert not r['passed'], ('naive starter on mm trap must fail', key, r)
    summary = {
        'total_evaluations': len(report_rows),
        'passed_count': sum(1 for r in report_rows if r['passed']),
        'failed_count': sum(1 for r in report_rows if not r['passed']),
        'passed_cases': sorted(set(f"{r['task']}/{r['variant']}/{r['case']}" for r in report_rows if r['passed'])),
        'naive_starter_clean_passed': [r['task'] for r in report_rows if r['variant'] == 'clean' and r['case'] == 'starter_script_naive' and r['passed']],
        'naive_starter_unit_mm_passed': [r['task'] for r in report_rows if r['variant'] == 'unit_mm' and r['case'] == 'starter_script_naive' and r['passed']],
        'all_core_discriminations_asserted': True,
    }
    out = dict(summary=summary, rows=report_rows)
    out_path = ROOT / 'examples' / 'calibration_report.json'
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    return out


if __name__ == '__main__':
    out = run_calibration()
    print(json.dumps(out['summary'], ensure_ascii=False, indent=2))
