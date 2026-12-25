"""Independent subprocess grader for workspace answer.json submissions."""
import csv
import json
import math
import sys
from pathlib import Path
from fittrace import read, report, grade, digest
import numpy as np


def grade_workspace(repo, ws_dir, submission):
    repo = Path(repo)
    ws_dir = Path(ws_dir)
    meta = read(ws_dir / 'task.json')
    with (ws_dir / 'observations.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    scale = meta['csv_to_physical_scale']
    phys_rows = [[float(r['y']), float(r[meta['csv_x']]) * scale] for r in rows]
    t = read(repo / 'tasks' / (meta['model_name'] + '.json'))
    k = read(repo / 'private' / (meta['model_name'] + '.json'))
    same_rows = len(phys_rows) == len(t['rows']) and all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for row1, row2 in zip(phys_rows, t['rows']) for a, b in zip(row1, row2))
    if not same_rows or t['id'] != meta['model_name']:
        raise ValueError('workspace observations do not match canonical task')
    p = submission['p']
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        rep = report(t, p)
        payload = dict(p=p, pred=submission.get('pred', rep['pred']), sse=submission.get('sse', rep['sse']))
        checks, evidence = grade(t, k, payload)
    checks['unit_metadata_ok'] = meta['x_physical_unit'] == 'm'
    passed = all(checks.values())
    return dict(task=meta['id'], model_name=meta['model_name'], checks=checks, evidence=evidence, passed=passed)


if __name__ == '__main__':
    out = grade_workspace(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]))
    print(json.dumps(out, ensure_ascii=False))
