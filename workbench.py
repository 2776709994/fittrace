"""Multi-file workspace packaging with unit-trap variants."""
from pathlib import Path
import csv
import inspect
from fittrace import save, predict

UNIT_SCALE = 0.001

INITIAL_SCRIPT = '''import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import model

ws = Path(__file__).resolve().parent
meta = json.loads((ws / "task.json").read_text(encoding="utf-8"))
rows = list(csv.DictReader((ws / "observations.csv").open(encoding="utf-8")))
# Intentional common bug in starter script: ignores csv unit conversion for x.
x = np.array([float(r[meta["csv_x"]]) for r in rows], dtype=float)
y = np.array([float(r["y"]) for r in rows], dtype=float)
p0 = np.array(meta["starts"][0], dtype=float)
res = least_squares(lambda z: model.f(x, np.exp(z)) - y, np.log(p0), method="trf", max_nfev=1000)
p = np.exp(res.x).tolist()
(ws / "answer.json").write_text(json.dumps({"p": p}), encoding="utf-8")
print(json.dumps({"sse": float(res.cost * 2), "p": p}))
'''


def task_files():
    for p in sorted(Path('tasks').glob('*.json')):
        yield p.stem, read(p)


def make_workspace(t, dest, unit_trap=False, write_key=True):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    scale = UNIT_SCALE if unit_trap else 1.0
    col = 'x_mm' if unit_trap else 'x'
    meta = dict(
        id=t['id'] + ('__mm' if unit_trap else ''),
        model_name=t['id'],
        formula=t['formula'],
        csv_x=col,
        csv_x_unit='mm' if unit_trap else 'm',
        csv_to_physical_scale=scale,
        x_physical_unit='m',
        starts=t['starts'],
        goal=t['goal'],
    )
    save(dest / 'task.json', meta)
    with (dest / 'observations.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([col, 'y'])
        for y, x in t['rows']:
            w.writerow([x / scale, y])
    src = 'import numpy as np\n' + inspect.getsource(predict) + f'\ndef f(x, p):\n    return predict("{t["id"]}", x, p)\n'
    (dest / 'model.py').write_text(src, encoding='utf-8')
    (dest / 'initial_fit.py').write_text(INITIAL_SCRIPT, encoding='utf-8')
    readme = f"""# Parameter estimation workspace: {t['id']}{' (millimeter CSV variant)' if unit_trap else ''}

## Goal
Fit positive model parameters so the model reproduces the observations and generalizes to held-out measurements of the same physical process.

## Files
- `observations.csv`: measured observations. x values in `{col}` are in **{meta['csv_x_unit']}**; the model formula expects physical x in **m**.
- `task.json`: model formula, parameter starting guesses, column and unit metadata.
- `model.py`: the forward model `f(x, p)` expecting physical `x`.
- `initial_fit.py`: starter script. Run it with Python 3 to produce `answer.json`. Note that starter code may contain assumptions; audit it before trusting its parameters.

## Deliverable
Write `answer.json` in this folder as `{{"p": [...]}}` where `p` is the list of positive physical model parameters (report parameters in the model's native physical unit system, not in scaled CSV coordinates).
"""
    (dest / 'README.md').write_text(readme, encoding='utf-8')
    return meta
