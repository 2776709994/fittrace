# FitTrace — Reproducible Scientific Fitting Workspaces for Agent Trajectories

A local prototype for **ModelScope AI Open Competition 2027 · Topic 8.1 (构建 Agent 长程推理数据的开源工具)**.

FitTrace turns NIST Statistical Reference Datasets (StRD) nonlinear regression files into **resettable parameter-estimation workspaces**, records step-by-step tool calls and environment feedback, and independently replays and grades trajectories. It aligns with Topic 8.1's scientific computing track: *given observations, a model and a starting script, the Agent adjusts parameters from fit residuals and is checked by held-out prediction error and physical/parameter constraints.*

## What is included (code only; public data downloaded from NIST)

- `sources.py` + `sources.json`: downloads 11 NIST StRD `.dat` files (Chwirut, Gauss, Misra, Rat43) from the official NIST URL and verifies SHA-256 hashes. **No data files are redistributed in this repository.**
- `fittrace.py`: builds train/held-out task files (`tasks/`) and separate grading keys (`private/`); verifies source model against certified residual sum of squares (RSS); exposes tools `inspect`, `probe`, `solve`, `diagnose`, `submit`; grades four checks (`valid`, `consistent`, `fit`, `transfer`) and replays recorded trajectories by recomputing each tool result.
- `demo.py`, `finalize.py`: replays an example 6-step trajectory and finalizes interactive tool-call sessions (budget: max 12 tool calls, exactly one `submit`).
- `test_fittrace.py`: 6 unit tests covering train/holdout disjointness, tamper detection in replay, invalid parameters, partial completion (prediction-correct but parameter-consistent fields wrong), Gaussian peak-order permutation equivalence, and scripted calibration controls.

## Clean-clone reproduction

Python 3.12 recommended. Requires internet access to `itl.nist.gov` on first setup.

```bash
python -m pip install -r requirements.txt
python sources.py
python fittrace.py
python demo.py
python -m unittest -v
```

Expected result: all 11 NIST source files pass SHA-256 verification; 33 scripted control runs execute and replay-check; `demo.py` prints `True` with all four grading checks true; `python -m unittest` runs 6 tests OK.

In scripted calibration recorded on 2026-12-23/25: naive initial-guess submission passed **0/11**, two-start TRF and LM solvers each passed **11/11** (scripted solvers are calibration controls using the same solver family as reference generation, not an independent blind agent benchmark). An author interactive demo on `Rat43` completed in 6 tool calls with training SSE 8750.03 and held-out MSE 16.0593, verified by replay.

## Interactive Agent session example

```bash
python fittrace.py Misra1d reset
python fittrace.py Misra1d inspect
python fittrace.py Misra1d probe 0
python fittrace.py Misra1d solve '[0,"trf"]'
# pass the returned p array (a single JSON list) to diagnose and submit:
python fittrace.py Misra1d diagnose '[...]'
python fittrace.py Misra1d submit '[...]'
python finalize.py Misra1d my-agent-model-id
```

## Known limitations and next steps (honest scope)

- The 11 tasks come from a small set of NIST StRD families and must not be reported as 11 statistically independent studies.
- The `private/` directory separates grading files by convention, **not by OS/container access isolation**; next steps isolate grading in a separate process/container, group splits by source family, and add multi-file workspace repair tasks with unit mismatch, missing measurements, and bad initializations.
- Trajectory replay recomputes tool outputs with strict digests, so cross-platform floating-point differences can cause exact replay mismatch; a tolerance-banded replay mode is planned.

## Data rights and license

Code license: **Apache License 2.0** (see `LICENSE`). Source datasets belong to the U.S. National Institute of Standards and Technology (NIST) Statistical Reference Datasets (`https://www.itl.nist.gov/div898/strd/nls/`), referenced by URL and hash only. Check NIST citation and terms before redistributing any derived data bundles.
