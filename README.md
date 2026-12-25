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


## Multi-file workspaces and real LLM baseline (added 2026-12-25)

- `workbench.py`: generates self-contained multi-file workspaces (`README.md`, `observations.csv`, `task.json`, `model.py`, and a flawed starter `initial_fit.py`). A `unit_trap=True` variant stores x in millimeters (`x_mm`) while the model expects meters; the naive starter script ignores the unit conversion and fails grading, whereas a unit-aware solution passes.
- `grader.py`: standalone subprocess grader — takes workspace path and submitted `answer.json`, reconstructs physical-unit rows from CSV, and independently recomputes predictions and all checks.
- `agent_runner.py`: runs a real LLM via an OpenAI-compatible chat-completions API (env `DASHSCOPE_API_KEY`, optional `AGENT_BASE_URL` and `AGENT_MODEL`) with 4 workspace tools (`list_files`, `read_file`, `run_python`, `submit_answer`), a bounded tool budget, and full trajectory logging.

Run unit tests (now 9 tests, including naive-starter failure on the millimeter variant and subprocess grading):

```bash
python -m unittest -v
```

Run a real LLM baseline episode (creates a temporary copy of the workspace):

```bash
export DASHSCOPE_API_KEY=your_key
python agent_runner.py . /path/to/workspace ./out qwen-flash
```

Two real `qwen-flash` episodes are committed in `examples/` (verified free of any API key):

| Example workspace | Result | Tool events | Elapsed | Notes |
| --- | --- | --- | --- | --- |
| Rat43 normal units | PASS (4/4 grading checks + metadata) | 10 | 357.6 s | SSE 8750.35 (limit 8758.78), holdout MSE 16.82 (limit 16.86) |
| Rat43 mm unit trap | PASS (4/4 grading checks + metadata) | 9 | 183.8 s | SSE 8750.03, holdout MSE 16.06; naive starter script fails this variant |

These two episodes come from one task family with N=1 task per variant (illustrative trajectories, not a statistical benchmark).


## Grader calibration matrix (`calibrate.py`)

Run `python calibrate.py` (offline, no API key) to evaluate grader discrimination across `reference_solution`, `alternative_solver_lm`, `alternative_peak_order_swap` (Gauss), `starter_script_naive`, `tampered_sse_partial`, `unit_scale_distorted`, and `invalid_nonpositive` cases on Gauss1, Rat43 and Misra1a in both clean and unit-mm variants.

Verified output (`examples/calibration_report.json`): **38 evaluations (17 pass, 21 fail)** with all core assertions passing:
- Reference, LM-alternative and peak-permutation alternatives pass in every variant (reasonable alternatives accepted).
- Naive starter script passes 3/3 clean variants and fails 3/3 mm unit-trap variants (unit mismatch correctly rejected).
- Tampered-SSE partial completions fail `consistent` while `fit` stays true (partial completion separated from full success).
- Invalid non-positive parameters fail `valid`.

## Data rights and license

Code license: **Apache License 2.0** (see `LICENSE`). Source datasets belong to the U.S. National Institute of Standards and Technology (NIST) Statistical Reference Datasets (`https://www.itl.nist.gov/div898/strd/nls/`), referenced by URL and hash only. Check NIST citation and terms before redistributing any derived data bundles.
