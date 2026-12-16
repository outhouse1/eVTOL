# eVTOL route planning and base station association

Numerical experiments for joint route selection and cellular base station
association on a discrete flight network with fixed infrastructure.

## Files

- `code/run.py` runs the experiment groups below. The other drivers build
  scenarios and call the solvers.
- `code/evtol_lbbd_solver.py` implements logic-based Benders decomposition
  and fixed-route dynamic programming. `code/state_expanded_milp_solver.py`
  and `code/exact_enumeration_validator.py` implement the direct MILP and
  enumeration checks.
- `data/` contains two local OpenStreetMap extracts for the Shenzhen–Zhuhai
  case.

## Reproduction

Use Python 3.13 and Gurobi 13.0.1 with a license supporting the model sizes.
Run from the repository root in a fresh Python environment.

```bash
python -m pip install -r code/requirements.txt
python code/run.py all
```

For individual experiments, run validation first. The geographic case can
run independently.

```bash
python code/run.py validation
python code/run.py performance
python code/run.py large
python code/run.py ablation
python code/run.py sensitivity
python code/run.py case
```

Generated summaries, histories and individual runs are stored under
`results/<group>/`. For a new run, pass `--output results/repeat` consistently
to all commands, including validation. Existing group directories are
protected against overwriting. No experiment outputs or plotting scripts
are distributed.

## Licensing

MIT for code, CC BY 4.0 for documentation and ODbL 1.0 for geographic
inputs © OpenStreetMap contributors. See [LICENSE.md](LICENSE.md).
