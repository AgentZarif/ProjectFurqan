# Furqan Universal

A Python engine for two periodic 2D model systems: incompressible Navier–Stokes
(Taylor–Green initial data) and Gray–Scott reaction–diffusion. Solvers implement
a plugin interface and provide numerical residual evaluators for declared
symbolic laws. The orchestrator applies a solver-reported time-step limit,
checks finite/stability sentinels, audits the initial state and every accepted
step, and returns a structured report.

## Status and scope

This is a research prototype, not a certified general-purpose PDE solver.
The runtime audit checks plugin-provided numerical residuals; it does not
formally prove that a solver's evaluator correctly implements its symbolic
expression. The current collocated-grid Navier–Stokes scheme uses different
discrete operators for its central-difference divergence/gradient and
five-point pressure Laplacian, so the pressure solve does not establish exact
zero discrete divergence. The empirical stability controls are not a general
stability proof. Results apply only to the documented equations, grids,
parameters, and tests.

The TeX/PDF report in paper/ is an earlier draft and has not yet been
reconciled with these limitations. Its certification and production-readiness
claims should not be treated as established results.

## Install

Python 3.10 or newer is required.

```bash
python -m pip install -e ".[test]"
```

## Verify

```bash
python -m pytest -q
python -m py_compile furqan_engine.py main_api.py test_integration.py
```

The tests are deterministic and run without network access or a live API
server. The API contract tests use FastAPI's in-process TestClient.

## Run the API

```bash
uvicorn main_api:app --host 127.0.0.1 --port 8000
```

Interactive API documentation is available at `/docs`. The `POST /simulate`
request supports `navier_stokes` and `reaction_diffusion`. Requests are
validated at the API boundary and have a hard per-run step budget to limit
unbounded computation. Physical instability, failed residual audits, and
exhausted step budgets are returned as HTTP 422 responses.

The API has no built-in authentication, rate limiting, or job queue. Keep it
bound to localhost or place it behind a properly secured gateway before any
network exposure. It is not a production-hardened public API.

The repository currently has no separate license file. Public repository
visibility should not be treated as an open-source license or permission to
reuse the code; clarify ownership and licensing before redistribution.

## Important numerical conventions

- Domains are periodic and have positive finite side lengths.
- Grid dimensions are integers between 8 and 512 cells per axis.
- Viscosity, feed/removal rates, diffusivities, time, and time steps must be
  finite and strictly positive.
- `final_state_summary` contains per-field maximum absolute values.
- `final_state_min_summary` contains actual per-field minima; it is distinct
  from the maximum-absolute summary.
- The maximum experiment length defaults to 100,000 accepted time steps.

## Repository layout

- `furqan_engine.py`: solver contracts, numerical methods, residual auditing,
  stability checks, orchestration, and reports.
- `main_api.py`: FastAPI and Pydantic HTTP interface.
- `test_integration.py`: deterministic integration and regression tests.
- `paper/main.tex`: technical report source.
