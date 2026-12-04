# Furqan Universal

Furqan Universal is a Python research-software prototype for two periodic
two-dimensional PDE systems:

1. Incompressible Navier–Stokes, using a dealiased Fourier pseudo-spectral
   discretization, a Fourier Leray projector, a skew-symmetric nonlinear
   term, and SSPRK(3,3) time integration.
2. Gray–Scott reaction–diffusion, using a periodic five-point Laplacian,
   explicit Euler integration, an adaptive positivity bound, and integrated
   source/sink accounting.

It is a numerical-computing project, not a certified PDE solver and not a
production-secured public service.

## Mathematical scope

### Navier–Stokes

The solver uses the periodic Fourier derivative pair
\(\partial_x\leftrightarrow i k_x\) and
\(\partial_y\leftrightarrow i k_y\). Quadratic products are filtered using a
componentwise 2/3 spectral cutoff. At every Runge–Kutta stage, the velocity
is projected with the Fourier Leray projector
\[
P(\boldsymbol k)=I-
\frac{\boldsymbol k\boldsymbol k^{\mathsf T}}{|\boldsymbol k|^2},
\qquad \boldsymbol k\ne0.
\]
The zero mode is left unchanged. This makes the retained Fourier velocity
divergence-free up to floating-point roundoff.

The code includes a rectangular Taylor–Green benchmark constructed from
\[
\psi_0=A\sin(k_xx)\sin(k_yy),\qquad
u_0=\partial_y\psi_0,\quad v_0=-\partial_x\psi_0,
\]
where \(k_x=2\pi/L_x\), \(k_y=2\pi/L_y\). Its exact velocity decay is
\(\exp[-\nu(k_x^2+k_y^2)t]\); the zero-mean pressure is recovered from the
nonlinear term. This is a benchmark solution, not a general solution method
for arbitrary Navier–Stokes flows.

### Gray–Scott

The implemented equations are
\[
U_t=D_u\Delta U-UV^2+F(1-U),\qquad
V_t=D_v\Delta V+UV^2-(F+k)V.
\]
The periodic diffusion operator has zero discrete sum. The reaction exchange
\(UV^2\) cancels in the equation for \(U+V\), giving
\[
\frac{d}{dt}\int_\Omega(U+V)
=\int_\Omega\{F(1-U)-(F+k)V\}.
\]
The explicit step limit accounts for both the diagonal diffusion loss and the
state-dependent reaction loss. Material negative concentrations cause a
failure; only sub-roundoff corrections may be set to zero, and their amount
is included in the reported balance.

## Verification contract and limitations

The runtime verifier stores SymPy expressions but executes each plugin's
numerical residual callback. It does not independently prove that a callback
implements the expression it declares. Plugin evaluators are part of the
trusted computing base. The Gray–Scott discrete-step residual is formed from
the just-computed update and is a consistency check, not an independent
external oracle.

The spectral projection enforces incompressibility in the retained Fourier
subspace; this is not a proof of convergence or stability for arbitrary
initial data, Reynolds numbers, resolutions, or time steps. The time-step
limits are conservative software safeguards, not a general stability theorem.
The tests validate specified benchmarks and edge cases only.

The technical report in paper/main.tex documents the implemented schemes,
derivations, test scope, and limitations. Do not interpret test success as a
mathematical proof of the full PDE solver.

## Install

Python 3.10 or newer is required.

~~~bash
python -m pip install -e ".[test]"
~~~

## Run tests

~~~bash
python -m py_compile furqan_engine.py main_api.py test_integration.py
python -m pytest -q
~~~

The test suite checks exact Taylor–Green decay and pressure on square and
rectangular tori, spectral divergence, the semi-discrete kinetic-energy
identity, SSPRK(3,3) temporal refinement, Gray–Scott source/sink balance,
positivity and Euler time refinement, fail-closed audits, resource limits,
and API validation. GitHub Actions runs these checks on Python 3.11.

## Run the local API

~~~bash
uvicorn main_api:app --host 127.0.0.1 --port 8000
~~~

The endpoints are GET /health, GET /solvers, and POST /simulate.
Interactive API documentation is available at /docs. Request validation
rejects unknown fields and non-finite numbers. Runs that fail a runtime
invariant or exhaust the step budget return HTTP 422.

The API has no authentication, rate limiting, or job queue. Keep it on
localhost or place it behind an appropriately secured gateway before any
network exposure.

## Resource and numeric limits

- Grid dimensions: integers from 8 through 512 in each direction.
- Domain lengths, diffusion coefficients, viscosity, time, and time step:
  finite and strictly positive.
- Maximum accepted integration steps per experiment: 100,000.
- final_state_summary: per-field maximum absolute value.
- final_state_min_summary: actual per-field minimum.

## Repository layout

- furqan_engine.py: PDE solvers, spectral projection, residual callbacks,
  positivity bound, and experiment orchestration.
- main_api.py: local FastAPI/Pydantic interface.
- test_integration.py: deterministic mathematical and software regressions.
- paper/main.tex: current scientific and numerical-methods report.

## Licensing

No separate license file is currently present. Public repository visibility
does not itself grant permission to reuse or redistribute the code. Add an
explicit license after ownership and distribution terms have been decided.
