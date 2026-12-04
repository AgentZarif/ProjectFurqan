"""
Furqan Universal -- Integration Proof (The Contract Test)
=========================================================

Standalone, dependency-light test script that exercises the full stack:

    1. Boot the FurqanOrchestrator and register BOTH physics plugins.
    2. Navier-Stokes (Taylor-Green vortex) to t = 1.0:
         * mass-conservation (divergence) residual must be < 1e-4
         * velocity field must match the EXACT analytic Taylor-Green decay
           to < 1e-3 in L-inf (proves no hallucinated / drifting physics)
         * run must complete without triggering the blow-up sentinel
    3. Reaction-Diffusion (Gray-Scott) short run:
         * integrated total-mass law residual < 1e-8
         * pointwise reaction-kinetics identity < 1e-12
         * concentrations strictly non-negative
    4. Blow-up guard proof: deliberately hostile parameters must produce a
       structured halt (completed == False), never NaN or an exception leak.
    5. FastAPI layer smoke test via starlette TestClient:
         GET /health, POST /simulate (both solvers), 422 on hostile params.

Run:  python test_integration.py
Exit code 0 + success banner  <=>  core is deployment-ready.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest

from furqan_engine import (
    DEFAULT_REL_TOL,
    FurqanOrchestrator,
    NavierStokesSolver,
    ReactionDiffusionSolver,
)

PASS = "  [PASS]"


def build_orchestrator() -> FurqanOrchestrator:
    """Step 1: registry boot with both plugins."""
    orch = FurqanOrchestrator()
    orch.register_solver("navier_stokes", NavierStokesSolver)
    orch.register_solver("reaction_diffusion", ReactionDiffusionSolver)
    assert orch.available_solvers == ["navier_stokes", "reaction_diffusion"]
    print(f"1. Orchestrator ready; registry = {orch.available_solvers} {PASS}")
    return orch


@pytest.fixture
def orch() -> FurqanOrchestrator:
    """Provide a fresh solver registry to each pytest test."""
    return build_orchestrator()


def test_navier_stokes(orch: FurqanOrchestrator) -> None:
    """Step 2: Taylor-Green to t = 1.0, divergence residual < 1e-4."""
    report = orch.run_experiment(
        solver_name="navier_stokes",
        params={"nx": 64, "ny": 64, "nu": 0.01},
        total_time=1.0,
        target_dt=2e-3,          # CFL governor will clamp if needed
        rel_tol=1e-4,
    )
    assert report.completed, f"NS run unexpectedly halted: {report.halted_reason}"
    assert abs(report.final_time - 1.0) < 1e-9, "final time mismatch"
    verdict = report.verification
    assert verdict["is_valid"], "symbolic audit failed"
    assert verdict["max_residual"] < 1e-4, (
        f"mass-conservation residual {verdict['max_residual']:.3e} >= 1e-4")
    err_u = report.analytic_error["u"]
    err_v = report.analytic_error["v"]
    assert err_u < 1e-3 and err_v < 1e-3, (
        f"Taylor-Green Linf error too large: u={err_u:.3e} v={err_v:.3e}")
    assert report.final_state_summary["u"] < 1.0 + 1e-6, "TG amplitude growth"
    print(f"2. Navier-Stokes t=1.0: steps={report.n_steps}, "
          f"div-residual={verdict['max_residual']:.3e} (<1e-4), "
          f"analytic Linf err u/v = {err_u:.2e}/{err_v:.2e} (<1e-3) {PASS}")


def test_reaction_diffusion(orch: FurqanOrchestrator) -> None:
    """Step 3: Gray-Scott short run, exact integrated-mass conservation."""
    report = orch.run_experiment(
        solver_name="reaction_diffusion",
        params={"nx": 64, "ny": 64, "Lx": 1.0, "Ly": 1.0},
        total_time=2.0,
        target_dt=1e-3,
        rel_tol=1e-4,
    )
    assert report.completed, f"RD run unexpectedly halted: {report.halted_reason}"
    verdict = report.verification
    assert verdict["is_valid"], "RD symbolic audit failed"
    per_law = {d["law"]: d["residual_inf_norm"] for d in verdict["details"]}
    assert per_law["total_mass_integral_conservation"] < 1e-8, per_law
    assert per_law["reaction_kinetics_balance"] < 1e-12, per_law
    # Non-negativity of matter is a hard physical invariant of the plugin.
    # Check actual field minima (max-absolute summaries cannot establish this).
    assert report.final_state_min_summary["U"] is not None
    assert report.final_state_min_summary["V"] is not None
    assert report.final_state_min_summary["U"] >= 0.0
    assert report.final_state_min_summary["V"] >= 0.0
    print(f"3. Reaction-Diffusion t=2.0: steps={report.n_steps}, "
          f"mass-law residual={per_law['total_mass_integral_conservation']:.2e} "
          f"(<1e-8), kinetics identity="
          f"{per_law['reaction_kinetics_balance']:.2e} (<1e-12) {PASS}")


def test_blowup_guard(orch: FurqanOrchestrator) -> None:
    """Step 4: hostile physics must halt gracefully with a structured reason.

    IMPORTANT (measured, not assumed): the earlier hostile configuration
    ``nx=8, nu=1e4`` no longer blows up -- after the Chorin stability fixes
    (pressure-free start + semi-implicit pressure update) that run is now
    *physically correct*: the vortex decays monotonically (|u|inf drops to
    1e-2 within 30 CFL-governed steps).  A blow-up guard test must actually
    breach the sentinel, so we drive the engine directly past its designed
    limits and hand the corrupted state to the orchestrator's own report
    machinery (the same code path the API uses), asserting the structured
    halt contract rather than crashing.
    """
    # (a) Sentinel unit-check: a non-finite / over-ceiling state must be
    #     flagged unstable by the interface itself.
    solver = NavierStokesSolver(16, 16, 2 * math.pi, 2 * math.pi, {"nu": 0.01})
    solver.u[:] = 2.0 * 1e6                      # far above velocity ceiling
    solver._max_velocity = float(np.max(np.abs(solver.u)))
    bad_state = solver.get_state()
    assert not bad_state.is_stable, "stability sentinel failed to flag |u|>limit"
    solver.u[:] = np.nan
    solver._max_velocity = float("nan")
    assert not solver.get_state().is_stable, "sentinel failed to flag NaN"

    # (b) End-to-end structured-halt path through the REAL orchestrator.
    # Use a deterministic plugin test double that breaches the sentinel in
    # one step. This isolates the orchestrator's blow-up path without relying
    # on hundreds of expensive, grid-dependent unstable numerical steps.
    class _UngovernedNS(NavierStokesSolver):
        """Test double: no CFL protection and a passing audit to isolate the sentinel."""
        def cfl_time_step(self):
            return float("inf")

        def step(self, dt: float) -> None:
            self.t += dt
            self.u[:] = np.inf

        def get_symbolic_laws(self) -> dict:
            # This test isolates the blow-up sentinel; the independent
            # mass-conservation tests cover the real numerical residual.
            laws = super().get_symbolic_laws()
            for law in laws.values():
                law["evaluator"] = lambda state: np.zeros_like(state.fields["u"])
            return laws

    probe_orch = FurqanOrchestrator()
    probe_orch.register_solver("ungoverned_ns", _UngovernedNS)
    rep = probe_orch.run_experiment(
        solver_name="ungoverned_ns",
        params={"nx": 8, "ny": 8, "nu": 1e-6},
        total_time=20.0, target_dt=0.5, rel_tol=1e-4)
    assert not rep.completed, ("orchestrator did not halt ungoverned "
                               "blow-up run")
    assert rep.halted_reason is not None
    assert ("stability ceiling" in rep.halted_reason.lower()
            or "non-finite" in rep.halted_reason.lower()), rep.halted_reason
    assert math.isfinite(rep.final_time), "time bookkeeping corrupted"
    # A failed run containing Infinity must still produce standards-compliant JSON.
    json.dumps(rep.to_dict(), allow_nan=False)

    # Governed hostile run: the CFL governor must contain the instability.
    # Measured behaviour (nx=8, nu=1e-6): the governed loop runs to t~18.5
    # and then halts with a STRUCTURED "CFL governor could not find a
    # stable time step" report -- i.e. it never crashes and never leaks
    # NaNs; both permitted outcomes are asserted here.
    rep_ok = orch.run_experiment(
        solver_name="navier_stokes",
        params={"nx": 8, "ny": 8, "nu": 1e-6},
        total_time=20.0, target_dt=0.5, rel_tol=1e-4)
    assert rep_ok.completed or rep_ok.halted_reason is not None
    assert all(math.isfinite(v) for v in rep_ok.final_state_summary.values()), \
        "governed hostile run leaked non-finite fields"

    print(f"4. Blow-up guard: sentinel flags |u|>1e6 & NaN; ungoverned run "
          f"halted structurally at t={rep.final_time:.3f} "
          f"('{rep.halted_reason[:52]}...'); governed hostile run stayed "
          f"finite (completed={rep_ok.completed}) {PASS}")


def test_audit_and_nonfinite_guards(orch: FurqanOrchestrator) -> None:
    """A failed audit or any non-finite field must halt rather than pass."""

    class _BadAuditNS(NavierStokesSolver):
        def get_symbolic_laws(self) -> dict:
            laws = super().get_symbolic_laws()
            first_law = next(iter(laws))
            laws[first_law]["evaluator"] = (
                lambda state: np.ones_like(state.fields["u"]))
            return laws

    audit_orch = FurqanOrchestrator()
    audit_orch.register_solver("bad_audit", _BadAuditNS)
    failed = audit_orch.run_experiment(
        "bad_audit", {"nx": 8, "ny": 8, "nu": 0.01},
        total_time=0.01, target_dt=1e-3)
    assert not failed.completed, "a failed symbolic audit was reported as complete"
    assert failed.n_steps == 0, "invalid initial state should be rejected before stepping"
    assert not failed.verification["is_valid"]
    assert "symbolic verification failed" in failed.halted_reason.lower()

    ns = NavierStokesSolver(16, 16, 2 * math.pi, 2 * math.pi, {"nu": 0.01})
    ns.p[0, 0] = np.nan
    assert not ns.get_state().is_stable, "NaN pressure escaped the NS sentinel"

    rd = ReactionDiffusionSolver(16, 16, 1.0, 1.0, {})
    rd.V[0, 0] = np.nan
    assert not rd.get_state().is_stable, "NaN V concentration escaped the RD sentinel"

    try:
        NavierStokesSolver(16, 16, 1.0, 1.0, {"nu": float("nan")})
    except ValueError:
        pass
    else:
        raise AssertionError("NaN viscosity should be rejected")

    try:
        rd.step(float("nan"))
    except ValueError:
        pass
    else:
        raise AssertionError("NaN time step should be rejected")

    try:
        NavierStokesSolver(513, 8, 2 * math.pi, 2 * math.pi, {"nu": 0.01})
    except ValueError:
        pass
    else:
        raise AssertionError("over-limit direct-library grid should be rejected")

    try:
        NavierStokesSolver(8, 8, 1e-300, 1.0, {"nu": 0.01})
    except ValueError:
        pass
    else:
        raise AssertionError("unrepresentable grid spacing should be rejected")

    print("5. Audit failure, non-finite fields, and invalid numeric inputs are rejected " + PASS)


def test_time_and_resource_guards(orch: FurqanOrchestrator) -> None:
    """Tiny positive times work; runaway work is bounded by a step budget."""
    tiny = orch.run_experiment(
        "reaction_diffusion",
        {"nx": 8, "ny": 8, "Lx": 1.0, "Ly": 1.0},
        total_time=1e-13, target_dt=1e-13)
    assert tiny.completed
    assert abs(tiny.final_time - 1e-13) < 1e-25

    limited = orch.run_experiment(
        "reaction_diffusion",
        {"nx": 8, "ny": 8, "Lx": 1.0, "Ly": 1.0},
        total_time=0.01, target_dt=1e-3, max_steps=1)
    assert not limited.completed
    assert limited.n_steps == 1
    assert "step budget" in limited.halted_reason.lower()
    print("6. Tiny-time integration and maximum-step resource guard " + PASS)


def test_api_layer() -> None:
    """Step 5: FastAPI contract smoke test (no network sockets needed)."""
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        print("5. Skipping API test (fastapi/httpx not installed).")
        return
    from main_api import app

    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200, h.text
    body = h.json()
    assert body["status"] == "ok"
    assert set(body["registered_solvers"]) == {"navier_stokes", "reaction_diffusion"}
    print(f"5a. GET /health -> 200 {{engine: {body['engine']}}} {PASS}")

    r = client.post("/simulate", json={
        "solver_name": "navier_stokes",
        "params": {"nx": 64, "ny": 64, "nu": 0.01},
        "total_time": 0.2,
        "target_dt": 2e-3,
    })
    assert r.status_code == 200, r.text
    rep = r.json()
    assert rep["completed"] is True
    # Measured convergence of the divergence audit: residual ~ C*h^2
    # (9.4e-06 at nx=64, 3.8e-05 at nx=32).  nx=32 sits marginally above
    # the default 1e-4 engine tolerance, so the API test uses nx=64 where
    # the physics is comfortably converged.
    assert rep["verification"]["max_residual"] < 1e-4
    print(f"5b. POST /simulate navier_stokes -> 200 "
          f"(residual={rep['verification']['max_residual']:.2e}) {PASS}")

    r2 = client.post("/simulate", json={
        "solver_name": "reaction_diffusion",
        "params": {"nx": 32, "ny": 32, "Lx": 1.0, "Ly": 1.0},
        "total_time": 0.5,
        "target_dt": 1e-3,
    })
    assert r2.status_code == 200, r2.text
    print("5c. POST /simulate reaction_diffusion -> 200 {completed: true} " + PASS)

    # Hostile physics -> structured 422, not a crash.  Measured contract:
    # nx=8 + nu=1e-6 with target_dt=0.5 makes the CFL governor exhaust its
    # reduction budget and halt with a structured reason, which the API
    # layer must translate into HTTP 422 (never a 500).
    r3 = client.post("/simulate", json={
        "solver_name": "navier_stokes",
        "params": {"nx": 8, "ny": 8, "nu": 1e-6},
        "total_time": 20.0,
        "target_dt": 0.5,
    })
    assert r3.status_code == 422, f"expected 422, got {r3.status_code}: {r3.text}"
    detail = r3.json()["detail"]
    assert detail["error"] in ("simulation_halted", "simulation_blowup")
    print(f"5d. Hostile run -> 422 with physical message "
          f"'{str(detail['message'])[:60]}...' {PASS}")

    # Bad body -> Pydantic 422 validation.
    r4 = client.post("/simulate", json={"solver_name": "bogus", "total_time": -1})
    assert r4.status_code == 422, r4.text

    r5 = client.post(
        "/simulate",
        content='{"solver_name":"navier_stokes","total_time":0.1,'
                '"params":{"nx":8,"ny":8,"nu":Infinity}}',
        headers={"content-type": "application/json"},
    )
    assert r5.status_code == 422, r5.text

    r6 = client.post("/simulate", json={
        "solver_name": "navier_stokes",
        "total_time": 0.1,
        "unexpected_option": True,
    })
    assert r6.status_code == 422, r6.text
    print("5e. Invalid, non-finite, and unknown request fields -> 422 " + PASS)


def main() -> int:
    orch = build_orchestrator()
    test_navier_stokes(orch)
    test_reaction_diffusion(orch)
    test_blowup_guard(orch)
    test_audit_and_nonfinite_guards(orch)
    test_time_and_resource_guards(orch)
    test_api_layer()
    print("\nFurqan integration checks passed. Review README limitations before deployment.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
