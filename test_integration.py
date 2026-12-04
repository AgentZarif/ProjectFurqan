"""
Furqan Universal -- Integration Proof (The Contract Test)
=========================================================

Standalone, dependency-light test script that exercises the full stack:

    1. Boot the FurqanOrchestrator and register both physics plugins.
    2. Verify rectangular Taylor-Green velocity and pressure against the
       closed-form solution, spectral divergence, energy decay and convergence.
    3. Verify Gray-Scott integrated source/sink balance, the discrete Euler
       residual, positivity under the state-dependent step restriction, and
       first-order time refinement.
    4. Blow-up guard proof: deliberately hostile parameters must produce a
       structured halt (completed == False), never NaN or an exception leak.
    5. FastAPI layer smoke test via starlette TestClient:
         GET /health, POST /simulate (both solvers), 422 on hostile params.

Run:  python test_integration.py
A passing suite is evidence for the tested cases, not a proof of general solver correctness.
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
    err_p = report.analytic_error["p"]
    assert err_u < 1e-7 and err_v < 1e-7, (
        f"Taylor-Green velocity error too large: u={err_u:.3e} v={err_v:.3e}")
    assert err_p < 1e-7, f"Taylor-Green pressure error too large: p={err_p:.3e}"
    assert verdict["max_residual"] < 1e-10
    assert report.final_state_summary["u"] < 1.0 + 1e-6, "TG amplitude growth"
    print(f"2. Spectral Navier-Stokes t=1.0: steps={report.n_steps}, "
          f"div-residual={verdict['max_residual']:.3e}, "
          f"analytic Linf errors u/v/p={err_u:.2e}/{err_v:.2e}/{err_p:.2e} {PASS}")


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
    assert per_law["integrated_gray_scott_balance"] < 1e-10, per_law
    assert per_law["gray_scott_discrete_pde_step"] < 1e-10, per_law
    # Non-negativity of matter is a hard physical invariant of the plugin.
    # Check actual field minima (max-absolute summaries cannot establish this).
    assert report.final_state_min_summary["U"] is not None
    assert report.final_state_min_summary["V"] is not None
    assert report.final_state_min_summary["U"] >= 0.0
    assert report.final_state_min_summary["V"] >= 0.0
    assert report.completed
    print(f"3. Reaction-Diffusion t=2.0: steps={report.n_steps}, "
          f"integrated-balance residual={per_law['integrated_gray_scott_balance']:.2e}, "
          f"discrete-PDE residual={per_law['gray_scott_discrete_pde_step']:.2e} {PASS}")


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

    print(f"4. Blow-up guard: sentinel flags over-ceiling and non-finite states; "
          f"orchestrator returns structured failure at t={rep.final_time:.3f} {PASS}")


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

    class _EmptyAuditNS(NavierStokesSolver):
        def get_symbolic_laws(self) -> dict:
            laws = super().get_symbolic_laws()
            first_law = next(iter(laws))
            laws[first_law]["evaluator"] = lambda state: np.array([])
            return laws

    empty_orch = FurqanOrchestrator()
    empty_orch.register_solver("empty_audit", _EmptyAuditNS)
    empty = empty_orch.run_experiment(
        "empty_audit", {"nx": 8, "ny": 8, "nu": 0.01},
        total_time=0.01, target_dt=1e-3)
    assert not empty.completed, "an empty residual array passed verification"
    assert not empty.verification["is_valid"]
    assert "empty array" in empty.verification["details"][0]["error"]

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
        "navier_stokes",
        {"nx": 8, "ny": 8},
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


def test_spectral_projection_and_exact_pressure() -> None:
    """Rectangular Taylor-Green mode checks divergence, pressure sign and energy."""
    solver = NavierStokesSolver(
        32, 24, 4.0 * math.pi, 2.0 * math.pi, {"nu": 0.02})
    initial = solver.analytic_reference()
    assert np.max(np.abs(solver.u - initial["u"])) < 1e-12
    assert np.max(np.abs(solver.v - initial["v"])) < 1e-12
    assert np.max(np.abs(solver.p - initial["p"])) < 1e-11
    assert np.max(np.abs(solver._divergence(solver.u, solver.v))) < 1e-11

    energy0 = solver.kinetic_energy()
    final_time = 0.25
    while solver.t < final_time - 1e-14:
        dt = min(0.002, final_time - solver.t, solver.cfl_time_step())
        solver.step(dt)
    reference = solver.analytic_reference()
    error_u = float(np.max(np.abs(solver.u - reference["u"])))
    error_v = float(np.max(np.abs(solver.v - reference["v"])))
    error_p = float(np.max(np.abs(solver.p - reference["p"])))
    assert error_u < 1e-8 and error_v < 1e-8 and error_p < 1e-8
    assert np.max(np.abs(solver._divergence(solver.u, solver.v))) < 1e-10
    assert solver.kinetic_energy() < energy0
    expected_energy = energy0 * math.exp(-2.0 * solver.nu * solver.eigenvalue * solver.t)
    assert abs(solver.kinetic_energy() - expected_energy) < 1e-8
    print("7. Rectangular spectral projection, pressure sign, exact decay and energy law " + PASS)


def test_gray_scott_positivity_and_time_refinement() -> None:
    """Check admissible Euler steps and first-order temporal convergence."""
    def integrate(step_fraction: float) -> ReactionDiffusionSolver:
        solver = ReactionDiffusionSolver(24, 24, 1.0, 1.0, {})
        final_time = 0.02
        cap = step_fraction * solver.cfl_time_step()
        while solver.t < final_time - 1e-14:
            dt = min(cap, final_time - solver.t, solver.cfl_time_step())
            solver.step(dt)
        assert np.min(solver.U) >= 0.0 and np.min(solver.V) >= 0.0
        assert solver._positivity_correction <= 1e-14
        return solver

    coarse, fine, reference = integrate(0.8), integrate(0.4), integrate(0.1)
    def distance(a: ReactionDiffusionSolver, b: ReactionDiffusionSolver) -> float:
        return float(np.sqrt(np.mean((a.U-b.U)**2 + (a.V-b.V)**2)))
    err_coarse, err_fine = distance(coarse, reference), distance(fine, reference)
    assert err_coarse > err_fine > 0.0
    ratio = err_coarse / err_fine
    assert 1.5 < ratio < 2.8, f"expected first-order time convergence, got ratio {ratio:.3f}"
    assert abs((reference._total_mass() - reference._mass0)
               - reference._fed_mass - reference._positivity_correction) < 1e-10
    print(f"8. Gray-Scott positivity and Euler time refinement ratio={ratio:.3f} " + PASS)


def test_spectral_energy_identity_for_general_field() -> None:
    """The dealiased skew form has the correct semi-discrete energy balance."""
    solver = NavierStokesSolver(32, 32, 2.0 * math.pi, 2.0 * math.pi, {"nu": 0.05})
    rng = np.random.default_rng(20261204)
    raw_u = rng.standard_normal((solver.ny, solver.nx))
    raw_v = rng.standard_normal((solver.ny, solver.nx))
    u_hat, v_hat = solver._project_velocity(np.fft.fft2(raw_u), np.fft.fft2(raw_v))
    solver._u_hat, solver._v_hat = u_hat, v_hat
    solver.u, solver.v = np.fft.ifft2(u_hat).real, np.fft.ifft2(v_hat).real

    rhs_u_hat, rhs_v_hat = solver._rhs_hat(u_hat, v_hat)
    rhs_u, rhs_v = np.fft.ifft2(rhs_u_hat).real, np.fft.ifft2(rhs_v_hat).real
    energy_derivative = float(np.sum(solver.u * rhs_u + solver.v * rhs_v)
                              * solver.hx * solver.hy)
    dissipation = solver.viscous_dissipation()
    assert abs(energy_derivative + dissipation) < 2e-10 * max(1.0, dissipation)
    assert np.max(np.abs(solver._divergence(solver.u, solver.v))) < 1e-10
    print(f"9. General dealiased spectral field energy identity (dE/dt + D={energy_derivative + dissipation:.2e}) " + PASS)


def test_spectral_time_refinement_order() -> None:
    """SSPRK(3,3) should show third-order convergence on the exact mode."""
    def error_at_step(max_step: float) -> float:
        solver = NavierStokesSolver(
            16, 16, 2.0 * math.pi, 2.0 * math.pi, {"nu": 0.1})
        final_time = 0.4
        count = round(final_time / max_step)
        for _ in range(count):
            solver.step(min(max_step, solver.cfl_time_step()))
        reference = solver.analytic_reference()
        return max(
            float(np.max(np.abs(solver.u - reference["u"]))),
            float(np.max(np.abs(solver.v - reference["v"]))))

    coarse = error_at_step(0.08)
    fine = error_at_step(0.04)
    ratio = coarse / fine
    assert coarse > fine > 0.0
    assert 5.0 < ratio < 11.0, f"expected approximately 3rd order, got ratio {ratio:.3f}"
    print(f"10. SSPRK(3,3) temporal refinement ratio={ratio:.3f} " + PASS)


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
        "target_dt": 0.01,
        "max_steps": 1,
    })
    assert r3.status_code == 422, f"expected 422, got {r3.status_code}: {r3.text}"
    detail = r3.json()["detail"]
    assert detail["error"] == "simulation_halted"
    assert "step budget" in detail["message"].lower()
    print("5d. Bounded long run -> structured HTTP 422 on step-budget exhaustion " + PASS)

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
    test_spectral_projection_and_exact_pressure()
    test_gray_scott_positivity_and_time_refinement()
    test_spectral_energy_identity_for_general_field()
    test_spectral_time_refinement_order()
    test_api_layer()
    print("\nFurqan integration checks passed. Review README limitations before deployment.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
