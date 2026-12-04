"""
Furqan Universal -- Commercial API Layer (The Startup Shell)
============================================================

Exposes a local REST interface to the research engine using FastAPI and
Pydantic v2. It is not a production-secured public service.

Endpoints
---------
    GET  /health      -- liveness/readiness probe with engine telemetry.
    GET  /solvers     -- registry discovery (which physics plugins are live).
    POST /simulate    -- run an experiment with plugin-residual auditing; returns the
                        full ``ExperimentReport`` as JSON.

Error contract:
    * 400  bad physics parameters (raised by solver constructors)
    * 404  unknown solver name
    * 422  request-body validation failure (Pydantic) OR a physically
           halted simulation (blow-up guard) -- the latter carries a
           structured ``detail`` payload with forensic diagnostics.

Run locally (loopback only by default):
    uvicorn main_api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from furqan_engine import (
    BLOWUP_VELOCITY_LIMIT,
    DEFAULT_REL_TOL,
    MAX_EXPERIMENT_STEPS,
    FurqanOrchestrator,
    NavierStokesSolver,
    ReactionDiffusionSolver,
    SimulationBlowupError,
)

# ---------------------------------------------------------------------------
# Orchestrator bootstrap -- one mission controller per API process.
# Solvers register as plugins; the API layer never touches physics directly.
# ---------------------------------------------------------------------------
orchestrator = FurqanOrchestrator()
orchestrator.register_solver("navier_stokes", NavierStokesSolver)
orchestrator.register_solver("reaction_diffusion", ReactionDiffusionSolver)

app = FastAPI(
    title="Furqan Universal API",
    description=(
        "Research API for periodic Navier-Stokes and Gray-Scott simulations. "
        "Runs include finite-state checks and plugin-supplied numerical "
        "residual audits; these are not formal proofs of solver correctness."
    ),
    version="1.1.0",
)


def _json_safe_validation_detail(value: Any) -> Any:
    """Replace non-JSON numeric values in Pydantic error details."""
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, dict):
        return {str(key): _json_safe_validation_detail(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_validation_detail(item) for item in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Keep invalid NaN/Infinity inputs as a standards-compliant HTTP 422."""
    del request  # The response does not need request-specific context.
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": _json_safe_validation_detail(exc.errors())},
    )


# ===========================================================================
# Pydantic request/response models (type-safe contract at the boundary)
# ===========================================================================
class SolverParams(BaseModel):
    """Grid + physics parameters. Field validity is enforced here so the
    engine only ever sees numerically sane input."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    nx: int = Field(64, ge=8, le=512, description="Cells in x (periodic).")
    ny: int = Field(64, ge=8, le=512, description="Cells in y (periodic).")
    Lx: Optional[float] = Field(None, gt=0.0, le=100.0,
                                description="Domain length in x.")
    Ly: Optional[float] = Field(None, gt=0.0, le=100.0,
                                description="Domain length in y.")
    nu: float = Field(0.01, gt=0.0, le=100.0,
                      description="Kinematic viscosity [NS plugin].")
    F: float = Field(0.04, gt=0.0, le=1.0,
                     description="Feed rate [RD plugin].")
    k: float = Field(0.06, gt=0.0, le=1.0,
                     description="Removal rate [RD plugin].")
    Du: float = Field(0.16, gt=0.0, le=10.0,
                      description="Diffusivity of U [RD plugin].")
    Dv: float = Field(0.08, gt=0.0, le=10.0,
                      description="Diffusivity of V [RD plugin].")


class SimulationRequest(BaseModel):
    """POST /simulate body."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    solver_name: str = Field(..., description="'navier_stokes' or 'reaction_diffusion'.")
    params: SolverParams = Field(default_factory=SolverParams)
    total_time: float = Field(..., gt=0.0, le=100.0,
                              description="Final integration time.")
    target_dt: float = Field(1e-3, gt=0.0, le=1.0,
                             description="Requested step size; the CFL "
                                         "governor may shrink it.")
    rel_tol: float = Field(DEFAULT_REL_TOL, gt=0.0, le=1.0,
                           description="Plugin-supplied numerical residual tolerance.")
    max_steps: int = Field(
        MAX_EXPERIMENT_STEPS, ge=1, le=MAX_EXPERIMENT_STEPS,
        description="Hard upper bound on computational steps for this request.")

    @field_validator("solver_name")
    @classmethod
    def _known_solver(cls, v: str) -> str:
        if v not in orchestrator.available_solvers:
            raise ValueError(
                f"Unknown solver '{v}'. Available: "
                f"{orchestrator.available_solvers}")
        return v


class VerificationSummary(BaseModel):
    is_valid: bool
    max_residual: float
    laws_checked: list
    details: list


class ExperimentReportResponse(BaseModel):
    solver_name: str
    completed: bool
    halted_reason: Optional[str]
    final_time: Optional[float]
    n_steps: int
    final_state_summary: Dict[str, Optional[float]]
    final_state_min_summary: Dict[str, Optional[float]]
    verification: Dict[str, Any]
    verification_history_min_residual: float
    verification_history_max_residual: float
    analytic_error: Optional[Dict[str, Optional[float]]]
    stability_log: list
    wall_clock_seconds: float


class HealthResponse(BaseModel):
    status: str
    engine: str
    registered_solvers: list
    blowup_velocity_limit: float
    default_rel_tol: float
    uptime_seconds: float


# ===========================================================================
# Endpoints
# ===========================================================================
_STARTED_AT = time.time()


@app.get("/health", response_model=HealthResponse,
         summary="Liveness & engine telemetry")
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        engine="furqan_universal_core_v1",
        registered_solvers=orchestrator.available_solvers,
        blowup_velocity_limit=BLOWUP_VELOCITY_LIMIT,
        default_rel_tol=DEFAULT_REL_TOL,
        uptime_seconds=time.time() - _STARTED_AT,
    )


@app.get("/solvers", summary="Physics plugin registry")
def solvers() -> dict:
    return {"available": orchestrator.available_solvers}


@app.post("/simulate", response_model=ExperimentReportResponse,
          summary="Run a plugin-residual-audited multi-physics experiment")
def simulate(req: SimulationRequest) -> ExperimentReportResponse:
    """Execute the orchestration loop and serialise the report.

    Physical-blowup path: the orchestrator already converts imminent
    divergence into a structured halt *inside* the report (completed=False);
    if a :class:`SimulationBlowupError` nonetheless escapes (e.g. raised by
    a direct engine call), we translate it to HTTP 422 with full forensics.
    """
    params = req.params.model_dump(exclude_none=True)
    t0 = time.perf_counter()
    try:
        report = orchestrator.run_experiment(
            solver_name=req.solver_name,
            params=params,
            total_time=req.total_time,
            target_dt=req.target_dt,
            rel_tol=req.rel_tol,
            max_steps=req.max_steps,
        )
    except SimulationBlowupError as exc:
        # Structured physical error -> 422 Unprocessable Entity.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "simulation_blowup",
                "message": str(exc),
                **exc.as_dict(),
            },
        ) from exc
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Invalid physics parameters: {exc}") from exc

    payload = report.to_dict()
    payload["wall_clock_seconds"] = time.perf_counter() - t0

    # A halted experiment is still a valid HTTP answer (200) but flagged;
    # clients that prefer strictness can key off ``completed == False``.
    if not payload["completed"]:
        # Surface the physics failure loudly for commercial SLAs: 422.
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "simulation_halted",
                "message": payload["halted_reason"],
                "final_time": payload["final_time"],
                "n_steps": payload["n_steps"],
                "last_verification": payload["verification"],
            },
        )
    return ExperimentReportResponse(**payload)


# Convenience for local smoke tests: `python main_api.py`
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
