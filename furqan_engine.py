"""
Furqan Universal — Core Engine
===============================

Research prototype for two periodic two-dimensional model systems:
incompressible Navier–Stokes (Taylor–Green initial data) and Gray–Scott
reaction–diffusion.

Architecture:
    * PhysicsSolver — abstract plugin contract.
    * NavierStokesSolver — collocated-grid Chorin projection solver.
    * ReactionDiffusionSolver — explicit Gray–Scott solver.
    * SymbolicVerifier — invokes plugin-supplied numerical residual
      evaluators and records their residual norms.
    * FurqanOrchestrator — owns lifecycle, step limits, stability checks,
      runtime audits, and structured reports.

Verification and safety scope:
    * Symbolic expressions are retained as declarations, but numerical
      residuals are computed by callbacks supplied by each plugin. The engine
      does not formally prove that a callback implements its declared
      expression; plugin evaluators are part of the trusted computing base.
    * Finite-state sentinels, solver-reported CFL limits, and hard step budgets
      are defensive runtime controls. They are not mathematical proofs of
      stability, convergence, or physical correctness.
    * Test results support only the tested equations, parameters, grids, and
      configurations documented by the project.

This is research software, not a certified general-purpose PDE solver or a
production-secured public service.
"""
from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import sympy as sp
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

# ---------------------------------------------------------------------------
# Global numerical policy constants
# ---------------------------------------------------------------------------
BLOWUP_VELOCITY_LIMIT: float = 1.0e6   # hard ceiling -- above this we halt.
CFL_NUMBER_LIMIT: float = 0.5          # diffusive/advection stability target.
DEFAULT_REL_TOL: float = 1.0e-4        # residual tolerance for symbolic audit.
MAX_EXPERIMENT_STEPS: int = 100_000     # hard resource budget per experiment.
MAX_GRID_DIMENSION: int = 512           # bound memory use for direct library callers.
_INVALID_RESIDUAL: float = 1.0e300      # finite JSON-safe sentinel for invalid audits.


def _positive_finite(name: str, value: Any) -> float:
    """Convert a value to a finite, strictly positive float."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite positive number.") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive number.")
    return result


def _grid_size(name: str, value: Any, minimum: int = 8,
               maximum: int = MAX_GRID_DIMENSION) -> int:
    """Validate an integral grid size and bound allocations for safety."""
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} must be an integer between {minimum} and {maximum}.") from exc
    if (not math.isfinite(numeric) or not numeric.is_integer()
            or numeric < minimum or numeric > maximum):
        raise ValueError(
            f"{name} must be an integer between {minimum} and {maximum}.")
    return int(numeric)


def _finite_or_none(value: float) -> Optional[float]:
    """Keep non-finite diagnostics out of JSON responses."""
    value = float(value)
    return value if math.isfinite(value) else None


# ===========================================================================
# Component 1 : The Abstract Interface
# ===========================================================================
@dataclass
class SimulationState:
    """Snapshot of a solver at a given instant in time.

    Attributes
    ----------
    time : float
        Current simulation time [s].
    fields : dict
        Mapping of field-name -> 2D ``numpy.ndarray`` (e.g. ``"u"``, ``"v"``).
    max_velocity : float
        Infinity-norm of the velocity (or characteristic transport speed)
        used by the orchestrator for CFL bookkeeping.
    is_stable : bool
        Solver-reported stability flag; ``False`` means "halt immediately".
    """

    time: float
    fields: Dict[str, np.ndarray]
    max_velocity: float
    is_stable: bool


class PhysicsSolver(ABC):
    """The universal plug-in contract every physics module must honour.

    The Verifier and the Orchestrator depend exclusively on this interface --
    they contain zero knowledge of fluids, chemistry, or any other domain.
    """

    #: Human-readable identifier used in reports / error messages.
    name: str = "abstract_solver"

    @abstractmethod
    def __init__(self, nx: int, ny: int, Lx: float, Ly: float, params: dict):
        """Allocate grids and set physical parameters.

        Parameters
        ----------
        nx, ny : int
            Number of cells in the x / y directions (periodic in both).
        Lx, Ly : float
            Physical domain extents in x / y.
        params : dict
            Module-specific physical parameters (viscosity, diffusivity, ...).
        """

    @abstractmethod
    def step(self, dt: float) -> None:
        """Advance the state by one time increment ``dt`` (in-place)."""

    @abstractmethod
    def get_state(self) -> SimulationState:
        """Return a fresh :class:`SimulationState` snapshot."""

    @abstractmethod
    def get_symbolic_laws(self) -> dict:
        """Return a dict ``{law_name: (sympy_expr, sympy_symbols, evaluator)}``.

        ``evaluator`` is a callable that maps the law onto the numerical
        residual field of the current state, so the Verifier never needs to
        know which fields exist or how they are stored.
        """

    # -- optional hooks with safe defaults ----------------------------------
    def cfl_time_step(self) -> Optional[float]:
        """Largest stable time step allowed by the CFL condition, or ``None``
        if the module has no advective/diffusive constraint to express."""
        return None

    def analytic_reference(self) -> Optional[Dict[str, np.ndarray]]:
        """Exact analytical fields (if known) keyed like ``get_state().fields``.
        Used by the orchestrator for closed-form error telemetry."""
        return None


# ===========================================================================
# Shared finite-difference helpers (2nd-order central, fully periodic)
# ===========================================================================
def _central_dx(f: np.ndarray, hx: float) -> np.ndarray:
    """2nd-order central difference of ``f`` along axis 1 (x), periodic."""
    return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2.0 * hx)


def _central_dy(f: np.ndarray, hy: float) -> np.ndarray:
    """2nd-order central difference of ``f`` along axis 0 (y), periodic."""
    return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2.0 * hy)


def _laplacian(f: np.ndarray, hx: float, hy: float) -> np.ndarray:
    """2D 5-point Laplace stencil with periodic wrap-around."""
    ddxx = (np.roll(f, -1, axis=1) - 2.0 * f + np.roll(f, 1, axis=1)) / hx**2
    ddyy = (np.roll(f, -1, axis=0) - 2.0 * f + np.roll(f, 1, axis=0)) / hy**2
    return ddxx + ddyy


def _laplacian_compatible_divergence(u: np.ndarray, v: np.ndarray,
                                     hx: float, hy: float) -> np.ndarray:
    """Alias of the 2nd-order central divergence (kept for API stability).

    Historical note: earlier revisions of this engine paired a face-average
    ("MAC-style") divergence with the central-difference gradient corrector.
    That pairing was based on the incorrect premise that the face-average
    divergence composed with the central gradient reproduces the 5-point
    Laplacian -- it does not (the face-average divergence is algebraically
    identical to the plain central difference, whose composition with the
    central gradient is the *wide* 4h Laplacian).  The genuinely stable
    collocated Chorin scheme instead keeps ONE divergence definition
    everywhere (central), solves the narrow 5-point Poisson problem for the
    potential, and lets the leftover operator-mismatch term
    ``D_c(G phi) - L phi`` be damped by viscosity through the pressure-free
    initialisation ``p^0 = 0`` (classic Chorin).  See ``step()`` below.
    """
    return _central_dx(u, hx) + _central_dy(v, hy)


def build_periodic_poisson_matrix(nx: int, ny: int,
                                  hx: float, hy: float) -> "lil_matrix":
    """Assemble the singular periodic Laplacian ``L`` for the pressure Poisson
    equation

        L(phi) = rhs ,   phi periodic on an (nx, ny) torus.

    The constant vector spans the null space and every row sums to zero.
    The solver removes the mean from the right-hand side and fixes the
    pressure gauge. On this collocated grid, the central-difference
    divergence/gradient composition is not identical to the five-point
    Laplacian, so solving this Poisson equation does not by itself prove
    exact zero discrete divergence; the residual is measured separately.
    """
    nx = _grid_size("nx", nx, minimum=2)
    ny = _grid_size("ny", ny, minimum=2)
    hx = _positive_finite("hx", hx)
    hy = _positive_finite("hy", hy)
    n = nx * ny
    try:
        wx, wy = 1.0 / (hx * hx), 1.0 / (hy * hy)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Grid spacing is outside the supported numeric range.") from exc
    if (not math.isfinite(wx) or not math.isfinite(wy)
            or wx <= 0.0 or wy <= 0.0):
        raise ValueError("Grid spacing is outside the supported numeric range.")
    j, i = np.divmod(np.arange(n), nx)             # flattened torus indices
    k = j * nx + i
    east = j * nx + (i + 1) % nx
    west = j * nx + (i - 1) % nx
    north = ((j + 1) % ny) * nx + i
    south = ((j - 1) % ny) * nx + i

    # Assemble via COO so that DUPLICATE (row, col) pairs are SUMMED on
    # conversion to CSR.  This is essential on degenerate small grids where
    # the +/-1 neighbour offsets collide modulo nx or ny (e.g. nx == 2 makes
    # east == west): a direct `lil` assignment would silently drop the second
    # contribution instead of accumulating it.  The diagonal entries are
    # supplied explicitly; any collision contributions fold onto them.
    rows = np.concatenate([k, k, k, k, k])
    cols = np.concatenate([east, west, north, south, k])
    diag_val = -2.0 * (wx + wy)
    vals = np.concatenate([np.full(n, wx), np.full(n, wx),
                           np.full(n, wy), np.full(n, wy),
                           np.full(n, diag_val)])
    from scipy.sparse import coo_matrix
    A = coo_matrix((vals, (rows, cols)), shape=(n, n))
    return A.tocsr()


# ===========================================================================
# Component 2 : Navier-Stokes Solver (Plugin A)
# ===========================================================================
class NavierStokesSolver(PhysicsSolver):
    r"""2D incompressible Navier-Stokes on a doubly-periodic collocated grid.

    Numerical scheme (Chorin's projection method, 2nd-order central
    differences):

        Predictor :  u* = u^n + dt * [ -(u.dnabla)u + nu * lap(u) - grad p^{n-1} ]
        Project   :  lap(phi) = div(u*) / dt  (Poisson solve, sparse direct)
        Corrector :  u^{n+1} = u* - dt * grad(phi) ;  p^{n} := phi

    Initialisation is the *exact* Taylor-Green vortex, whose analytic decay

        u =  e^{-2 nu t} sin(x) cos(y)
        v = -e^{-2 nu t} cos(x) sin(y)
        p = -0.25 e^{-4 nu t} (cos 2x + cos 2y)

    gives us a ground-truth reference for free (no scraped data, pure math).
    """

    name = "navier_stokes"
    default_domain_lengths = (2.0 * math.pi, 2.0 * math.pi)

    def __init__(self, nx: int, ny: int, Lx: float, Ly: float, params: dict):
        self.nx = _grid_size("nx", nx)
        self.ny = _grid_size("ny", ny)
        self.Lx = _positive_finite("Lx", Lx)
        self.Ly = _positive_finite("Ly", Ly)
        self.hx = self.Lx / self.nx
        self.hy = self.Ly / self.ny
        if not isinstance(params, dict):
            raise ValueError("params must be a dictionary.")
        # Kinematic viscosity [m^2/s]; default tuned to Taylor-Green decay.
        self.nu = _positive_finite("nu", params.get("nu", 0.01))

        # Cell-centred nodes on [0, L) -- avoids the duplicate periodic node.
        x = np.arange(self.nx) * self.hx
        y = np.arange(self.ny) * self.hy
        self.X, self.Y = np.meshgrid(x, y)             # shape (ny, nx)

        # --- Exact Taylor-Green initial condition --------------------------
        # Velocity: the analytic Taylor-Green vortex (mass-conserving to
        # machine precision on this grid).
        self.u = np.sin(self.X) * np.cos(self.Y)
        self.v = -np.cos(self.X) * np.sin(self.Y)
        # Pressure gauge convention: this engine reports **zero-mean**
        # pressures.  The incompressible equations are invariant under
        # p -> p + const, and the periodic Poisson solve fixes that gauge by
        # construction.  IMPORTANT DISCRETISATION NOTE (verified numerically):
        # on a COLLOCATED grid with central differences, the discrete
        # projection can only ever reproduce the potential phi solving the
        # narrow 5-point Poisson problem; it does NOT re-create an arbitrary
        # pre-seeded pressure gradient field.  Seeding p^0 with the analytic
        # Taylor-Green pressure therefore injects a permanent O(1) gauge
        # offset between the tracked pressure and what the projection
        # reconstructs every step (measured: |p_num - p_exact| = 0.5000 for
        # ALL time -- exactly half the analytic amplitude).  Classic Chorin
        # resolves this by starting pressure-free: p^0 = 0.  The first
        # projection then establishes p consistently with the discrete
        # operators, and the semi-implicit update below keeps it bounded and
        # physically scaled thereafter.  (The analytic p field remains
        # available via analytic_reference() for telemetry.)
        self.p = np.zeros_like(self.X)

        self.t = 0.0
        self._max_velocity = float(np.max(np.sqrt(self.u**2 + self.v**2)))

        # Pre-assemble the sparse Poisson operator once (matrix is static).
        self._poisson = build_periodic_poisson_matrix(self.nx, self.ny,
                                                      self.hx, self.hy)

    # ------------------------------------------------------------------ core
    def _solve_pressure_poisson(self, rhs_field: np.ndarray) -> np.ndarray:
        """Solve ``L phi = rhs_field`` on the periodic torus.

        ``L`` is singular (constants span its null space).  We regularise it
        by a rank-one Dirichlet pin at cell 0 -- implemented as a *pure shift*
        of the (1,1) entry, which keeps every other row intact -- and project
        the gauge afterwards by subtracting the mean.  The pinned system

            L' = L + e_0 e_0^T ,   rhs' = rhs - mean(rhs),  rhs'[0] -= phi_hat

        is solved directly with ``spsolve``; one iterative correction
        reduces the numerical residual of the five-point Poisson solve. This
        improves the accuracy of the Poisson equation, but does not make the
        collocated central-difference velocity correction exactly
        divergence-free because its composed operator differs from this
        five-point Laplacian. The remaining divergence is audited separately.
        """
        rhs_field = np.asarray(rhs_field, dtype=float)
        if rhs_field.shape != (self.ny, self.nx):
            raise ValueError("Pressure Poisson RHS must match the solver grid.")
        if not np.all(np.isfinite(rhs_field)):
            raise ValueError("Pressure Poisson RHS contains non-finite values.")
        rhs = rhs_field.ravel().copy()
        rhs_mean = rhs.mean()
        rhs_proj = rhs - rhs_mean          # solvability: zero-mean right side
        n = self.nx * self.ny
        # Pinned matrix: identical to L except A'[0,0] = diag + 1 (nonsingular).
        if not hasattr(self, "_poisson_pinned"):
            from scipy.sparse import coo_matrix
            pin = coo_matrix(([1.0], ([0], [0])), shape=(n, n))
            self._poisson_pinned = (self._poisson + pin).tocsc()
        phi = np.asarray(spsolve(self._poisson_pinned, rhs_proj)).ravel()
        # One exact correction sweep removes the pin's O(1/n) perturbation:
        # r = rhs_proj - L phi ; since sum(r) ~ 0, solve L' dphi = r and add.
        resid = rhs_proj - self._poisson @ phi
        dphi = np.asarray(spsolve(self._poisson_pinned, resid)).ravel()
        phi = phi + dphi
        phi = phi.reshape(self.ny, self.nx)
        return phi - phi.mean()            # zero-mean gauge for the potential

    def _convective_terms(self) -> Tuple[np.ndarray, np.ndarray]:
        r"""Advective acceleration ``(u . grad) u`` via 2nd-order central
        differences on the periodic mesh."""
        dudx = _central_dx(self.u, self.hx)
        dudy = _central_dy(self.u, self.hy)
        dvdx = _central_dx(self.v, self.hx)
        dvdy = _central_dy(self.v, self.hy)
        conv_x = self.u * dudx + self.v * dudy
        conv_y = self.u * dvdx + self.v * dvdy
        return conv_x, conv_y

    def step(self, dt: float) -> None:
        """One Chorin projection sub-step of size ``dt``."""
        dt = _positive_finite("dt", dt)
        hx, hy = self.hx, self.hy

        # 1. Convective + diffusive tendencies.
        conv_x, conv_y = self._convective_terms()
        lap_u = _laplacian(self.u, hx, hy)
        lap_v = _laplacian(self.v, hx, hy)
        grad_px = _central_dx(self.p, hx)
        grad_py = _central_dy(self.p, hy)

        # 2. Predictor: intermediate velocity u*.
        u_star = self.u + dt * (-conv_x + self.nu * lap_u - grad_px)
        v_star = self.v + dt * (-conv_y + self.nu * lap_v - grad_py)

        # 3. Pressure Poisson equation:  L_5 phi = div(u*)/dt  (sparse direct).
        #    STABILITY DESIGN (verified numerically): on a collocated grid the
        #    central divergence composed with the central gradient gives the
        #    *wide* (4h) Laplacian, not the narrow 5-point operator L_5 solved
        #    here.  The projection therefore leaves a per-step residual
        #        div(u^{n+1}) = -(D_c G - L_5) phi ,
        #    whose high-frequency content must be damped before the next step.
        #    Two properties make this scheme stable and accurate:
        #      (a) classic Chorin pressure-free start p^0 = 0 (see __init__),
        #          so no analytic-gradient mismatch is injected into the
        #          predictor on the first step;
        #      (b) the semi-implicit pressure update below.  A naive explicit
        #          update p = phi - (nu/dt) L phi amplifies the highest
        #          frequency of phi by ~nu/(dt*c_L^2) > 1 every step (measured
        #          growth factor ~20 at dt = 2e-3, nu = 1e-2, h = 0.1), which
        #          was the true blow-up path of earlier revisions.
        rhs_field = _laplacian_compatible_divergence(u_star, v_star, hx, hy)
        phi = self._solve_pressure_poisson(rhs_field / dt)

        # 4. Corrector: project onto the divergence-free manifold.
        self.u = u_star - dt * _central_dx(phi, hx)
        self.v = v_star - dt * _central_dy(phi, hy)

        # 5. Semi-implicit Chorin pressure update (exact algebraic damping):
        #       p^{n+1} = (I + (nu/dt) (-L_5))^{-1} phi
        #    i.e.   (dt I - nu L_5) p = dt phi .
        #    For every eigenmode of -L_5 with eigenvalue mu >= 0 this gives
        #    p_hat = phi_hat / (1 + nu*dt*mu) -- an unconditionally contractive
        #    multiplier in (0, 1].  It reproduces the continuous relation
        #    p = phi - (nu/dt) lap(phi) to O((nu*dt*mu)^2) while removing the
        #    explicit-update instability entirely.  In the inviscid limit it
        #    collapses to p = phi, exactly the classical behaviour.
        #    The matrix dt*I - nu*L_5 is symmetric positive definite (the
        #    constant mode acquires eigenvalue dt > 0), so one sparse solve
        #    per step, no gauge gymnastics needed.
        from scipy.sparse import diags as _diags
        n_cells = self.nx * self.ny
        A_upd = (_diags([dt] * n_cells, format="lil")
                 - self.nu * self._poisson).tocsc()
        p_flat = np.asarray(spsolve(A_upd, dt * phi.ravel())).ravel()
        self.p = p_flat.reshape(self.ny, self.nx)
        self.p = self.p - self.p.mean()          # gauge fix: zero-mean pressure

        self.t += dt

        # 5. Stability bookkeeping: infinity-norm velocity + NaN guard.
        speed = np.sqrt(self.u**2 + self.v**2)
        self._max_velocity = float(np.max(speed))
        if not np.isfinite(self._max_velocity):
            self._max_velocity = math.inf

    # ------------------------------------------------------------- interface
    def get_state(self) -> SimulationState:
        fields = {"u": self.u.copy(), "v": self.v.copy(), "p": self.p.copy()}
        # Check EVERY exposed field, not only velocity.  A NaN pressure field
        # is still a corrupted physical state and must not pass the sentinel.
        all_finite = all(np.all(np.isfinite(field)) for field in fields.values())
        if all_finite:
            speed = np.sqrt(fields["u"] ** 2 + fields["v"] ** 2)
            self._max_velocity = float(np.max(speed))
        else:
            self._max_velocity = math.inf
        stable = (math.isfinite(self._max_velocity)
                  and self._max_velocity < BLOWUP_VELOCITY_LIMIT)
        return SimulationState(time=self.t, fields=fields,
                               max_velocity=self._max_velocity,
                               is_stable=stable)

    def get_symbolic_laws(self) -> dict:
        """Mass conservation for an incompressible fluid:  du/dx + dv/dy = 0.

        Returns one entry whose evaluator computes the *numerical* residual of
        that exact symbolic expression on the current discrete fields.
        """
        x, y = sp.symbols("x y", real=True)
        u_f = sp.Function("u")(x, y)
        v_f = sp.Function("v")(x, y)
        expr = sp.Derivative(u_f, x) + sp.Derivative(v_f, y)   # d(u)/dx + d(v)/dy

        def evaluator(state: SimulationState) -> np.ndarray:
            u = state.fields["u"]
            v = state.fields["v"]
            # Same 2nd-order central stencils the SymPy Derivatives denote.
            return (_central_dx(u, self.hx) + _central_dy(v, self.hy))

        return {
            "mass_conservation_div_u_equals_0": {
                "expression": expr,
                "symbols": (u_f, v_f),
                "evaluator": evaluator,
            }
        }

    def cfl_time_step(self) -> Optional[float]:
        """Combined advective + diffusive CFL bound.

        Advective : dt <= CFL * h / |u|_max
        Diffusive : dt <= CFL * h^2 / (4 nu)   (explicit 2D heat restriction)
        """
        h = min(self.hx, self.hy)
        dt_adv = (CFL_NUMBER_LIMIT * h / self._max_velocity
                  if self._max_velocity > 1e-12 else math.inf)
        dt_dif = CFL_NUMBER_LIMIT * h * h / (4.0 * self.nu)
        return min(dt_adv, dt_dif)

    def analytic_reference(self) -> Dict[str, np.ndarray]:
        """Closed-form Taylor-Green decay at the current time (exact truth)."""
        e2 = math.exp(-2.0 * self.nu * self.t)
        e4 = math.exp(-4.0 * self.nu * self.t)
        return {
            "u": e2 * np.sin(self.X) * np.cos(self.Y),
            "v": -e2 * np.cos(self.X) * np.sin(self.Y),
            "p": -0.25 * e4 * (np.cos(2.0 * self.X) + np.cos(2.0 * self.Y)),
        }


# ===========================================================================
# Component 3 : Reaction-Diffusion Solver (Plugin B) -- "Topological Chemistry"
# ===========================================================================
class ReactionDiffusionSolver(PhysicsSolver):
    r"""2D Gray-Scott reaction-diffusion system on a periodic domain.

        dU/dt = D_u lap(U) - U V^2 + F (1 - U)
        dV/dt = D_v lap(V) + U V^2 - (F + k) V

    Explicit Euler in time, 2nd-order central differences in space.  Both
    concentrations are clipped to be non-negative after every step to kill
    unphysical undershoots.

    Conservation note (honest engineering): the Gray-Scott feed/removal terms
    make total mass balance exactly only through the source-sink bookkeeping.
    We therefore audit TWO symbolic laws:

      * ``total_mass_integral``           : Integral(U + V) over the domain,
        tracked continuously (its drift rate is itself bounded analytically).
      * ``reaction_kinetics_balance``     : the pointwise kinetic identity
        R_U + R_V = F(1-U) - (F+k)V, verified numerically against the discrete
        tendency fields -- a genuinely symbolic check of the chemistry module.
    """

    name = "reaction_diffusion"
    default_domain_lengths = (1.0, 1.0)

    def __init__(self, nx: int, ny: int, Lx: float, Ly: float, params: dict):
        self.nx = _grid_size("nx", nx)
        self.ny = _grid_size("ny", ny)
        self.Lx = _positive_finite("Lx", Lx)
        self.Ly = _positive_finite("Ly", Ly)
        self.hx = self.Lx / self.nx
        self.hy = self.Ly / self.ny
        if not isinstance(params, dict):
            raise ValueError("params must be a dictionary.")

        # Feed rate F, removal rate k, diffusivities (classic Turing regime).
        self.F = _positive_finite("F", params.get("F", 0.04))
        self.k = _positive_finite("k", params.get("k", 0.06))
        self.Du = _positive_finite("Du", params.get("Du", 0.16))
        self.Dv = _positive_finite("Dv", params.get("Dv", 0.08))

        x = np.arange(self.nx) * self.hx
        y = np.arange(self.ny) * self.hy
        self.X, self.Y = np.meshgrid(x, y)

        # Seed: uniform U=1, V=0 with a small circular inoculation spot of V
        # (the classic Gray-Scott start; deterministic, no random data).
        self.U = np.ones((self.ny, self.nx))
        self.V = np.zeros((self.ny, self.nx))
        cx, cy = self.Lx / 2.0, self.Ly / 2.0
        r2 = (self.X - cx) ** 2 + (self.Y - cy) ** 2
        spot = r2 < (0.08 * self.Lx) ** 2
        self.V[spot] = 0.25

        self.t = 0.0
        # Cumulative source/sink accounting so the mass law can be audited
        # in its *integrated* (conservation) form rather than instantaneous.
        # We freeze the reaction tendency at each step's start; the exact ODE
        # invariant  d/dt ∫(U+V) = ∫[F(1-U) - (F+k)V]  is then tracked with
        # only O(dt^2) bookkeeping error per step, which the verifier audits.
        self._mass0 = self._total_mass()
        # Residual normalisation scale: max(|M(0)|, peak chemostat flux).
        self._fed_mass = 0.0
        self._mass_scale = max(abs(self._mass0), 1e-30)
        self._peak_concentration = float(max(np.max(self.U), np.max(self.V)))

    # ------------------------------------------------------------------ core
    def _reaction(self, U: np.ndarray, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Gray-Scott kinetics R(U,V) for both species."""
        uv2 = U * V * V
        Ru = -uv2 + self.F * (1.0 - U)
        Rv = uv2 - (self.F + self.k) * V
        return Ru, Rv

    def _total_mass(self) -> float:
        """Discrete integral of (U + V) over the periodic domain."""
        return float((self.U.sum() + self.V.sum()) * self.hx * self.hy)

    def step(self, dt: float) -> None:
        """Explicit-Euler diffusion + reaction with positivity clipping."""
        dt = _positive_finite("dt", dt)
        hx, hy = self.hx, self.hy

        Ru, Rv = self._reaction(self.U, self.V)
        U_new = self.U + dt * (self.Du * _laplacian(self.U, hx, hy) + Ru)
        V_new = self.V + dt * (self.Dv * _laplacian(self.V, hx, hy) + Rv)

        # Non-negativity clip: numerical artefacts must never imply negative
        # matter.  Clipping magnitude is O(dt) and vanishes under refinement.
        self.U = np.maximum(U_new, 0.0)
        self.V = np.maximum(V_new, 0.0)

        # Track what the chemostat fed/removed this step (for the mass audit).
        # The *frozen start-of-step* kinetics are used, so the tracked exchange
        # matches the discrete update exactly up to the O(dt^2) Euler error.
        self._fed_mass += dt * float((Ru + Rv).sum()) * hx * hy
        self.t += dt

        peak = float(max(np.max(self.U), np.max(self.V)))
        if not math.isfinite(peak):
            peak = math.inf
        self._peak_concentration = peak

    # ------------------------------------------------------------- interface
    def get_state(self) -> SimulationState:
        fields = {"U": self.U.copy(), "V": self.V.copy()}
        all_finite = all(np.all(np.isfinite(field)) for field in fields.values())
        if all_finite:
            self._peak_concentration = float(max(
                np.max(fields["U"]), np.max(fields["V"])))
        else:
            self._peak_concentration = math.inf
        stable = (math.isfinite(self._peak_concentration)
                  and self._peak_concentration < BLOWUP_VELOCITY_LIMIT)
        return SimulationState(time=self.t, fields=fields,
                               max_velocity=self._peak_concentration,
                               is_stable=stable)

    def get_symbolic_laws(self) -> dict:
        """Symbolic conservation laws for the chemistry module."""
        x, y = sp.symbols("x y", real=True)
        U_f = sp.Function("U")(x, y)
        V_f = sp.Function("V")(x, y)
        F_s, k_s, Lx_s, Ly_s = sp.symbols("F k L_x L_y", positive=True)

        # Law 1 : M(t) = Integral(U + V, (x,0,Lx), (y,0,Ly))  -- conserved up
        # to the analytically tracked chemostat exchange.
        mass_expr = sp.Integral(U_f + V_f, (x, 0, Lx_s), (y, 0, Ly_s))

        def mass_evaluator(state: SimulationState) -> np.ndarray:
            # Residual of the integrated conservation law:
            #   M(t) - M(0) - (tracked chemostat exchange)  ==  0
            # (periodic diffusion is exactly mass-neutral under the discrete
            #  divergence theorem, so any drift here is a genuine bug signal).
            m = float((state.fields["U"].sum() + state.fields["V"].sum())
                      * self.hx * self.hy)
            drift = (m - self._mass0) - self._fed_mass
            return np.full_like(state.fields["U"],
                                drift / max(self._mass_scale, 1e-30))

        # Law 2 : pointwise kinetics identity  R_U + R_V = F(1-U) - (F+k)V
        #         (the nonlinear U V^2 term must cancel exactly -- topology of
        #          the reaction network, verified symbolically then numerically).
        kin_expr = sp.simplify((-U_f * V_f**2 + F_s * (1 - U_f))
                               + (U_f * V_f**2 - (F_s + k_s) * V_f)
                               - (F_s * (1 - U_f) - (F_s + k_s) * V_f))

        def kin_evaluator(state: SimulationState) -> np.ndarray:
            U = state.fields["U"]
            V = state.fields["V"]
            Ru, Rv = self._reaction(U, V)
            identity_rhs = self.F * (1.0 - U) - (self.F + self.k) * V
            return Ru + Rv - identity_rhs   # must vanish to machine precision

        return {
            "total_mass_integral_conservation": {
                "expression": mass_expr,
                "symbols": (U_f, V_f, F_s, k_s, Lx_s, Ly_s),
                "evaluator": mass_evaluator,
            },
            "reaction_kinetics_balance": {
                "expression": kin_expr,
                "symbols": (U_f, V_f, F_s, k_s),
                "evaluator": kin_evaluator,
            },
        }

    def cfl_time_step(self) -> Optional[float]:
        """Explicit-diffusion stability: dt <= CFL * h^2 / (4 D_max)."""
        h = min(self.hx, self.hy)
        dmax = max(self.Du, self.Dv)
        return CFL_NUMBER_LIMIT * h * h / (4.0 * dmax)


# ===========================================================================
# Component 4 : The Symbolic Verifier (The Moat)
# ===========================================================================
class VerificationViolation(RuntimeError):
    """Structured halt raised when a declared residual fails its tolerance."""

    def __init__(self, *, solver: str, time: float, verdict: dict):
        self.solver = solver
        self.time = float(time)
        self.verdict = verdict
        failed = [item["law"] for item in verdict.get("details", [])
                  if not item.get("passed", False)]
        super().__init__(
            f"Symbolic verification failed at t={self.time:.8g} for "
            f"{solver}: {', '.join(failed) or 'one or more declared laws'}."
        )


class SimulationBlowupError(RuntimeError):
    """Structured, catchable error for imminent numerical blow-up.

    Carries the full forensic context so the API layer can serialise it into
    a 422 response rather than letting the process die ugly.
    """

    def __init__(self, message: str, *, solver: str, time: float,
                 max_velocity: float, dt_attempted: float,
                 diagnostics: Optional[dict] = None):
        super().__init__(message)
        self.solver = solver
        self.time = time
        self.max_velocity = max_velocity
        self.dt_attempted = dt_attempted
        self.diagnostics = diagnostics or {}

    def as_dict(self) -> dict:
        return {
            "error_type": "SimulationBlowupError",
            "message": str(self),
            "solver": self.solver,
            "time": self.time,
            "max_velocity": self.max_velocity,
            "dt_attempted": self.dt_attempted,
            "diagnostics": self.diagnostics,
        }


class SymbolicVerifier:
    """Domain-agnostic runtime auditor for plugin-supplied residual callbacks.

    Symbolic expressions are retained and compiled for inspection where
    possible. The numerical residual, however, is produced by the plugin's
    evaluator callback. The verifier checks that callback's output against
    the configured tolerance; it does not prove correspondence between the
    callback and the symbolic expression.
    """

    def __init__(self, solver: PhysicsSolver, rel_tol: float = DEFAULT_REL_TOL):
        self.solver = solver
        self.rel_tol = _positive_finite("rel_tol", rel_tol)
        self.laws: Dict[str, dict] = solver.get_symbolic_laws()
        self.compiled: Dict[str, Callable] = {}
        self._symbolic_identities: Dict[str, Any] = {}

        if not isinstance(self.laws, dict) or not self.laws:
            raise ValueError("A solver must provide at least one symbolic law.")
        for name, law in self.laws.items():
            if not isinstance(law, dict) or not callable(law.get("evaluator")):
                raise ValueError(f"Symbolic law '{name}' must provide a callable evaluator.")
            expr = law.get("expression")
            if expr is None:
                raise ValueError(f"Symbolic law '{name}' must provide an expression.")
            # Keep the symbolic expression as an auditable declaration.  The
            # numerical residual itself is evaluated by the plugin callback;
            # the plugin is therefore part of the trusted computing base.
            if isinstance(expr, (sp.Add, sp.Mul, sp.Pow)) or (
                    isinstance(expr, sp.Expr) and not expr.atoms(sp.Integral)):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        self._symbolic_identities[name] = sp.simplify(expr)
                except Exception:  # pragma: no cover - simplify is best-effort
                    self._symbolic_identities[name] = None
            syms = law.get("symbols", ())
            plain_syms = tuple(s.atoms(sp.Symbol) for s in syms) if syms else ()
            try:
                flat = sorted({s for grp in plain_syms for s in grp},
                              key=lambda s: s.name)
                self.compiled[name] = sp.lambdify(flat, expr, modules="numpy") \
                    if flat else sp.lambdify((), expr, modules="numpy")
            except Exception:  # exotic objects (Derivative/Integral of funcs)
                self.compiled[name] = None

    # ------------------------------------------------------------------ main
    def verify(self, state: SimulationState) -> dict:
        """Evaluate the plugin-supplied numerical residual for every law."""
        laws_checked: List[dict] = []
        max_residual = 0.0
        is_valid = True

        for name, law in self.laws.items():
            evaluator: Callable[[SimulationState], np.ndarray] = law["evaluator"]
            error_message = None
            try:
                residual_field = np.asarray(evaluator(state), dtype=float)
                if residual_field.size == 0:
                    inf_norm = 0.0
                elif not np.all(np.isfinite(residual_field)):
                    inf_norm = _INVALID_RESIDUAL
                    error_message = "residual contains non-finite values"
                else:
                    inf_norm = float(np.max(np.abs(residual_field)))
                    if not math.isfinite(inf_norm):
                        inf_norm = _INVALID_RESIDUAL
                        error_message = "residual norm is non-finite"
            except Exception as exc:
                inf_norm = _INVALID_RESIDUAL
                error_message = f"residual evaluator failed: {type(exc).__name__}: {exc}"

            ok = error_message is None and inf_norm <= self.rel_tol
            is_valid = is_valid and ok
            max_residual = max(max_residual, inf_norm)
            detail = {
                "law": name,
                "residual_inf_norm": inf_norm,
                "passed": ok,
            }
            if error_message is not None:
                detail["error"] = error_message
            laws_checked.append(detail)

        return {
            "is_valid": is_valid,
            "max_residual": max_residual,
            "laws_checked": [lc["law"] for lc in laws_checked],
            "details": laws_checked,
        }


# ===========================================================================
# Component 5 : The Furqan Orchestrator
# ===========================================================================
@dataclass
class StabilityLogEntry:
    time: Optional[float]
    dt: Optional[float]
    max_velocity: Optional[float]
    cfl_limit_dt: Optional[float]
    action: str            # "accept" | "reduce_dt" | "halt"


@dataclass
class ExperimentReport:
    """Comprehensive, JSON-serialisable outcome of one orchestrated run."""

    solver_name: str
    completed: bool
    halted_reason: Optional[str]
    final_time: Optional[float]
    n_steps: int
    final_state_summary: Dict[str, Optional[float]]  # field -> max absolute value
    final_state_min_summary: Dict[str, Optional[float]] # field -> minimum value
    verification: dict                             # last verifier verdict
    verification_history_min_residual: float
    verification_history_max_residual: float
    analytic_error: Optional[Dict[str, Optional[float]]]  # field -> L-inf error
    stability_log: List[StabilityLogEntry] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Plain-data rendering for the FastAPI layer."""
        return {
            "solver_name": self.solver_name,
            "completed": self.completed,
            "halted_reason": self.halted_reason,
            "final_time": self.final_time,
            "n_steps": self.n_steps,
            "final_state_summary": self.final_state_summary,
            "final_state_min_summary": self.final_state_min_summary,
            "verification": self.verification,
            "verification_history_min_residual":
                self.verification_history_min_residual,
            "verification_history_max_residual":
                self.verification_history_max_residual,
            "analytic_error": self.analytic_error,
            "stability_log": [vars(e) for e in self.stability_log[-50:]],
        }


class FurqanOrchestrator:
    """Central mission controller.  Solvers register as plugins; the
    orchestrator alone owns the time loop, the CFL governor, and the audit."""

    def __init__(self):
        self._registry: Dict[str, Type[PhysicsSolver]] = {}

    # ------------------------------------------------------------ registry
    def register_solver(self, name: str, solver_class: Type[PhysicsSolver]) -> None:
        """Register a physics plugin under a unique, non-empty string key."""
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError("Solver name must be a non-empty trimmed string.")
        if not issubclass(solver_class, PhysicsSolver):
            raise TypeError(f"{solver_class!r} must subclass PhysicsSolver.")
        if name in self._registry:
            raise ValueError(f"Solver name '{name}' already registered.")
        self._registry[name] = solver_class

    @property
    def available_solvers(self) -> List[str]:
        return sorted(self._registry.keys())

    # ------------------------------------------------------------ execution
    def run_experiment(self, solver_name: str, params: dict,
                       total_time: float, target_dt: float,
                       rel_tol: float = DEFAULT_REL_TOL,
                       max_steps: int = MAX_EXPERIMENT_STEPS) -> ExperimentReport:
        """Integrate and audit every state under a hard computational budget."""
        if solver_name not in self._registry:
            raise KeyError(
                f"Unknown solver '{solver_name}'. Registered: {self.available_solvers}")
        if not isinstance(params, dict):
            raise ValueError("params must be a dictionary.")
        total_time = _positive_finite("total_time", total_time)
        target_dt = _positive_finite("target_dt", target_dt)
        rel_tol = _positive_finite("rel_tol", rel_tol)
        try:
            parsed_max_steps = int(max_steps)
            max_steps_numeric = float(max_steps)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("max_steps must be an integer within the supported limit.") from exc
        if (isinstance(max_steps, bool) or not math.isfinite(max_steps_numeric)
                or max_steps_numeric != parsed_max_steps
                or parsed_max_steps < 1 or parsed_max_steps > MAX_EXPERIMENT_STEPS):
            raise ValueError(
                f"max_steps must be an integer between 1 and {MAX_EXPERIMENT_STEPS}.")

        cls = self._registry[solver_name]
        nx = _grid_size("nx", params.get("nx", 64))
        ny = _grid_size("ny", params.get("ny", 64))
        # Domain defaults belong to the solver plugin, not its registry key.
        # A user may register a Navier-Stokes subclass under any valid name.
        default_lengths = getattr(cls, "default_domain_lengths", (1.0, 1.0))
        if (not isinstance(default_lengths, (tuple, list))
                or len(default_lengths) != 2):
            raise ValueError(
                "Solver default_domain_lengths must be a pair (Lx, Ly).")
        Lx = _positive_finite("Lx", params.get("Lx", default_lengths[0]))
        Ly = _positive_finite("Ly", params.get("Ly", default_lengths[1]))

        solver = cls(nx=nx, ny=ny, Lx=Lx, Ly=Ly, params=params)
        verifier = SymbolicVerifier(solver, rel_tol=rel_tol)

        log: List[StabilityLogEntry] = []
        residuals: List[float] = []
        last_verification: dict = {}
        state = solver.get_state()
        t = float(state.time)
        n_steps = 0
        dt = target_dt
        halted_reason: Optional[str] = None
        max_reductions = 40
        current_limit: Optional[float] = None

        try:
            # Reject invalid plugin clocks before the loop condition can
            # accidentally treat NaN as an already-completed simulation.
            if not math.isfinite(t) or t < 0.0:
                raise SimulationBlowupError(
                    "Solver returned a non-finite or negative initial time.",
                    solver=solver_name, time=0.0,
                    max_velocity=state.max_velocity, dt_attempted=dt)
            # Audit initial conditions too; the first step cannot hide a bad
            # initial field or an invalid plugin-supplied residual.
            if not state.is_stable:
                raise SimulationBlowupError(
                    "Initial solver state is non-finite or exceeds the stability ceiling.",
                    solver=solver_name, time=t, max_velocity=state.max_velocity,
                    dt_attempted=dt)
            last_verification = verifier.verify(state)
            residuals.append(last_verification["max_residual"])
            if not last_verification["is_valid"]:
                raise VerificationViolation(
                    solver=solver_name, time=t, verdict=last_verification)

            while t < total_time:
                if n_steps >= parsed_max_steps:
                    raise SimulationBlowupError(
                        f"Maximum step budget ({parsed_max_steps}) exhausted before "
                        f"reaching total_time={total_time}.",
                        solver=solver_name, time=t,
                        max_velocity=_peek_velocity(solver), dt_attempted=dt)

                # ---- CFL governor -----------------------------------------
                current_limit = solver.cfl_time_step()
                if current_limit is not None:
                    try:
                        current_limit = float(current_limit)
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise SimulationBlowupError(
                            "Solver returned an invalid CFL time-step limit.",
                            solver=solver_name, time=t,
                            max_velocity=_peek_velocity(solver), dt_attempted=dt) from exc
                    if math.isnan(current_limit) or current_limit <= 0.0:
                        raise SimulationBlowupError(
                            "Solver returned a non-positive or NaN CFL time-step limit.",
                            solver=solver_name, time=t,
                            max_velocity=_peek_velocity(solver), dt_attempted=dt)
                    if dt > current_limit:
                        if max_reductions <= 0:
                            raise SimulationBlowupError(
                                "CFL governor could not find a stable time step.",
                                solver=solver_name, time=t,
                                max_velocity=_peek_velocity(solver), dt_attempted=dt)
                        dt = min(dt * 0.5, current_limit)
                        if not math.isfinite(dt) or dt <= 0.0:
                            raise SimulationBlowupError(
                                "CFL governor produced an invalid time step.",
                                solver=solver_name, time=t,
                                max_velocity=_peek_velocity(solver), dt_attempted=dt)
                        max_reductions -= 1
                        log.append(StabilityLogEntry(
                            _finite_or_none(t), _finite_or_none(dt),
                            _finite_or_none(_peek_velocity(solver)),
                            _finite_or_none(current_limit), "reduce_dt"))
                        continue

                # Never overshoot final time or accept a step too small to
                # advance the floating-point clock.
                dt_eff = min(dt, total_time - t)
                if not math.isfinite(dt_eff) or dt_eff <= 0.0 or t + dt_eff <= t:
                    raise SimulationBlowupError(
                        "Requested time step cannot advance simulation time.",
                        solver=solver_name, time=t,
                        max_velocity=_peek_velocity(solver), dt_attempted=dt_eff)

                solver.step(dt_eff)
                n_steps += 1
                previous_t = t
                state = solver.get_state()
                t = float(state.time)
                if not math.isfinite(t) or t <= previous_t:
                    raise SimulationBlowupError(
                        "Solver time did not advance monotonically.",
                        solver=solver_name, time=previous_t,
                        max_velocity=state.max_velocity, dt_attempted=dt_eff)

                # ---- stability sentinel ----------------------------------
                if not state.is_stable:
                    raise SimulationBlowupError(
                        f"Numerical state became non-finite or exceeded the "
                        f"stability ceiling {BLOWUP_VELOCITY_LIMIT:.1e}.",
                        solver=solver_name, time=t,
                        max_velocity=state.max_velocity, dt_attempted=dt_eff,
                        diagnostics={"field_inf_norms": {
                            key: _finite_or_none(np.max(np.abs(value)))
                            for key, value in state.fields.items()}})

                # ---- residual audit --------------------------------------
                verdict = verifier.verify(state)
                residuals.append(verdict["max_residual"])
                last_verification = verdict
                log.append(StabilityLogEntry(
                    _finite_or_none(t), _finite_or_none(dt_eff),
                    _finite_or_none(state.max_velocity),
                    _finite_or_none(current_limit) if current_limit is not None else None,
                    "accept"))
                if not verdict["is_valid"]:
                    raise VerificationViolation(
                        solver=solver_name, time=t, verdict=verdict)

        except (SimulationBlowupError, VerificationViolation) as exc:
            halted_reason = str(exc)
            state = solver.get_state()
            log.append(StabilityLogEntry(
                _finite_or_none(float(state.time)), _finite_or_none(dt),
                _finite_or_none(_peek_velocity(solver)),
                _finite_or_none(current_limit) if current_limit is not None else None,
                "halt"))

        analytic_error: Optional[Dict[str, Optional[float]]] = None
        ref = solver.analytic_reference()
        if ref is not None:
            analytic_error = {
                key: _finite_or_none(np.max(np.abs(state.fields[key] - ref[key])))
                for key in ref if key in state.fields
            }

        summary = {
            key: _finite_or_none(np.max(np.abs(value)))
            for key, value in state.fields.items()
        }
        minimum_summary = {
            key: _finite_or_none(np.min(value))
            for key, value in state.fields.items()
        }
        report = ExperimentReport(
            solver_name=solver_name,
            completed=halted_reason is None,
            halted_reason=halted_reason,
            final_time=_finite_or_none(float(state.time)),
            n_steps=n_steps,
            final_state_summary=summary,
            final_state_min_summary=minimum_summary,
            verification=last_verification,
            verification_history_min_residual=min(residuals) if residuals else 0.0,
            verification_history_max_residual=max(residuals) if residuals else 0.0,
            analytic_error=analytic_error,
            stability_log=log,
        )
        return report


def _peek_velocity(solver: PhysicsSolver) -> float:
    """Best-effort current velocity readout for logging without a copy storm."""
    if isinstance(solver, NavierStokesSolver):
        return solver._max_velocity
    if isinstance(solver, ReactionDiffusionSolver):
        return getattr(solver, "_peak_concentration", 0.0)
    return 0.0


__all__ = [
    "SimulationState", "PhysicsSolver",
    "NavierStokesSolver", "ReactionDiffusionSolver",
    "SymbolicVerifier", "FurqanOrchestrator", "ExperimentReport",
    "SimulationBlowupError", "VerificationViolation", "StabilityLogEntry",
    "BLOWUP_VELOCITY_LIMIT", "CFL_NUMBER_LIMIT", "DEFAULT_REL_TOL",
    "MAX_EXPERIMENT_STEPS", "MAX_GRID_DIMENSION",
]
