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


def build_periodic_poisson_matrix(nx: int, ny: int,
                                  hx: float, hy: float) -> "csr_matrix":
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
    r"""2D incompressible Navier-Stokes on a doubly-periodic rectangular torus.

    Fourier pseudo-spectral spatial discretization, 2/3 de-aliasing, Leray
    projection, and SSPRK(3,3) time stepping. Viscous diffusion is explicit;
    cfl_time_step() supplies conservative advective/diffusive bounds.

    The initial condition is generated by psi=A sin(kx*x) sin(ky*y),
    u=d_y psi, v=-d_x psi, with kx=2*pi/Lx and ky=2*pi/Ly. This is
    divergence-free on every rectangular periodic domain and decays exactly
    as exp(-nu*(kx**2+ky**2)*t).
    """

    name = "navier_stokes"
    default_domain_lengths = (2.0 * math.pi, 2.0 * math.pi)

    def __init__(self, nx: int, ny: int, Lx: float, Ly: float, params: dict):
        self.nx, self.ny = _grid_size("nx", nx), _grid_size("ny", ny)
        self.Lx, self.Ly = _positive_finite("Lx", Lx), _positive_finite("Ly", Ly)
        self.hx, self.hy = self.Lx / self.nx, self.Ly / self.ny
        if not isinstance(params, dict):
            raise ValueError("params must be a dictionary.")
        self.nu = _positive_finite("nu", params.get("nu", 0.01))

        self.x = np.arange(self.nx) * self.hx
        self.y = np.arange(self.ny) * self.hy
        self.X, self.Y = np.meshgrid(self.x, self.y)
        self.kx0, self.ky0 = 2.0 * math.pi / self.Lx, 2.0 * math.pi / self.Ly
        if not math.isfinite(self.kx0) or not math.isfinite(self.ky0):
            raise ValueError("Domain lengths produce unrepresentable spectral wavenumbers.")
        # Multiplication (rather than Python's ** operator) yields inf on
        # overflow, which is caught by the finite check below.
        self.eigenvalue = self.kx0 * self.kx0 + self.ky0 * self.ky0
        if not math.isfinite(self.eigenvalue):
            raise ValueError("Domain lengths produce unrepresentable spectral wavenumbers.")
        self.amplitude = 1.0
        self.psi0 = (self.amplitude * np.sin(self.kx0 * self.X)
                     * np.sin(self.ky0 * self.Y))
        self._u0 = (self.amplitude * self.ky0
                    * np.sin(self.kx0 * self.X) * np.cos(self.ky0 * self.Y))
        self._v0 = (-self.amplitude * self.kx0
                    * np.cos(self.kx0 * self.X) * np.sin(self.ky0 * self.Y))

        kx = 2.0 * math.pi * np.fft.fftfreq(self.nx, d=self.hx)
        ky = 2.0 * math.pi * np.fft.fftfreq(self.ny, d=self.hy)
        self.KX, self.KY = np.meshgrid(kx, ky)
        self.K2 = self.KX**2 + self.KY**2
        if not np.all(np.isfinite(self.K2)):
            raise ValueError("Domain lengths produce unrepresentable spectral wavenumbers.")
        mode_x = np.fft.fftfreq(self.nx) * self.nx
        mode_y = np.fft.fftfreq(self.ny) * self.ny
        mx, my = np.meshgrid(mode_x, mode_y)
        # Strictly below N/3 prevents quadratic products at the cutoff from
        # wrapping exactly onto an opposite retained mode when N is divisible
        # by three (the usual 2/3 anti-aliasing condition).
        self._dealias = ((np.abs(mx) < self.nx / 3.0)
                         & (np.abs(my) < self.ny / 3.0))
        self._nonzero = self.K2 > 0.0
        if not np.any(self._dealias & self._nonzero):
            raise ValueError("Grid is too small to retain non-constant spectral modes.")

        self._u_hat = np.fft.fft2(self._u0) * self._dealias
        self._v_hat = np.fft.fft2(self._v0) * self._dealias
        self._u_hat, self._v_hat = self._project_velocity(self._u_hat, self._v_hat)
        self.u, self.v = np.fft.ifft2(self._u_hat).real, np.fft.ifft2(self._v_hat).real
        self.t = 0.0
        self.p = np.zeros_like(self.u)
        self._update_pressure()
        self._max_velocity = float(np.max(np.hypot(self.u, self.v)))

    def _project_velocity(self, u_hat: np.ndarray,
                          v_hat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply P(k)=I-kk^T/|k|^2, leaving the spatial mean unchanged."""
        u_hat = np.asarray(u_hat, dtype=complex) * self._dealias
        v_hat = np.asarray(v_hat, dtype=complex) * self._dealias
        dot = self.KX * u_hat + self.KY * v_hat
        factor = np.zeros_like(dot)
        np.divide(dot, self.K2, out=factor, where=self._nonzero)
        return ((u_hat - self.KX * factor) * self._dealias,
                (v_hat - self.KY * factor) * self._dealias)

    def _nonlinear_terms_hat(self, u_hat: np.ndarray,
                             v_hat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Dealiased skew-symmetric form of the convective acceleration."""
        u_hat, v_hat = self._project_velocity(u_hat, v_hat)
        u, v = np.fft.ifft2(u_hat).real, np.fft.ifft2(v_hat).real
        ux = np.fft.ifft2(1j * self.KX * u_hat).real
        uy = np.fft.ifft2(1j * self.KY * u_hat).real
        vx = np.fft.ifft2(1j * self.KX * v_hat).real
        vy = np.fft.ifft2(1j * self.KY * v_hat).real

        adv_u = np.fft.fft2(u * ux + v * uy) * self._dealias
        adv_v = np.fft.fft2(u * vx + v * vy) * self._dealias
        uu = np.fft.fft2(u * u) * self._dealias
        uv = np.fft.fft2(u * v) * self._dealias
        vv = np.fft.fft2(v * v) * self._dealias
        cons_u = 1j * self.KX * uu + 1j * self.KY * uv
        cons_v = 1j * self.KX * uv + 1j * self.KY * vv
        return (0.5 * (adv_u + cons_u) * self._dealias,
                0.5 * (adv_v + cons_v) * self._dealias)

    def _rhs_hat(self, u_hat: np.ndarray,
                 v_hat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        nonlinear_u, nonlinear_v = self._nonlinear_terms_hat(u_hat, v_hat)
        nonlinear_u, nonlinear_v = self._project_velocity(nonlinear_u, nonlinear_v)
        return ((-nonlinear_u - self.nu * self.K2 * u_hat) * self._dealias,
                (-nonlinear_v - self.nu * self.K2 * v_hat) * self._dealias)

    def _update_pressure(self) -> None:
        """Recover p from Δp=-div((u dot grad)u), with zero-mean gauge."""
        nonlinear_u, nonlinear_v = self._nonlinear_terms_hat(self._u_hat, self._v_hat)
        pressure_hat = np.zeros_like(nonlinear_u)
        rhs = 1j * (self.KX * nonlinear_u + self.KY * nonlinear_v)
        np.divide(rhs, self.K2, out=pressure_hat, where=self._nonzero)
        self.p = np.fft.ifft2(pressure_hat * self._dealias).real
        self.p -= float(np.mean(self.p))

    def step(self, dt: float) -> None:
        dt = _positive_finite("dt", dt)
        limit = self.cfl_time_step()
        if math.isfinite(limit) and dt > limit * (1.0 + 1.0e-12):
            raise ValueError(f"dt={dt:.6g} exceeds stability bound {limit:.6g}.")

        u0, v0 = self._u_hat, self._v_hat
        fu0, fv0 = self._rhs_hat(u0, v0)
        u1, v1 = self._project_velocity(u0 + dt * fu0, v0 + dt * fv0)
        fu1, fv1 = self._rhs_hat(u1, v1)
        u2, v2 = self._project_velocity(
            0.75 * u0 + 0.25 * (u1 + dt * fu1),
            0.75 * v0 + 0.25 * (v1 + dt * fv1))
        fu2, fv2 = self._rhs_hat(u2, v2)
        u3, v3 = self._project_velocity(
            (u0 + 2.0 * (u2 + dt * fu2)) / 3.0,
            (v0 + 2.0 * (v2 + dt * fv2)) / 3.0)

        self._u_hat, self._v_hat = u3, v3
        self.u, self.v = np.fft.ifft2(u3).real, np.fft.ifft2(v3).real
        self.t += dt
        self._update_pressure()
        self._max_velocity = float(np.max(np.hypot(self.u, self.v)))
        if not math.isfinite(self._max_velocity):
            self._max_velocity = math.inf

    def _divergence(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        u_hat, v_hat = np.fft.fft2(u), np.fft.fft2(v)
        return np.fft.ifft2(1j * (self.KX * u_hat + self.KY * v_hat)).real

    def get_state(self) -> SimulationState:
        fields = {"u": self.u.copy(), "v": self.v.copy(), "p": self.p.copy()}
        finite = all(np.all(np.isfinite(a)) for a in fields.values())
        if finite:
            self._max_velocity = float(np.max(np.hypot(fields["u"], fields["v"])))
        else:
            self._max_velocity = math.inf
        stable = (math.isfinite(self.t) and self.t >= 0.0 and finite
                  and math.isfinite(self._max_velocity)
                  and self._max_velocity < BLOWUP_VELOCITY_LIMIT)
        return SimulationState(self.t, fields, self._max_velocity, stable)

    def get_symbolic_laws(self) -> dict:
        x, y = sp.symbols("x y", real=True)
        u_f, v_f = sp.Function("u")(x, y), sp.Function("v")(x, y)
        expr = sp.Derivative(u_f, x) + sp.Derivative(v_f, y)

        def evaluator(state: SimulationState) -> np.ndarray:
            return self._divergence(state.fields["u"], state.fields["v"])

        return {"spectral_incompressibility": {
            "expression": expr, "symbols": (u_f, v_f), "evaluator": evaluator}}

    def cfl_time_step(self) -> Optional[float]:
        adv_rate = float(np.max(np.abs(self.u) / self.hx + np.abs(self.v) / self.hy))
        dt_adv = CFL_NUMBER_LIMIT / adv_rate if adv_rate > 1.0e-14 else math.inf
        retained = self.K2[self._dealias]
        max_k2 = float(np.max(retained)) if retained.size else 0.0
        dt_diff = 1.0 / (self.nu * max_k2) if max_k2 > 0.0 else math.inf
        limit = min(dt_adv, dt_diff)
        return limit if math.isfinite(limit) else None

    def kinetic_energy(self) -> float:
        return 0.5 * float(np.sum(self.u**2 + self.v**2)) * self.hx * self.hy

    def viscous_dissipation(self) -> float:
        ux = np.fft.ifft2(1j * self.KX * self._u_hat).real
        uy = np.fft.ifft2(1j * self.KY * self._u_hat).real
        vx = np.fft.ifft2(1j * self.KX * self._v_hat).real
        vy = np.fft.ifft2(1j * self.KY * self._v_hat).real
        return self.nu * float(np.sum(ux**2 + uy**2 + vx**2 + vy**2)) * self.hx * self.hy

    def analytic_reference(self) -> Dict[str, np.ndarray]:
        decay = math.exp(-self.nu * self.eigenvalue * self.t)
        u, v, psi = decay * self._u0, decay * self._v0, decay * self.psi0
        pressure = -0.5 * (u**2 + v**2) - 0.5 * self.eigenvalue * psi**2
        pressure -= float(np.mean(pressure))
        return {"u": u, "v": v, "p": pressure}


class ReactionDiffusionSolver(PhysicsSolver):
    r"""Gray-Scott reaction-diffusion system on a periodic domain.

        U_t = D_u ΔU - U V^2 + F(1-U)
        V_t = D_v ΔV + U V^2 - (F+k)V.

    Space uses the periodic second-order five-point Laplacian. Time uses
    explicit Euler with a state-dependent positivity bound. Accepted updates
    should therefore remain nonnegative without clipping physical undershoots.
    """

    name = "reaction_diffusion"
    default_domain_lengths = (1.0, 1.0)

    def __init__(self, nx: int, ny: int, Lx: float, Ly: float, params: dict):
        self.nx, self.ny = _grid_size("nx", nx), _grid_size("ny", ny)
        self.Lx, self.Ly = _positive_finite("Lx", Lx), _positive_finite("Ly", Ly)
        self.hx, self.hy = self.Lx / self.nx, self.Ly / self.ny
        if not isinstance(params, dict):
            raise ValueError("params must be a dictionary.")
        self.F = _positive_finite("F", params.get("F", 0.04))
        self.k = _positive_finite("k", params.get("k", 0.06))
        self.Du = _positive_finite("Du", params.get("Du", 0.16))
        self.Dv = _positive_finite("Dv", params.get("Dv", 0.08))

        x, y = np.arange(self.nx) * self.hx, np.arange(self.ny) * self.hy
        self.X, self.Y = np.meshgrid(x, y)
        self.U = np.ones((self.ny, self.nx), dtype=float)
        self.V = np.zeros((self.ny, self.nx), dtype=float)
        cx, cy = self.Lx / 2.0, self.Ly / 2.0
        radius = 0.08 * min(self.Lx, self.Ly)
        self.V[(self.X - cx)**2 + (self.Y - cy)**2 < radius**2] = 0.25

        self.t = 0.0
        self._mass0 = self._total_mass()
        self._fed_mass = 0.0
        self._mass_scale = max(abs(self._mass0), 1.0e-30)
        self._positivity_correction = 0.0
        self._last_pde_residual_u = np.zeros_like(self.U)
        self._last_pde_residual_v = np.zeros_like(self.V)
        self._peak_concentration = float(max(np.max(self.U), np.max(self.V)))

    def _reaction(self, U: np.ndarray,
                  V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        uv2 = U * V * V
        return (-uv2 + self.F * (1.0 - U),
                uv2 - (self.F + self.k) * V)

    def _total_mass(self) -> float:
        return float((self.U.sum() + self.V.sum()) * self.hx * self.hy)

    def cfl_time_step(self) -> Optional[float]:
        """Sufficient explicit-Euler positivity bound including reaction loss."""
        if (not np.all(np.isfinite(self.U)) or not np.all(np.isfinite(self.V))
                or np.any(self.U < 0.0) or np.any(self.V < 0.0)):
            return 0.0
        inv_h2 = 1.0 / self.hx**2 + 1.0 / self.hy**2
        loss_u = 2.0 * self.Du * inv_h2 + self.F + self.V**2
        loss_v = (2.0 * self.Dv * inv_h2
                  + np.maximum(self.F + self.k - self.U * self.V, 0.0))
        rate = max(float(np.max(loss_u)), float(np.max(loss_v)))
        if not math.isfinite(rate) or rate <= 0.0:
            return 0.0
        return CFL_NUMBER_LIMIT / rate

    def step(self, dt: float) -> None:
        dt = _positive_finite("dt", dt)
        limit = self.cfl_time_step()
        if dt > limit * (1.0 + 1.0e-12):
            raise ValueError(f"dt={dt:.6g} exceeds positivity bound {limit:.6g}.")

        U_old, V_old = self.U.copy(), self.V.copy()
        lap_u = _laplacian(U_old, self.hx, self.hy)
        lap_v = _laplacian(V_old, self.hx, self.hy)
        Ru, Rv = self._reaction(U_old, V_old)
        rhs_u, rhs_v = self.Du * lap_u + Ru, self.Dv * lap_v + Rv
        U_new, V_new = U_old + dt * rhs_u, V_old + dt * rhs_v

        scale = max(1.0, float(np.max(np.abs(U_new))),
                    float(np.max(np.abs(V_new))))
        roundoff_tol = 64.0 * np.finfo(float).eps * scale
        if float(np.min(U_new)) < -roundoff_tol or float(np.min(V_new)) < -roundoff_tol:
            raise FloatingPointError("Positivity bound violated; no physical clipping is allowed.")

        correction = (-float(np.minimum(U_new, 0.0).sum())
                      - float(np.minimum(V_new, 0.0).sum())) * self.hx * self.hy
        self._positivity_correction += correction
        self.U, self.V = np.maximum(U_new, 0.0), np.maximum(V_new, 0.0)

        exchange_rate = self.F * (1.0 - U_old) - (self.F + self.k) * V_old
        self._fed_mass += dt * float(exchange_rate.sum()) * self.hx * self.hy
        self._last_pde_residual_u = (self.U - U_old) / dt - rhs_u
        self._last_pde_residual_v = (self.V - V_old) / dt - rhs_v
        self.t += dt
        self._peak_concentration = float(max(np.max(self.U), np.max(self.V)))
        if not math.isfinite(self._peak_concentration):
            self._peak_concentration = math.inf

    def get_state(self) -> SimulationState:
        fields = {"U": self.U.copy(), "V": self.V.copy()}
        finite = all(np.all(np.isfinite(a)) for a in fields.values())
        nonnegative = all(float(np.min(a)) >= 0.0 for a in fields.values())
        self._peak_concentration = (float(max(np.max(self.U), np.max(self.V)))
                                    if finite else math.inf)
        stable = (math.isfinite(self.t) and self.t >= 0.0 and finite and nonnegative
                  and math.isfinite(self._peak_concentration)
                  and self._peak_concentration < BLOWUP_VELOCITY_LIMIT)
        return SimulationState(self.t, fields, self._peak_concentration, stable)

    def get_symbolic_laws(self) -> dict:
        x, y, t = sp.symbols("x y t", real=True)
        U_f, V_f = sp.Function("U")(x, y, t), sp.Function("V")(x, y, t)
        Du_s, Dv_s, F_s, k_s = sp.symbols("D_u D_v F k", positive=True)
        lap_u = sp.Derivative(U_f, x, 2) + sp.Derivative(U_f, y, 2)
        lap_v = sp.Derivative(V_f, x, 2) + sp.Derivative(V_f, y, 2)
        exchange = F_s * (1 - U_f) - (F_s + k_s) * V_f
        mass_expr = (
            sp.Derivative(sp.Integral(U_f + V_f, (x, 0, self.Lx),
                                      (y, 0, self.Ly)), t)
            - sp.Integral(exchange, (x, 0, self.Lx), (y, 0, self.Ly)))
        pde_u = (sp.Derivative(U_f, t) - Du_s * lap_u
                 + U_f * V_f**2 - F_s * (1 - U_f))
        pde_v = (sp.Derivative(V_f, t) - Dv_s * lap_v
                 - U_f * V_f**2 + (F_s + k_s) * V_f)

        def mass_evaluator(state: SimulationState) -> np.ndarray:
            mass = float((state.fields["U"].sum() + state.fields["V"].sum())
                         * self.hx * self.hy)
            residual = mass - self._mass0 - self._fed_mass - self._positivity_correction
            return np.full_like(state.fields["U"], residual / self._mass_scale)

        def pde_evaluator(state: SimulationState) -> np.ndarray:
            return np.concatenate([
                self._last_pde_residual_u.ravel(),
                self._last_pde_residual_v.ravel(),
            ])

        return {
            "integrated_gray_scott_balance": {
                "expression": mass_expr, "symbols": (U_f, V_f, Du_s, Dv_s, F_s, k_s),
                "evaluator": mass_evaluator,
            },
            "gray_scott_discrete_pde_step": {
                "expression": (pde_u, pde_v),
                "symbols": (U_f, V_f, Du_s, Dv_s, F_s, k_s),
                "evaluator": pde_evaluator,
            },
        }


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
                    inf_norm = _INVALID_RESIDUAL
                    error_message = "residual evaluator returned an empty array"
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
