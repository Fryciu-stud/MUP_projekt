from collections.abc import Callable
import numpy as np
from PyMPDATA import Options, ScalarField, Solver, Stepper, VectorField
from PyMPDATA.boundary_conditions import Periodic

U = 1.0
SIGMA0 = 0.04
X0, Y0 = 0.25, 0.5
T_END = 0.1
COURANT_MAX = 0.4
DIFFUSION_MAX = 0.1
IMAGES = 5
REL_ERROR_FLOOR = 0.01


def mu_from_re(re: float) -> float:
    return U * SIGMA0 / re


def centres(n: int) -> np.ndarray:
    return (np.arange(n) + 0.5) / n


def gauss_1d(x: np.ndarray, centre: float, var: float) -> np.ndarray:
    shifts = np.arange(-IMAGES, IMAGES + 1)
    r = x[:, None] - centre - shifts[None, :]
    return np.exp(-(r**2) / (2 * var)).sum(axis=1) / np.sqrt(2 * np.pi * var)


def analytic(n: int, mu: float, t: float, u: float = U) -> np.ndarray:
    var = SIGMA0**2 + 2 * mu * t
    x = centres(n)
    return np.outer(gauss_1d(x, X0 + u * t, var), gauss_1d(x, Y0, var))


def analytic_continuous(
    n: int, mu: float, t: float, u: float = U, ns: int = 64
) -> np.ndarray:
    if t <= 0:
        return np.zeros((n, n))

    x = centres(n)
    s = np.linspace(0.0, t, ns)

    weights = np.full(ns, 2.0)
    weights[0] = weights[-1] = 1.0
    weights *= (s[1] - s[0]) / 2.0

    out = np.zeros((n, n))
    for si, wi in zip(s, weights):
        var = SIGMA0**2 + 2 * mu * si
        out += wi * np.outer(gauss_1d(x, X0 + u * si, var), gauss_1d(x, Y0, var))
    return out


def min_steps(n: int, mu: float, t_end: float = T_END, u: float = U) -> int:
    dx = 1.0 / n
    dt_max = min(COURANT_MAX * dx / u, DIFFUSION_MAX * dx**2 / mu)
    return int(np.ceil(t_end / dt_max))


def make_options(nonoscillatory: bool) -> Options:
    return Options(
        n_iters=2,
        non_zero_mu_coeff=True,
        nonoscillatory=nonoscillatory,
        infinite_gauge=nonoscillatory,
    )


def _cfl_numbers(
    n: int, mu: float, nt: int, t_end: float, u: float
) -> tuple[float, float]:
    dx = 1.0 / n
    dt = t_end / nt
    courant = u * dt / dx
    diffusion = mu * dt / dx**2
    assert courant <= 1.0 and diffusion <= 0.25
    return courant, diffusion


def _build_solver(
    n: int,
    courant: float,
    initial_field: np.ndarray,
    nonoscillatory: bool,
) -> Solver:
    options = make_options(nonoscillatory)
    bc = [Periodic(), Periodic()]
    advector = VectorField(
        (np.full((n + 1, n), courant), np.zeros((n, n + 1))),
        halo=options.n_halo,
        boundary_conditions=bc,
    )
    advectee = ScalarField(initial_field, halo=options.n_halo, boundary_conditions=bc)
    return Solver(Stepper(options=options, grid=(n, n)), advectee, advector)


def _run_steps_with_progress(
    nt: int,
    step_fn: Callable[[int], None],
    progress_label: str | None = None,
    grid_size: int | None = None,
    grid_sep: str = "×",
) -> None:
    if progress_label:
        grid_info = f", siatka {grid_size}{grid_sep}{grid_size}" if grid_size else ""
        print(f"  {progress_label}: start ({nt:,} kroków{grid_info})", flush=True)

    report_every = max(1, nt // 20)
    completed = 0
    while completed < nt:
        chunk = min(report_every, nt - completed)
        step_fn(chunk)
        completed += chunk
        if progress_label:
            percent = int(100 * completed / nt)
            print(f"\r  {progress_label}: {percent:3d}%", end="", flush=True)

    if progress_label:
        print(" — zakończono", flush=True)


def _gaussian_source(n: int) -> np.ndarray:
    dx = 1.0 / n
    x = centres(n)
    gx, gy = np.meshgrid(x, x, indexing="ij")
    source = np.exp(-((gx - X0) ** 2 + (gy - Y0) ** 2) / (2 * SIGMA0**2))
    return source / (source.sum() * dx**2)


def simulate(
    n: int,
    mu: float,
    nt: int,
    nonoscillatory: bool = True,
    t_end: float = T_END,
    u: float = U,
    progress_label: str | None = None,
) -> np.ndarray:
    courant, diffusion = _cfl_numbers(n, mu, nt, t_end, u)
    solver = _build_solver(
        n=n,
        courant=courant,
        initial_field=analytic(n, mu, 0.0, u=u),
        nonoscillatory=nonoscillatory,
    )

    def advance_chunk(chunk: int) -> None:
        solver.advance(chunk, mu_coeff=(diffusion, diffusion))

    _run_steps_with_progress(nt, advance_chunk, progress_label=progress_label, grid_size=n)
    return solver.advectee.get().copy()


def mass(c: np.ndarray) -> float:
    return float(c.sum() / c.shape[0] / c.shape[1])


def relative_l2(c: np.ndarray, reference: np.ndarray) -> float:
    return float(np.sqrt(np.sum((c - reference) ** 2) / np.sum(reference**2)))


def pointwise_relative_error(
    c: np.ndarray, reference: np.ndarray, floor: float = REL_ERROR_FLOOR
) -> np.ndarray:
    thresh = floor * reference.max()
    safe = np.where(reference > thresh, reference, np.nan)
    return np.abs(c - reference) / safe


def simulate_smoke(
    n: int,
    mu: float,
    nt: int,
    mode: str = "dump",
    u: float = U,
    t_end: float = T_END,
    progress_label: str | None = None,
) -> np.ndarray:
    if mode not in ("dump", "continuous"):
        raise ValueError("mode must be 'dump' or 'continuous'")

    courant, diffusion = _cfl_numbers(n, mu, nt, t_end, u)
    dt = t_end / nt
    source = _gaussian_source(n)
    initial = source.copy() if mode == "dump" else np.zeros((n, n))
    solver = _build_solver(
        n=n,
        courant=courant,
        initial_field=initial,
        nonoscillatory=True,
    )

    def advance_step(chunk: int) -> None:
        for _ in range(chunk):
            solver.advance(1, mu_coeff=(diffusion, diffusion))
            if mode == "continuous":
                solver.advectee.get()[:] += dt * source

    _run_steps_with_progress(
        nt,
        advance_step,
        progress_label=progress_label,
        grid_size=n,
        grid_sep="x",
    )
    return solver.advectee.get().copy()