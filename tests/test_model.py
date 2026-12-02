import numpy as np
import pytest

from advdiff import analysis, model

N = 64
RE = 10
MU = model.mu_from_re(RE)
T_SHORT = 0.03


def test_analytic_mass_is_unity():
    for re in (0.1, 10, 1000):
        field = model.analytic(N, model.mu_from_re(re), model.T_END)
        assert model.mass(field) == pytest.approx(1.0, abs=1e-12)


def test_analytic_matches_greens_function():
    mu, t = 1e-4, 0.05
    n = 256
    x = model.centres(n)
    shifted = t + model.SIGMA0**2 / (2 * mu)
    gx, gy = np.meshgrid(x, x, indexing="ij")
    green = np.exp(
        -((gx - model.X0 - model.U * t) ** 2 + (gy - model.Y0) ** 2) / (4 * mu * shifted)
    ) / (4 * np.pi * mu * shifted)
    np.testing.assert_allclose(model.analytic(n, mu, t), green, rtol=0, atol=1e-9 * green.max())


def test_analytic_centre_of_mass_moves_with_wind():
    n = 128
    t = 0.2
    field = model.analytic(n, MU, t)
    marginal = field.sum(axis=1)
    assert model.centres(n)[np.argmax(marginal)] == pytest.approx(model.X0 + model.U * t, abs=1 / n)


@pytest.mark.parametrize("nonoscillatory", [True, False])
def test_mass_is_conserved(nonoscillatory):
    nt = model.min_steps(N, MU, T_SHORT)
    c = model.simulate(N, MU, nt, nonoscillatory=nonoscillatory, t_end=T_SHORT)
    assert model.mass(c) == pytest.approx(1.0, abs=1e-12)


def test_fct_variant_is_positive():
    nt = model.min_steps(N, MU, T_SHORT)
    c = model.simulate(N, MU, nt, nonoscillatory=True, t_end=T_SHORT)
    assert c.min() >= -1e-14 * c.max()


@pytest.mark.parametrize("re", [0.1, 10, 1000])
def test_numerical_solution_close_to_analytic(re):
    mu = model.mu_from_re(re)
    nt = model.min_steps(N, mu, T_SHORT)
    c = model.simulate(N, mu, nt, t_end=T_SHORT)
    assert model.relative_l2(c, model.analytic(N, mu, T_SHORT)) < 0.1


def test_error_decreases_at_second_order():
    errors = []
    for n in (32, 64, 128):
        c = model.simulate(n, MU, 200, t_end=T_SHORT)
        errors.append(model.relative_l2(c, model.analytic(n, MU, T_SHORT)))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(orders > 1.5)


def test_error_decreases_at_first_order_in_time():
    n = 64
    reference = model.simulate(n, MU, 960, t_end=T_SHORT)
    errors = [
        model.relative_l2(model.simulate(n, MU, nt, t_end=T_SHORT), reference)
        for nt in (60, 120, 240)
    ]
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(orders > 0.7)


def test_unstable_time_step_is_rejected():
    with pytest.raises(AssertionError):
        model.simulate(N, MU, 2)


def test_min_steps_respects_limits():
    for re in (0.1, 1000):
        mu = model.mu_from_re(re)
        nt = model.min_steps(N, mu)
        dt = model.T_END / nt
        assert model.U * dt * N <= model.COURANT_MAX + 1e-12
        assert mu * dt * N**2 <= model.DIFFUSION_MAX + 1e-12



def test_reynolds_one_velocity_changes_mu_proportionally():
    rows = analysis.velocity_study(
        n=32, velocities=(0.5, 1.0, 2.0)
    )
    assert [r["mu"] for r in rows] == pytest.approx([0.02, 0.04, 0.08])


@pytest.mark.parametrize("mode,expected_mass", [("dump", 1.0), ("continuous", 0.03)])
def test_smoke_source_modes(mode, expected_mass):
    c = model.simulate_smoke(48, model.mu_from_re(1), 60, mode=mode, t_end=0.03)
    assert model.mass(c) == pytest.approx(expected_mass, rel=2e-2)
    assert c.min() >= -1e-12
