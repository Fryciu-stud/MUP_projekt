import numpy as np

from . import model

RE_VALUES = (0.1, 1, 10, 100, 1000)
N_MAPS = 256
RE_CONVERGENCE = 10
N_SPATIAL = (32, 64, 128, 256)
NT_SPATIAL = 1000
N_TEMPORAL = 96
NT_TEMPORAL = (40, 80, 160, 320, 640)
NT_REFERENCE = 2560
VARIANTS = {"fct": True, "basic": False}


def reynolds_study(n=N_MAPS, re_values=RE_VALUES):
    rows = []
    for re in re_values:
        mu = model.mu_from_re(re)
        nt = model.min_steps(n, mu)
        c = model.simulate(n, mu, nt, nonoscillatory=True, progress_label=f"Re={re:g}")
        ref = model.analytic(n, mu, model.T_END)
        rel = model.pointwise_relative_error(c, ref)
        rows.append(
            dict(
                re=re,
                mu=mu,
                nt=nt,
                error=float(model.relative_l2(c, ref)),
                max_abs_error=float(np.abs(c - ref).max() / ref.max()),
                max_rel_error=float(np.nanmax(rel)),
                mean_rel_error=float(np.nanmean(rel)),
                mass_drift=float(abs(model.mass(c) - 1.0)),
                min_ratio=float(c.min() / c.max()),
                peak_ratio=float(c.max() / ref.max()),
                spread=float(np.sqrt(model.SIGMA0**2 + 2 * mu * model.T_END) / model.SIGMA0),
                field=c,
                reference=ref,
            )
        )
    return rows


def local_orders(steps, errors):
    steps = np.asarray(steps, dtype=float)
    errors = np.asarray(errors, dtype=float)
    return np.log(errors[:-1] / errors[1:]) / np.log(steps[:-1] / steps[1:])


def spatial_convergence(re=RE_CONVERGENCE, grids=N_SPATIAL, nt=NT_SPATIAL):
    mu = model.mu_from_re(re)
    out = {}
    for name, flag in VARIANTS.items():
        errors, mins, drifts = [], [], []
        for n in grids:
            c = model.simulate(n, mu, nt, nonoscillatory=flag, progress_label=f"zbieżność przestrzenna / {name} / N={n}")
            errors.append(model.relative_l2(c, model.analytic(n, mu, model.T_END)))
            mins.append(c.min() / c.max())
            drifts.append(abs(model.mass(c) - 1.0))
        out[name] = dict(
            h=[1.0 / n for n in grids],
            error=errors,
            min_ratio=mins,
            mass_drift=drifts,
            orders=local_orders([1.0 / n for n in grids], errors),
        )
    return out


def temporal_convergence(re=RE_CONVERGENCE, n=N_TEMPORAL, nts=NT_TEMPORAL, nt_ref=NT_REFERENCE):
    mu = model.mu_from_re(re)
    out = {}
    for name, flag in VARIANTS.items():
        ref = model.simulate(n, mu, nt_ref, nonoscillatory=flag, progress_label=f"referencja czasowa / {name}")
        errors = []
        for nt in nts:
            c = model.simulate(n, mu, nt, nonoscillatory=flag, progress_label=f"zbieżność czasowa / {name} / Nt={nt}")
            errors.append(model.relative_l2(c, ref))
        dts = [model.T_END / nt for nt in nts]
        out[name] = dict(dt=dts, error=errors, orders=local_orders(dts, errors))
    return out


def velocity_study(n=128, re=1.0, velocities=(0.5, 1.0, 2.0)):
    rows = []
    for u in velocities:
        mu = u * model.SIGMA0 / re
        nt = model.min_steps(n, mu, u=u)
        field = model.simulate(n, mu, nt, u=u, progress_label=f"Re=1 / U={u:g}")
        rows.append(dict(u=u, mu=mu, nt=nt, field=field))
    return rows


def smoke_study(n=128, re=1.0, u_values=(0.5, 1.0, 2.0)):
    """Smuga ciągła dla kilku prędkości — porównanie z analityką."""
    rows = []
    for u in u_values:
        mu = u * model.SIGMA0 / re
        nt = model.min_steps(n, mu, u=u)
        field = model.simulate_smoke(
            n, mu, nt, mode="continuous", u=u,
            progress_label=f"smuga ciągła / U={u:g}",
        )
        ref = model.analytic_continuous(n, mu, model.T_END, u=u)
        rel = model.pointwise_relative_error(field, ref)
        rows.append(
            dict(
                u=u,
                mu=mu,
                n=n,
                nt=nt,
                field=field,
                reference=ref,
                error=float(model.relative_l2(field, ref)),
                max_rel_error=float(np.nanmax(rel)),
                mean_rel_error=float(np.nanmean(rel)),
            )
        )
    return rows