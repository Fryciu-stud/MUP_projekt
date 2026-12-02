import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import model

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.titlesize": 7,
        "axes.labelsize": 7,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "axes.linewidth": 0.5,
    }
)

STRIDE = 2
REL_LEVELS = np.linspace(0.0, 0.20, 11)


def _bottom_error_panel(bottom, x, field, reference):
    err_rel = model.pointwise_relative_error(field, reference)
    cf = bottom.contourf(
        x, x, err_rel[::STRIDE, ::STRIDE].T,
        levels=REL_LEVELS, cmap="Reds", extend="max",
    )
    return cf, err_rel


def reynolds_figure(rows, path):
    fig, axes = plt.subplots(2, len(rows), figsize=(7.2, 3.35), sharex=True, sharey=True)
    n = rows[0]["field"].shape[0]
    x = model.centres(n)[::STRIDE]
    levels_c = np.linspace(0, 1, 11)
    for k, row in enumerate(rows):
        ref = row["reference"]
        peak = ref.max()
        c = row["field"]
        top, bottom = axes[0, k], axes[1, k]
        cf = top.contourf(
            x, x, (c / peak)[::STRIDE, ::STRIDE].T,
            levels=levels_c, cmap="viridis", extend="both",
        )
        top.contour(
            x, x, (ref / peak)[::STRIDE, ::STRIDE].T,
            levels=[0.1, 0.5, 0.9], colors="white",
            linewidths=0.5, linestyles="--",
        )
        top.set_title(f"Re = {row['re']:g}")
        ef, _ = _bottom_error_panel(bottom, x, c, ref)
        bottom.text(
            0.5, -0.42,
            rf"$\max\,|c-c_{{an}}|/c_{{an}}$ = {row['max_rel_error']:.2%}",
            transform=bottom.transAxes,
            ha="center", va="top", fontsize=6,
        )
        for ax in (top, bottom):
            ax.set_aspect("equal")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 0.5, 1])
    for ax in axes[1]:
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    fig.subplots_adjust(left=0.05, right=0.9, top=0.93, bottom=0.2, wspace=0.12, hspace=0.12)
    cax1 = fig.add_axes([0.915, 0.58, 0.012, 0.35])
    cax2 = fig.add_axes([0.915, 0.2, 0.012, 0.35])
    fig.colorbar(cf, cax=cax1, ticks=[0, 0.5, 1]).set_label(r"$c/c^{an}_{max}$")
    fig.colorbar(ef, cax=cax2, ticks=[0, 0.05, 0.1, 0.15, 0.2]).set_label(
        r"$|c-c_{an}|/c_{an}$"
    )
    fig.savefig(path)
    plt.close(fig)


def convergence_figure(space, time, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.35))
    styles = {"fct": ("o-", "MPDATA + FCT"), "basic": ("s-", "MPDATA (bez FCT)")}
    for name, (fmt, label) in styles.items():
        left.loglog(space[name]["h"], space[name]["error"], fmt, ms=3, lw=0.8, label=label)
        right.loglog(time[name]["dt"], time[name]["error"], fmt, ms=3, lw=0.8, label=label)
    for ax, data, order, label in (
        (left, space["basic"], 2, r"$\propto\Delta x^{2}$"),
        (right, time["basic"], 1, r"$\propto\Delta t$"),
    ):
        key = "h" if order == 2 else "dt"
        step = np.array(data[key])
        anchor = data["error"][int(np.argmin(step))]
        ref = anchor * (step / step.min()) ** order
        ax.loglog(step, ref * 0.5, "k--", lw=0.6, label=label)
        ax.grid(True, which="both", lw=0.3, alpha=0.5)
        ax.legend(frameon=False)
    left.set_xlabel(r"$\Delta x$")
    left.set_ylabel(r"$\|c-c_{an}\|/\|c_{an}\|$")
    left.set_title(r"zbieżność przestrzenna (Re = 10, $\Delta t$ = const)")
    right.set_xlabel(r"$\Delta t$")
    right.set_ylabel(r"$\|c-c_{ref}\|/\|c_{ref}\|$")
    right.set_title(r"zbieżność czasowa (Re = 10, $\Delta x$ = const)")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.2, wspace=0.28)
    fig.savefig(path)
    plt.close(fig)


def smoke_figure(rows, path):
    fig, axes = plt.subplots(2, len(rows), figsize=(7.2, 3.35), sharex=True, sharey=True)
    n = rows[0]["field"].shape[0]
    x = model.centres(n)[::STRIDE]
    levels_c = np.linspace(0, 1, 11)
    for k, row in enumerate(rows):
        ref = row["reference"]
        peak = ref.max()
        c = row["field"]
        top, bottom = axes[0, k], axes[1, k]
        cf = top.contourf(
            x, x, (c / peak)[::STRIDE, ::STRIDE].T,
            levels=levels_c, cmap="viridis", extend="both",
        )
        top.contour(
            x, x, (ref / peak)[::STRIDE, ::STRIDE].T,
            levels=[0.1, 0.5, 0.9], colors="white",
            linewidths=0.5, linestyles="--",
        )
        top.set_title(rf"smuga ciągła, $U={row['u']:g}$")
        ef, _ = _bottom_error_panel(bottom, x, c, ref)
        bottom.text(
            0.5, -0.42,
            rf"$\max\,|c-c_{{an}}|/c_{{an}}$ = {row['max_rel_error']:.2%}",
            transform=bottom.transAxes,
            ha="center", va="top", fontsize=6,
        )
        for ax in (top, bottom):
            ax.set_aspect("equal")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 0.5, 1])
    for ax in axes[1]:
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    fig.subplots_adjust(left=0.05, right=0.9, top=0.93, bottom=0.2, wspace=0.12, hspace=0.12)
    cax1 = fig.add_axes([0.915, 0.58, 0.012, 0.35])
    cax2 = fig.add_axes([0.915, 0.2, 0.012, 0.35])
    fig.colorbar(cf, cax=cax1, ticks=[0, 0.5, 1]).set_label(r"$c/c^{an}_{max}$")
    fig.colorbar(ef, cax=cax2, ticks=[0, 0.05, 0.1, 0.15, 0.2]).set_label(
        r"$|c-c_{an}|/c_{an}$"
    )
    fig.savefig(path)
    plt.close(fig)