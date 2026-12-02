import json
import pathlib
import time

import numpy as np

from advdiff import analysis, model, plots

OUT = pathlib.Path("out")


def fitted_slope(step, error):
    return float(np.polyfit(np.log(step), np.log(error), 1)[0])


def check(rows, space, slopes):
    for row in rows:
        assert row["mass_drift"] < 1e-9, row["re"]
        assert row["min_ratio"] > -1e-12, row["re"]
        assert row["error"] < 0.1, row["re"]
        assert row["max_rel_error"] < 0.5, row["re"]

    assert rows[0]["error"] < rows[-1]["error"]
    assert 1.8 < slopes["space_fct"] < 3.0
    assert 1.8 < slopes["space_basic"] < 3.0
    assert 0.8 < slopes["time_fct"] < 1.5
    assert 0.8 < slopes["time_basic"] < 1.5

    assert all(value > -1e-12 for value in space["fct"]["min_ratio"])
    assert all(
        value < 1e-9
        for value in space["fct"]["mass_drift"] + space["basic"]["mass_drift"]
    )


def run_stage(label, function):

    start = time.perf_counter()
    print(f"\n=== {label} ===", flush=True)
    result = function()
    elapsed = time.perf_counter() - start
    print(f"=== {label}: zakończono w {elapsed:.1f} s ===", flush=True)
    return result


def main():

    total_start = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    print("Generowanie danych i wykresów. Nie zamykaj programu.", flush=True)
    rows = run_stage("Badanie liczby Reynoldsa", analysis.reynolds_study)
    space = run_stage("Zbieżność przestrzenna", analysis.spatial_convergence)
    temporal = run_stage("Zbieżność czasowa", analysis.temporal_convergence)
    smoke = run_stage("Smuga ciągła – porównanie prędkości", analysis.smoke_study)

    def make_plots():

        plots.reynolds_figure(rows, OUT / "fig_re.pdf")
        plots.convergence_figure(space, temporal, OUT / "fig_conv.pdf")
        plots.smoke_figure(smoke, OUT / "fig_smoke.pdf")

    run_stage("Zapisywanie wykresów", make_plots)

    slopes = {
        "space_fct": fitted_slope(space["fct"]["h"], space["fct"]["error"]),
        "space_basic": fitted_slope(space["basic"]["h"], space["basic"]["error"]),
        "time_fct": fitted_slope(temporal["fct"]["dt"], temporal["fct"]["error"]),
        "time_basic": fitted_slope(temporal["basic"]["dt"], temporal["basic"]["error"]),
    }
    summary = {
        "slopes": slopes,
        "reynolds": [
            {key: value for key, value in row.items() if key not in ("field", "reference")}
            for row in rows
        ],
        "space": {
            key: {
                metric: list(map(float, values[metric]))
                for metric in ("h", "error", "min_ratio", "mass_drift", "orders")
            }
            for key, values in space.items()
        },
        "time": {
            key: {
                metric: list(map(float, values[metric]))
                for metric in ("dt", "error", "orders")
            }
            for key, values in temporal.items()
        },
        "smoke": [
            {key: value for key, value in row.items() if key not in ("field", "reference")}
            for row in smoke
        ],
    }
    run_stage("Kontrola poprawności wyników", lambda: check(rows, space, slopes))
    print(f"\nGotowe. Pliki zapisano w: {OUT.resolve()}", flush=True)
    print(f"Łączny czas: {time.perf_counter() - total_start:.1f} s", flush=True)


if __name__ == "__main__":
    main()