from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

MTSUN_SI = 4.925490947641266978197229498498379006e-6
DEFAULT_X_START = 0.015
DEFAULT_OMEGA_START = DEFAULT_X_START**1.5

from memorie import (
    cm_strain_lo_modes,
    complete_nonprecessing_modes,
    compute_memory_modes,
    cumulative_integral,
    delta_mass_fraction,
    differentiate_modes,
    h20_lo,
    h30_spin_lo,
    h40_lo,
    infer_x_eff_from_dh20,
    k20_lo,
    phase_from_h22_lo,
    symmetric_mass_ratio,
)


def _x_0pn_series(t: np.ndarray, x0: float, q: float) -> np.ndarray:

    nu = symmetric_mass_ratio(q)
    denominator = float(x0) ** -4 - (256.0 / 5.0) * nu * (t - t[0])
    if np.any(denominator <= 0.0):
        raise ValueError("0PN x evolution reached its formal coalescence before the plot end")
    return denominator ** -0.25


def _plot_indices(t: np.ndarray, duration: float | None) -> np.ndarray:
    if duration is None or duration <= 0.0:
        end = len(t)
    else:
        end = int(np.searchsorted(t, t[0] + duration, side="right"))
        end = max(2, min(end, len(t)))
    return np.arange(0, end, dtype=int)


def _cycle_max_envelope(
    t: np.ndarray,
    orbital_phase: np.ndarray,
    values: np.ndarray,
    emm: int,
) -> tuple[np.ndarray, np.ndarray]:

    t = np.asarray(t, dtype=float)
    phase = np.unwrap(np.asarray(orbital_phase, dtype=float))
    values = np.asarray(values, dtype=float)
    if not (len(t) == len(phase) == len(values)):
        raise ValueError("t, orbital_phase, and values must have equal lengths")
    if not len(t):
        return t, values

    phase_progress = phase - phase[0]
    if phase_progress[-1] < 0.0:
        phase_progress = -phase_progress
    phase_progress = np.maximum.accumulate(phase_progress)
    cycle = np.floor(abs(int(emm)) * phase_progress / (2.0 * np.pi)).astype(np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(cycle)) + 1]
    stops = np.r_[starts[1:], len(t)]

    envelope_t: list[float] = []
    envelope_y: list[float] = []
    complete_starts = starts[:-1] if len(starts) > 1 else starts
    complete_stops = stops[:-1] if len(stops) > 1 else stops
    for start, stop in zip(complete_starts, complete_stops, strict=True):
        segment = values[start:stop]
        finite = np.flatnonzero(np.isfinite(segment))
        if not len(finite):
            continue
        envelope_t.append(float(t[stop - 1]))
        envelope_y.append(float(segment[finite[np.argmax(segment[finite])]]))
    return np.asarray(envelope_t), np.asarray(envelope_y)


def _h31_0pn_from_h22(
    t: np.ndarray,
    h22: np.ndarray,
    q: float,
) -> tuple[np.ndarray, np.ndarray]:

    phase = -0.5 * np.unwrap(np.angle(-np.asarray(h22)))
    omega = np.gradient(phase, t, edge_order=2)
    x = np.maximum(omega, np.finfo(float).tiny) ** (2.0 / 3.0)
    nu = symmetric_mass_ratio(q)
    dm = delta_mass_fraction(q)
    h31 = (
        -(2j / (3.0 * np.sqrt(2.0)))
        * np.sqrt(np.pi / 35.0)
        * dm
        * nu
        * x**1.5
        * np.exp(-1j * phase)
    )
    return h31, np.gradient(h31, t, edge_order=2)


def _plot(data, png_path, duration: float | None = None) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams["axes.formatter.use_mathtext"] = True
    cm_targets = tuple(cm_strain_lo_modes(float(data["q"][0]), 1.0, 0.0))
    count = 3 + len(cm_targets)
    rows = (count + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(11, 2.5 * rows), sharex=True, constrained_layout=True)
    flat = axes.ravel()
    for ax in flat[count:]:
        ax.remove()
    time = data["time_M"]
    indices = _plot_indices(time, duration)
    cutoff = time[indices[-1]] if len(indices) < len(time) else None
    for ax, mode, label in zip(flat[:3], ("h20", "h30", "h40"), (
        r"Re $\Delta h^{\rm D}_{2,0}/(\nu M/R)$",
        r"Im $\Delta h^{\rm S}_{3,0}/(\nu M/R)$",
        r"Re $\Delta h^{\rm D}_{4,0}/(\nu M/R)$",
    ), strict=True):
        ax.plot(time[indices], data[f"{mode}_numeric"][indices], color="black", linewidth=1.4,
                label="SEOBNRv5EHM")
        ax.plot(time[indices], data[f"{mode}_0pn"][indices], color="red", linestyle="--",
                linewidth=1.3, label="effective 0PN")
        ax.set_ylabel(label)
    for ax, (l, m) in zip(flat[3:count], cm_targets, strict=True):
        for kind, color, style, width, label in (
            ("full", "black", "-", 1.4, "SEOBNRv5EHM + 0PN (3,1)"),
            ("truncated", "tab:blue", "-.", 1.3, "SEOBNRv5EHM (truncated) + 0PN (3,1)"),
            ("0pn", "red", "--", 1.3, "effective 0PN"),
        ):
            envelope_time = data[f"cm_{l}_{m}_{kind}_time_M"]
            end = None if cutoff is None else np.searchsorted(envelope_time, cutoff, side="left")
            ax.plot(envelope_time[:end], data[f"cm_{l}_{m}_{kind}_envelope"][:end],
                    color=color, linestyle=style, linewidth=width, label=label)
        ax.set_ylabel(rf"$|\Delta h^{{\rm CM}}_{{{l},{m}}}|_{{\rm envelope}}/(\nu M/R)$")
    for ax in flat[:count]:
        ax.grid(True, alpha=0.25)
    for ax in flat[count-2:count]:
        ax.tick_params(labelbottom=True)
        ax.set_xlabel(r"$(t-t_0)/M$")
    for index in (0, 3):
        flat[index].legend(loc="best", frameon=False)
    fig.savefig(png_path, dpi=180)
    plt.close(fig)


CM_TRUNCATED_INPUTS = {
    (2, -2), (2, -1), (2, 0), (2, 1), (2, 2),
    (3, -3), (3, -1), (3, 1), (3, 3), (4, 0),
}


def _generate_modes(q, omega_start, total_mass_solar, delta_t):
    try:
        from pyseobnr.generate_waveform import generate_modes_opt
    except ImportError as exc:
        raise SystemExit("This example requires pyseobnr.") from exc

    t, raw_modes = generate_modes_opt(
        q, 0.0, 0.0, omega_start, eccentricity=0.0, approximant="SEOBNRv5EHM",
        settings={"EccIC": 0, "M": total_mass_solar,
                  "dt": delta_t * total_mass_solar * MTSUN_SI, "lmax_nyquist": 1},
    )
    return t, {tuple(map(int, key.split(","))): value for key, value in raw_modes.items()}


def _compute_circular_memory(t, positive_modes, q, lmax):
    oscillatory_modes = complete_nonprecessing_modes(positive_modes)
    oscillatory_hdot = differentiate_modes(t, oscillatory_modes)
    h31_0pn, dh31_0pn_dt = _h31_0pn_from_h22(t, oscillatory_modes[(2, 2)], q)

    primary = compute_memory_modes(t, oscillatory_modes, ((2, 0), (3, 0), (4, 0)),
                                   lmax=lmax, hdot=oscillatory_hdot, include_cm=False)

    h20 = primary[(2, 0)]["h_displacement"]
    dh20_dt = primary[(2, 0)]["dh_displacement_dt"]
    x_eff = infer_x_eff_from_dh20(dh20_dt[0], q)
    h40 = primary[(4, 0)]["h_displacement"]
    dh40_dt = primary[(4, 0)]["dh_displacement_dt"]

    cm_targets = tuple(cm_strain_lo_modes(q, 1.0, 0.0))
    supplemented_modes = {
        **oscillatory_modes,
        (2, 0): h20 - h20[0] + h20_lo(q, x_eff),
        (3, 1): h31_0pn,
        (3, -1): -np.conjugate(h31_0pn),
        (4, 0): h40 - h40[0] + h40_lo(q, x_eff),
    }
    supplemented_hdot = {
        **oscillatory_hdot,
        (2, 0): dh20_dt,
        (3, 1): dh31_0pn_dt,
        (3, -1): -np.conjugate(dh31_0pn_dt),
        (4, 0): dh40_dt,
    }
    with_supplemented_modes = compute_memory_modes(
        t,
        supplemented_modes,
        cm_targets,
        lmax=lmax,
        hdot=supplemented_hdot,
    )

    truncated_modes = {
        mode: value for mode, value in supplemented_modes.items() if mode in CM_TRUNCATED_INPUTS
    }
    truncated_hdot = {
        mode: value for mode, value in supplemented_hdot.items() if mode in CM_TRUNCATED_INPUTS
    }
    with_truncated_modes = compute_memory_modes(
        t,
        truncated_modes,
        cm_targets,
        lmax=lmax,
        hdot=truncated_hdot,
    )

    return x_eff, oscillatory_modes[(2, 2)], primary, with_supplemented_modes, with_truncated_modes


def _compute_plot_data(t, positive_modes, q, omega_start, lmax):
    x_eff, h22, primary, with_supplemented_modes, with_truncated_modes = _compute_circular_memory(
        t, positive_modes, q, lmax,
    )
    x_0pn = _x_0pn_series(t, x_eff, q)
    phase_0pn = phase_from_h22_lo(h22[0]) + cumulative_integral(t, x_0pn**1.5)
    cm_0pn = cm_strain_lo_modes(q, x_0pn, phase_0pn)
    elapsed = t - t[0]
    nu = symmetric_mass_ratio(q)
    numeric_phase = -0.5 * np.unwrap(np.angle(h22))
    h20 = primary[(2, 0)]["h_displacement"]
    h30 = primary[(3, 0)]["h_spin"]
    h40 = primary[(4, 0)]["h_displacement"]
    h30_0pn = h30_spin_lo(q, 1.0) * x_0pn**3.5
    data = {
        "q": np.asarray([q]),
        "omega_start": np.asarray([omega_start]),
        "x_eff": np.asarray([x_eff]),
        "time_M": elapsed,
        "h20_numeric": np.real(h20 - h20[0]) / nu,
        "h20_0pn": k20_lo(q) * (x_0pn - x_0pn[0]) / nu,
        "h30_numeric": np.imag(h30 - h30[0]) / nu,
        "h30_0pn": np.imag(h30_0pn - h30_0pn[0]) / nu,
        "h40_numeric": np.real(h40 - h40[0]) / nu,
        "h40_0pn": h40_lo(q, 1.0) * (x_0pn - x_0pn[0]) / nu,
    }
    for (l, m), analytic in cm_0pn.items():
        for kind, strain, phase in (
            ("full", with_supplemented_modes[l, m]["h_cm"], numeric_phase),
            ("truncated", with_truncated_modes[l, m]["h_cm"], numeric_phase),
            ("0pn", analytic, phase_0pn),
        ):
            clock, envelope = _cycle_max_envelope(elapsed, phase, np.abs(strain - strain[0]) / nu, m)
            data[f"cm_{l}_{m}_{kind}_time_M"] = clock
            data[f"cm_{l}_{m}_{kind}_envelope"] = envelope
    return data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q", type=float, default=2.0)
    parser.add_argument("--omega-start", type=float, default=DEFAULT_OMEGA_START)
    parser.add_argument("--lmax", type=int, default=10)
    parser.add_argument("--delta-t", type=float, default=5.0)
    parser.add_argument("--total-mass-solar", type=float, default=50.0)
    parser.add_argument("--output-dir", default=str(ROOT / "examples" / "output"))
    parser.add_argument("--plot-duration", type=float, default=1_250_000.0)
    plot_mode = parser.add_mutually_exclusive_group()
    plot_mode.add_argument("--no-plot", action="store_true")
    plot_mode.add_argument("--plot-from-cache", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    stem = f"seobnrv5ehm_circular_memory_q{args.q:g}_omega{args.omega_start:g}"
    plot_data_path = output_dir / f"{stem}_plot_data.npz"
    png_path = output_dir / f"{stem}.png"
    if args.plot_from_cache:
        with np.load(plot_data_path, allow_pickle=False) as data:
            targets = cm_strain_lo_modes(args.q, 1.0, 0.0)
            if any(f"cm_{l}_{m}_{kind}_{field}" not in data for l, m in targets
                   for kind in ("full", "truncated", "0pn") for field in ("time_M", "envelope")):
                parser.error("The plot data must include all CM targets through relative 3PN.")
            _plot(data, png_path, duration=args.plot_duration)
        return 0

    t, positive_modes = _generate_modes(args.q, args.omega_start, args.total_mass_solar, args.delta_t)
    data = _compute_plot_data(t, positive_modes, args.q, args.omega_start, args.lmax)
    x_eff = data["x_eff"][0]
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(plot_data_path, **data)
    if not args.no_plot:
        _plot(data, png_path, duration=args.plot_duration)
    print(f"q = {args.q:g}, omega_start = {args.omega_start:g}, x_eff = {x_eff:.12e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
