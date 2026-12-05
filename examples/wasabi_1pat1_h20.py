from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memorie import complete_nonprecessing_modes, compute_memory_modes, symmetric_mass_ratio


MODELS = ("1PAT1", "0PASchwarz")
COMPARISON = {10: "SEOBNRv5EHM", 10000: "BHPTNRSur1dq1e4"}
OUTPUT = Path(__file__).parent / "output"


def stem(q):
    return OUTPUT / f"wasabi_1pat1_h20_q{q}"


def time_field(model):
    return f"t_{model}_over_M"


def memory_field(model):
    return f"delta_R_h20_{model}_over_nu_M"


def model_curve(raw, x, nu, *, stride=1, lmax=5):
    t, omega, phi = (np.asarray(raw[key])[::stride] for key in ("t", "omega", "phi"))
    native_x = omega ** (2 / 3)
    if not np.allclose(native_x[[0, -1]], x[[0, -1]], rtol=1e-8, atol=0):
        raise ValueError("Orbital frequency endpoints do not match")
    native_x[[0, -1]] = x[[0, -1]]
    clock = CubicSpline(native_x, t, extrapolate=False)
    times, dt_dx = clock(x), clock(x, 1)
    if np.any(dt_dx <= 0):
        raise ValueError("Nonmonotonic inspiral time")
    phase = CubicSpline(native_x, phi)(x)
    strain, news = {}, {}
    for mode in raw["modes"]:
        l, m = mode["l"], mode["m"]
        if l > lmax:
            continue
        samples = (np.asarray(mode["re"]) + 1j * np.asarray(mode["im"]))[::stride]
        amp = CubicSpline(native_x, samples * np.exp(1j * m * phi))
        carrier = np.exp(-1j * m * phase)
        strain[l, m] = amp(x) * carrier
        news[l, m] = amp(x, 1) / dt_dx * carrier - 1j * m * x**1.5 * strain[l, m]
    result = compute_memory_modes(
        times, complete_nonprecessing_modes(strain), [(2, 0)],
        hdot=complete_nonprecessing_modes(news), include_cm=False,
    )[2, 0]
    return times, result["h_displacement"].real / nu, result["dh_displacement_dt"].real


def calculate(path, *, intervals=4096, stride=1, lmax=5):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    q = raw["q"]
    nu = symmetric_mass_ratio(q)
    bounds = (1 / 20, 1 / 7) if q == 10 else (
        raw["models"]["1PAT1"]["omega"][0] ** (2 / 3), 0.158
    )
    x = np.linspace(*bounds, intervals + 1)
    return x, {name: model_curve(raw["models"][name], x, nu, stride=stride, lmax=lmax)
               for name in MODELS}


def save(path, table):
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="\n") as stream:
        np.savetxt(stream, np.column_stack(list(table.values())), fmt="%.14g", delimiter=",",
                   header=",".join(table.keys()), comments="")


def plot(path, q, table):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    clock = table[time_field("1PAT1")]
    ax.plot(clock, table[memory_field("1PAT1")], color="black", lw=1.8, label="1PAT1")
    ax.plot(table[time_field("0PASchwarz")], table[memory_field("0PASchwarz")],
            color="tab:blue" if q == 10 else "tab:green", ls="--",
            lw=1.6 if q == 10 else 1.25, label="0PASchwarz")
    name = COMPARISON[q]
    ax.plot(table[time_field(name)], table[memory_field(name)],
            color="0.45" if q == 10 else "tab:blue", ls=":" if q == 10 else "--",
            lw=1.8, label=name)
    if q == 10000:
        name = "FastEMRIWaveforms"
        ax.plot(table[time_field(name)], table[memory_field(name)],
                color="#d9a400", ls=":", lw=2.0, label=name)
    pn = table[memory_field("effective_PN")]
    if np.any(np.isfinite(pn)):
        ax.plot(clock, pn, color="tab:red", ls="-.", lw=1.5, label="effective 3.5PN")
    ax.set_xlabel(r"$(t-t_0)/M$")
    ax.set_ylabel(r"$\Delta h^{\mathrm{D}}_{2,0}/(\nu M/R)$")
    ax.set_xlim(0, 1.02 * max(table[time_field(name)][-1] for name in (*MODELS, COMPARISON[q])))
    ax.set_title(rf"$q={q if q == 10 else '10^4'}$")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.22, linewidth=0.6)
    ax.set_axisbelow(True)
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((-2, 3))
    ax.yaxis.set_major_formatter(fmt)
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((-2, 3))
    ax.xaxis.set_major_formatter(fmt)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--q", type=int, choices=COMPARISON)
    parser.add_argument("--modes", type=Path)
    parser.add_argument("--reference-csv", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.q is None and any(value is not None for value in (args.modes, args.reference_csv, args.output)):
        parser.error("--q is required with an input or output override")
    for q in COMPARISON if args.q is None else (args.q,):
        ref = np.genfromtxt(args.reference_csv or stem(q).with_suffix(".csv"), names=True, delimiter=",")
        table = {key: ref[key] for key in ref.dtype.names}
        if args.modes is not None:
            x, curves = calculate(args.modes)
            pn = table[memory_field("effective_PN")]
            clock = table[time_field("1PAT1")]
            valid = np.isfinite(pn)
            for name, (t, h, rate) in curves.items():
                t_new, h_new = CubicSpline(x, np.column_stack((t, h)))(table["x"]).T
                if not np.allclose(t_new, table[time_field(name)], rtol=1e-7, atol=1e-7):
                    raise ValueError("Reference does not match the supplied WaSABI trajectory")
                if name == "1PAT1" and np.count_nonzero(valid) >= 4:
                    pn_rate = CubicSpline(clock[valid], pn[valid])(0, 1)
                    if not np.isclose(pn_rate * symmetric_mass_ratio(q), rate[0], rtol=1e-4, atol=0):
                        raise ValueError("PN reference does not match the initial 1PAT1 memory rate")
                table[time_field(name)], table[memory_field(name)] = t_new, h_new
        plot(args.output or stem(q), q, table)


if __name__ == "__main__":
    main()
