import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memorie.scattering import schwarzschild_scattering


def calculate():
    v = np.linspace(-1024.0, 1024.0, 16385)
    incoming = (1 + np.tanh(v / 3)) / 2
    u, modes = schwarzschild_scattering(v, {(2, 0): incoming}, mass=1.0)
    outgoing = modes[2, 0]
    return v, incoming, u, outgoing, np.gradient(outgoing, u, edge_order=2)


def plot(v, incoming, u, outgoing, news):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.0), constrained_layout=True)
    for ax, time, values, limits, xlabel, ylabel, line in zip(
        axes,
        (v, u, u),
        (incoming, news, outgoing),
        ((-20, 20), (-60, 60), (-100, 200)),
        (r"$v/M$", r"$u/M$", r"$u/M$"),
        (r"$[H^-_{2,0}(v)-H^-_{2,0}(-\infty)]/\Delta H_{2,0}$",
         r"$M\dot H^+_{2,0}(u)/\Delta H_{2,0}$",
         r"$[H^+_{2,0}(u)-H^+_{2,0}(-\infty)]/\Delta H_{2,0}$"),
        (1, 0, -1),
        strict=True,
    ):
        visible = (time >= limits[0]) & (time <= limits[1])
        ax.plot(time[visible], values[visible], color="black", linewidth=1.5)
        ax.axhline(line, color="0.45", linewidth=0.9, linestyle="--",
                   label="antipodal limit" if line == -1 else None)
        ax.set(xlim=limits, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.22, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[2].legend(loc="lower right", frameon=False)
    output = ROOT / "examples" / "output" / "schwarzschild_scattering_l2m0.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--plot-from-cache", type=Path)
    cache.add_argument("--save-plot-data", type=Path)
    args = parser.parse_args()
    fields = ("v", "incoming", "u", "outgoing", "news")
    if args.plot_from_cache is not None:
        with np.load(args.plot_from_cache, allow_pickle=False) as data:
            plot(*(data[key] for key in fields))
        return
    if args.save_plot_data is not None and args.save_plot_data.exists():
        parser.error("plot data file already exists")
    values = calculate()
    if args.save_plot_data is not None:
        with args.save_plot_data.open("xb") as stream:
            np.savez_compressed(stream, **dict(zip(fields, values, strict=True)))
    plot(*values)


if __name__ == "__main__":
    main()
