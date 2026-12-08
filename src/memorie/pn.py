from __future__ import annotations

from math import pi, sqrt

import numpy as np

from .core import gamma_cm

Mode = tuple[int, int]


def symmetric_mass_ratio(q: float) -> float:

    q = float(q)
    return q / (1.0 + q) ** 2


def delta_mass_fraction(q: float) -> float:

    q = float(q)
    return (q - 1.0) / (q + 1.0)


def k20_lo(q: float) -> float:

    nu = symmetric_mass_ratio(q)
    return nu * 2.0 * sqrt(10.0 * pi / 3.0) / 7.0


def h20_lo(q: float, x: float) -> float:

    return k20_lo(q) * float(x)


def k40_lo(q: float) -> float:

    nu = symmetric_mass_ratio(q)
    return nu * sqrt(pi / 10.0) / 63.0


def h40_lo(q: float, x: float) -> float:

    return k40_lo(q) * float(x)


def infer_x_eff_from_dh20(dh20_dt: complex, q: float) -> float:

    nu = symmetric_mass_ratio(q)
    slope = float(np.real(dh20_dt))
    if slope <= 0.0:
        raise ValueError(f"expected positive Re(dot h20), got {slope}")
    return (slope / ((64.0 / 5.0) * nu * k20_lo(q))) ** 0.2


def h30_spin_lo(q: float, x: float) -> complex:

    nu = symmetric_mass_ratio(q)
    return 1j * (16.0 * pi / 25.0) * sqrt(30.0 / (7.0 * pi)) * nu**2 * float(x) ** 3.5


def phase_from_h22_lo(h22: complex) -> float:

    return float(-0.5 * np.angle(-complex(h22)))


def _with_negative_m(modes: dict[Mode, complex]) -> dict[Mode, complex]:
    out = dict(modes)
    for (ell, emm), value in list(out.items()):
        if emm > 0:
            out[(ell, -emm)] = (-1) ** ell * np.conjugate(value)
    return out


_CM_LO_DOUBLED_POWERS = {
    (2, 2): 7, (4, 2): 7, (6, 2): 7,
    (3, 1): 8, (3, 3): 8, (5, 1): 8, (5, 3): 8, (5, 5): 8, (7, 1): 8, (7, 3): 8,
}


def cm_strain_lo_modes(
    q: float,
    x: float | np.ndarray,
    phase: float | np.ndarray,
    available_modes: set[Mode] | None = None,
) -> dict[Mode, complex | np.ndarray]:

    nu = symmetric_mass_ratio(q)
    dm = delta_mass_fraction(q)
    x = np.asarray(x, dtype=float)
    phase = np.asarray(phase, dtype=float)
    amplitudes = _with_negative_m({
        (2, 0): k20_lo(q),
        (2, 1): -(8j / 3.0) * sqrt(pi / 5.0) * dm * nu,
        (2, 2): -8.0 * sqrt(pi / 5.0) * nu,
        (3, 1): -(2j / 3.0) * sqrt(pi / 70.0) * dm * nu,
        (3, 3): 6j * sqrt(3.0 * pi / 14.0) * dm * nu,
        (4, 0): k40_lo(q),
    })
    inputs = [
        (l, m, 2 if m == 0 else l + (l + m) % 2, amp)
        for (l, m), amp in amplitudes.items()
        if available_modes is None or (l, m) in available_modes
    ]
    return {
        (L, M): sum(
            1j * (m1 + m2) * gamma_cm(L, M, l1, m1, l2, m2) * a1 * np.conjugate(a2)
            for l1, m1, p1, a1 in inputs
            for l2, m2, p2, a2 in inputs
            if m1 - m2 == M and p1 + p2 + 3 == power and m1 + m2 != 0
        ) * x**(power / 2) * np.exp(-1j * M * phase)
        for (L, M), power in _CM_LO_DOUBLED_POWERS.items()
    }
