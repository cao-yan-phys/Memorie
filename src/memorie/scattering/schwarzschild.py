from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from operator import index

import numpy as np
from scipy.fft import fft, fftfreq, ifft, irfft, next_fast_len, rfft
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from ..core import ModeDict, parity_sign, validate_time_grid


def _rw_reflection(l: int, w: np.ndarray) -> np.ndarray:
    angular = l * (l + 1)
    z = max(32.0, angular / 2)
    r_end = z / w
    s_start = -24.0
    s_end = np.log(r_end / 2 - 1)
    width = s_end - s_start
    x_start = 2 * (1 + np.exp(s_start) + s_start)
    ingoing = np.exp(-1j * w * x_start)

    def rhs(fraction, state):
        y = np.exp(s_start + fraction * width)
        r = 2 * (1 + y)
        scale = r * width
        potential = (y / (1 + y)) * (angular / r**2 - 6 / r**3)
        field, dx_field = state.reshape(2, -1)
        return np.concatenate((scale * dx_field, scale * (potential - w**2) * field))

    sol = solve_ivp(
        rhs, (0.0, 1.0), np.concatenate((ingoing, -1j * w * ingoing)),
        method="DOP853", rtol=2e-8, atol=2e-10, t_eval=[1.0],
    )
    if not sol.success:
        raise RuntimeError("Regge-Wheeler integration failed")
    field, dx_field = sol.y[:, 0].reshape(2, -1)
    derivative = dx_field / w
    prev, term = 0j, 1 + 0j
    series, dz_series = term, 0j
    for k in range(14):
        prev, term = term, (
            (k * (k + 1) - angular) * term / z - 2 * w * (k * k - 4) * prev / z**2
        ) / (2j * (k + 1))
        series += term
        dz_series -= (k + 1) * term / z
    phase = np.exp(1j * w * (r_end + 2 * s_end))
    outgoing = phase * series
    dz_outgoing = phase * (1j * series + (1 - 2 / r_end) * dz_series)
    return (outgoing.conj() * derivative - dz_outgoing.conj() * field) / (
        dz_outgoing * field - outgoing * derivative
    )


@lru_cache(maxsize=16)
def _radial_table(l: int) -> CubicSpline:
    top = (l + 0.5) / np.sqrt(27.0) + 0.8
    w = np.r_[0.0, np.geomspace(1e-5, 0.06, 38, endpoint=False),
              np.linspace(0.06, top, 1 + int(np.ceil((top - 0.06) / 0.012)))]
    reflection = np.r_[parity_sign(l + 1), _rw_reflection(l, w[1:])]
    return CubicSpline(w, reflection, extrapolate=False)


def _strain_filters(l: int, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    table = _radial_table(l)
    aw = np.abs(w)
    top = table.x[-1]
    raw = table(np.minimum(aw, top))
    taper = np.clip((top - aw) / 0.15, 0.0, 1.0)
    raw *= taper**2 * (3 - 2 * taper) / np.maximum(1.0, np.abs(raw))
    k = (l - 1) * l * (l + 1) * (l + 2)
    even = raw * (k + 12j * aw) / (k - 12j * aw)
    return np.where(w < 0, even, even.conj()), -np.where(w < 0, raw, raw.conj())


def _propagate(increments, transfer, nfft, start):
    if np.any(increments.imag):
        reflected = ifft(fft(increments, n=nfft) * transfer)
    else:
        reflected = irfft(rfft(increments.real, n=nfft) * transfer[:nfft // 2 + 1], n=nfft)
    tail = reflected[-start:].sum()
    return np.r_[tail, tail + np.cumsum(reflected[:increments.size])]


def schwarzschild_scattering(
    v: np.ndarray,
    modes: Mapping[tuple[int, int], np.ndarray],
    *,
    mass: float = 1.0,
) -> tuple[np.ndarray, ModeDict]:
    u = validate_time_grid(v)
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("mass must be finite and positive")
    dt = (u[-1] - u[0]) / (u.size - 1)
    if not np.all(np.isfinite(u)) or not np.allclose(np.diff(u), dt, rtol=1e-7, atol=0.0):
        raise ValueError("v must be finite and uniformly sampled")

    changes = {}
    for mode, series in modes.items():
        try:
            l, m = map(index, mode)
        except (TypeError, ValueError) as exc:
            raise ValueError("expected integer (l, m) mode keys") from exc
        if l < 2 or abs(m) > l:
            raise ValueError(f"invalid radiative mode {(l, m)}")
        array = np.asarray(series, dtype=complex)
        if array.shape != u.shape or not np.all(np.isfinite(array)):
            raise ValueError(f"mode {(l, m)} must be finite and sampled on v")
        changes[l, m] = np.diff(array)
    nfft = next_fast_len(8 * (u.size - 1))
    w = 2 * np.pi * fftfreq(nfft, dt / mass)
    start = (nfft - (u.size - 1)) // 2
    output = {}
    for l in sorted({l for l, _ in changes}):
        even, odd = _strain_filters(l, w)
        if nfft % 2 == 0:
            even[nfft // 2] = even[nfft // 2].real
            odd[nfft // 2] = odd[nfft // 2].real
        for m in sorted({abs(m) for degree, m in changes if degree == l}):
            positive = changes.get((l, m), 0j)
            negative = parity_sign(m) * np.conj(changes.get((l, -m), 0j))
            polar = (positive + negative) / 2
            axial = (positive - negative) / 2
            e = _propagate(polar, even, nfft, start) if np.any(polar) else np.zeros(u.size)
            o = _propagate(axial, odd, nfft, start) if np.any(axial) else np.zeros(u.size)
            output[l, m] = e + o
            if m:
                output[l, -m] = parity_sign(m) * np.conj(e - o)
    return u.copy(), output
