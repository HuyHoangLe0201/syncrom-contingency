"""Inverter-based resource (GFL FRT and reactive-priority GFM) fault primitives."""
from __future__ import annotations

import numpy as np


def identify_frt(V_settled: np.ndarray, Iq_settled: np.ndarray, Vref0: float) -> tuple[float, float]:
    """Identify reactive-current FRT gain ``Kqv`` and deadband from settled fault points."""
    v = np.asarray(V_settled, float)
    iq = np.asarray(Iq_settled, float)
    kqv, c = np.polyfit(Vref0 - v, iq, 1)
    return float(kqv), float(max(-c / kqv, 0.0))


def _deadband(e: float | np.ndarray, db: float) -> float | np.ndarray:
    return np.sign(e) * np.maximum(np.abs(e) - db, 0.0)


def frt_forward(
    V: np.ndarray,
    t: np.ndarray,
    Kqv: float,
    deadband: float,
    Vref0: float,
    Trv: float = 0.02,
    Iqmax=None,
) -> np.ndarray:
    """Forward-simulate WECC generic GFL reactive-current FRT command/output from terminal voltage."""
    v = np.asarray(V, float)
    iq = np.empty(len(t), dtype=float)
    vf = float(v[0])
    for k in range(len(t)):
        cmd = Kqv * _deadband(Vref0 - vf, deadband)
        if Iqmax is not None:
            lim = Iqmax(vf) if callable(Iqmax) else Iqmax
            cmd = float(np.clip(cmd, -lim, lim))
        iq[k] = cmd
        if k < len(t) - 1:
            vf += (t[k + 1] - t[k]) * (v[k] - vf) / Trv
    return iq


def reconstruct_emf(vd: float | np.ndarray, vq: float | np.ndarray, Id: float | np.ndarray, Iq: float | np.ndarray, xf: float, ra: float = 0.0):
    """Reconstruct GFM internal voltage-source phasor behind ``ra + j * xf``."""
    return (vd + 1j * vq) + (ra + 1j * xf) * (Id + 1j * Iq)


def universal_fault_current(
    E: complex,
    V: complex,
    xf: float,
    Imax: float,
    Vref: float = 1.0,
    reactive_priority: bool = True,
) -> complex:
    """Positive-sequence GFM fault current with reactive-priority circular limiting."""
    del Vref
    i_vs = (E - V) / (1j * xf)
    mag = float(np.abs(i_vs))
    if mag <= Imax:
        return i_vs
    if not reactive_priority:
        return complex(Imax * i_vs / mag)
    u = V / np.abs(V) if np.abs(V) > 1e-9 else 1.0 + 0j
    p = i_vs * np.conj(u)
    ip, iq = float(p.real), float(p.imag)
    iqc = float(np.clip(iq, -Imax, Imax))
    cap = float(np.sqrt(max(Imax ** 2 - iqc ** 2, 0.0)))
    return complex((np.clip(ip, -cap, cap) + 1j * iqc) * u)


def fault_envelope(V: complex | float, xf: float, Imax: float, Emax: float = 1.3) -> tuple[float, float]:
    """Return ``(|I|_expected, |I|_ceiling)`` set-membership bound for a current-limited GFM."""
    i_exp = min((Emax - float(np.abs(V))) / xf, Imax) if float(np.abs(V)) < Emax else 0.0
    return float(max(i_exp, 0.0)), float(Imax)
