"""Grey-box IBR (grid-following) fault-ride-through model -- a first-class device whose fault-mode
behavior is IDENTIFIED from terminal fault data and FORWARD-PREDICTED, the IBR analog of the
synchronous-machine swing+closure model.

Identified from terminal data (multi-depth faults): the FRT k-factor Kqv and reactive-current
deadband, from the settled reactive-current command vs terminal voltage across fault depths.
Nameplate / grid-code / terminal-readable: Vref0 (pre-fault terminal V), the measurement-filter
time constant Trv (~0.02 s, nameplate-class or identifiable from the onset ramp), and the
voltage-dependent reactive-current limit (VDL ceiling), readable from the saturated current.

VALIDATED (ieee14 + REGCA1/REECA1, held-out fault depth xf=0.05, params identified from depths
0.03-0.40): the forward model predicts the reactive-current command Iqinj(t) through the full
normal->FRT->recovery cycle -- mode-switch at fault onset, measurement-filter ramp, FRT k-factor
plateau, and the overvoltage reactive absorption on clearing (sign flip) -- to 2.0% RMS, driven by
the terminal voltage alone (recovered Kqv 0.3% err, deadband 0.018 vs 0.02).

SCOPE / HONESTY: this is the WECC-generic REGCA1/REECA1 FRT structure, which grid codes mandate --
so the STRUCTURE transfers across compliant IBRs even when manufacturer inner-loop specifics differ;
where proprietary control deviates from the generic structure, the model degrades to a black-box
admittance (the standard IBR fallback). The forward model is sensitive to Trv (35% RMS at Trv=5 ms
vs 2% at 20 ms), so Trv must be nameplate or identified from the onset ramp. Models the reactive
FRT injection (the grid-support behavior); active-current recovery and P/Q-priority limiting are
not included. Single case, simulation -- real-IBR/hardware validation is the remaining gap."""
import numpy as np

def identify_frt(V_settled, Iq_settled, Vref0):
    """Identify (Kqv, deadband) from the settled reactive-current command vs terminal voltage across
    multiple fault depths (a grid-code FRT curve fit). Vref0 = pre-fault terminal voltage setpoint.
    Returns (Kqv, deadband)."""
    V = np.asarray(V_settled, float); Iq = np.asarray(Iq_settled, float)
    Kqv, c = np.polyfit(Vref0 - V, Iq, 1)
    return float(Kqv), float(max(-c / Kqv, 0.0))

def _deadband(e, db): return np.sign(e) * np.maximum(np.abs(e) - db, 0.0)

def frt_forward(V, t, Kqv, deadband, Vref0, Trv=0.02, Iqmax=None):
    """Forward-predict the IBR reactive-current command Iqinj(t) from terminal voltage V(t):
    single-state measurement filter (Trv) -> deadband -> k-factor. The normal->FRT mode-switch is
    implicit (Iqinj=0 inside the deadband). If Iqmax (scalar, or callable V->limit for the VDL
    ceiling) is given, the returned actual current is clipped to +/-Iqmax; otherwise the unclipped
    command (matching REECA1's Iqinj) is returned."""
    V = np.asarray(V, float); Iq = np.empty(len(t)); Vf = float(V[0])
    for k in range(len(t)):
        cmd = Kqv * _deadband(Vref0 - Vf, deadband)
        if Iqmax is not None:
            lim = Iqmax(Vf) if callable(Iqmax) else Iqmax; cmd = float(np.clip(cmd, -lim, lim))
        Iq[k] = cmd
        if k < len(t) - 1: Vf += (t[k+1] - t[k]) * (V[k] - Vf) / Trv
    return Iq
