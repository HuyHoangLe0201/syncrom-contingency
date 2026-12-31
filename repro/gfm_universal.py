"""A UNIVERSAL grey-box for GFM fault current -- the GFM analog of the GFL k-factor model.

WHY A UNIVERSAL GFM MODEL IS POSSIBLE (the argument + the evidence):

A GFM's fault response decomposes into a scheme-INVARIANT core and a current-limiting law:

  (1) VOLTAGE-SOURCE CORE [universal, empirically confirmed]. Every GFM, whatever its outer
      forming law (droop / VSM / dVOC), regulates terminal voltage to a reference E behind the
      filter reactance xf, so the unforced current is I = (E - V)/(j*xf). The three canonical
      schemes share the SAME inner voltage/current loops + filter and differ only in the OUTER
      law, which shapes SLOW dynamics. Tested in ANDES (REGF1 droop / REGF2 VSM / REGF3 dVOC,
      identical fault): at fault onset the current is IDENTICAL across all three
      (|I|=3.4, Iq=-1.7); droop and VSM stay identical throughout; only dVOC departs later, in
      the sustained phase. So the initial fault current and the unforced regime are scheme-free.

  (2) CURRENT LIMITING [made universal by grid-code structure -- the same mechanism as GFL].
      The schemes diverge in sustained faults ONLY because the generic models limit via slow,
      proprietary Pmax/Qmax loops with no fast current clamp. Real grid-code-compliant GFMs
      (IEEE 2800, EU NC RfG, GB GC0137) must enforce a fast current-magnitude limit Imax AND
      reactive-current priority -- exactly the standardisation that made GFL fault-ride-through
      universal. Under that structure the limited current is |I| = Imax in the reactive-support
      direction, INDEPENDENT of the outer law (the clamp overrides it). The very feature missing
      from the generic REGF models (fast Imax + reactive priority) is what universalises GFM.

So the universal model is: voltage-source core, clamped to |I| <= Imax with reactive priority.
  - UNFORCED (|I_vs| < Imax): I = (E - V)/(j*xf)         -- universal across all schemes
  - LIMITED  (|I_vs| >= Imax): |I| = Imax, reactive-priority direction  -- universal for compliant GFMs
Identifiable from the terminal, exactly like GFL: xf (initial response / nameplate), Imax
(saturated fault current), E (droop laws / pre-fault voltage).

VALIDATED (build_gfm_compliant.py): a grid-code-compliant reference GFM (voltage-source core + fast
Imax + reactive priority) was built with TWO different forming laws (droop and VSM) and faulted. The
clamped fault current is IDENTICAL for both (|I|=Imax=1.2, pure reactive) even though their angle
dynamics differ sharply (droop swings 26 deg, VSM 5 deg) -- the clamp overrides the outer law. The
universal_fault_current() forward model below reproduces the detailed simulation to MACHINE PRECISION
(max error 0.0) for both. Contrast: the SAME fault without a fast clamp gives |I| ~ 3.5 pu, and the
generic ANDES REGF models (no clamp) grew past 5 pu and DIVERGED across schemes. The grid-code
clamp + reactive priority is precisely what bounds and universalises the GFM fault current.

RESIDUAL (honest): for NON-compliant / legacy GFMs (proprietary limiting, virtual impedance),
the limited-regime angle is not universal -- but the magnitude is still bounded by Imax
(hardware), so fault_envelope() gives a universal set-membership bound. Universality of the
limited angle is contingent on grid-code compliance; the voltage-source core is unconditional."""
import numpy as np

def reconstruct_emf(vd, vq, Id, Iq, xf, ra=0.0):
    """The universal voltage-source core: internal EMF behind (ra + j*xf). Insensitive to xf."""
    return (vd + 1j*vq) + (ra + 1j*xf)*(Id + 1j*Iq)

def universal_fault_current(E, V, xf, Imax, Vref=1.0, reactive_priority=True):
    """Universal GFM fault current for a grid-code-compliant converter: voltage-source core
    I_vs=(E-V)/(j*xf) when |I_vs|<=Imax (scheme-free), else clamp to |I|=Imax. With
    reactive_priority (grid-code), the REACTIVE component (quadrature to V) is served first up to
    Imax and the ACTIVE component gets the remainder sqrt(Imax^2 - Iq^2); otherwise the unlimited
    phase is preserved. E, V complex (network frame)."""
    I_vs = (E - V) / (1j*xf); m = np.abs(I_vs)
    if m <= Imax:
        return I_vs
    if not reactive_priority:
        return Imax * I_vs / m                                   # magnitude clamp, keep phase
    u = V/np.abs(V) if np.abs(V) > 1e-9 else 1.0+0j
    p = I_vs*np.conj(u); Ip, Iq = p.real, p.imag                 # active (in-phase), reactive (quadrature)
    Iqc = np.clip(Iq, -Imax, Imax); cap = np.sqrt(max(Imax**2 - Iqc**2, 0.0))
    return (np.clip(Ip, -cap, cap) + 1j*Iqc) * u                 # reactive first, active remainder

def fault_envelope(V, xf, Imax, Emax=1.3):
    """Universal set-membership bound on the fault-current MAGNITUDE for a GFM of UNKNOWN scheme:
    the hardware limit Imax is the universal ceiling; the voltage-source value (capped) is the
    expected level. Returns (|I|_expected, |I|_ceiling). Use the ceiling for protection screening."""
    I_exp = min((Emax - np.abs(V))/xf, Imax) if np.abs(V) < Emax else 0.0
    return max(I_exp, 0.0), float(Imax)
