"""
Ambroxol -> active lysosomal GCase -> GlcCer/GlcSph substrate model (prototype, v2).

SUBSTRATE MODULE
    States   G(t) = GlcCer, L(t) = GlcSph     one well-mixed lysosomal compartment
    Input    e(t) = active lysosomal GCase relative to a reference level
    Time     days

    v_G  = V_G * e * G / (K_G + G)               GCase hydrolysis of GlcCer
    v_L  = V_L * e * L / (K_L + L)               GCase hydrolysis of GlcSph
    v_AC = k_AC * G                              acid ceramidase, first-order (default)
         = V_AC * G^n / (K_AC^n + G^n)           or saturating/Hill (ac_form="mm")
    dG/dt = q_G - v_G - v_AC - k_G * G
    dL/dt = q_L + v_AC - v_L - k_L * L

UPSTREAM AMBROXOL MODULE (replaces the e(t) stub)
    C(t)  CSF ambroxol [uM]:      dC/dt = k_pk * (C_ss(dose) - C)
    P(t)  lysosomal GCase protein, relative to the untreated level P0:
                                  dP/dt = k_deg * (P0 * F(C) - P)
          F(C) = 1 + (F_max - 1) * kappa*C / (EC50 + kappa*C)     chaperone gain
    e(t) = P(t) / (1 + C / Ki_lys)        Ki_lys = inf by default (no lysosomal inhibition)

OBSERVATION MODEL
    CSF GlcCer          = s_G * G          CSF GlcSph  = s_L * L
    CSF GCase protein   = s_P * P          CSF GCase activity = s_A * P * rho(C)
    s_* are unknown scale factors: CSF levels are not lysosomal concentrations.

WHAT IS SOURCED AND WHAT IS NOT  (see SOURCES at the bottom of this docstring)
    Measured:  K_G = 108 uM [1]; ambroxol Ki 5.2 uM at pH 7.0 and 23 uM at pH 5.6 on
               recombinant enzyme, no inhibition at pH 4.3 [2]; CSF ambroxol +156 ng/mL,
               serum 1432 ng/mL, CSF GCase protein +35%, CSF GCase activity -19% at day 186
               on 1.26 g/day; 500 nM ambroxol added to healthy CSF lowers GCase activity
               by 42% [3].
    Adapted:   PARAMS_UM rates come from a published MODEL [4] whose authors describe the
               linear rate constants as guesses and chose V_max values to give plausible
               concentrations. They are not measurements.
    Derived:   Ki_csf_empirical = 0.69 uM from the 42% in-CSF inhibition [3];
               k_deg = 0.3/day from a fibroblast washout [2]; k_AC from [4]'s flux.
               Each derivation is written out next to the constant.
    Assumed:   k_pk, EC50, F_max, the linear dose-to-CSF relation, the untreated enzyme
               level E0, and that CSF GCase protein tracks active lysosomal GCase.
    Calibrated: kappa is set so the model reproduces the +35% protein change in [3].
               That number is therefore matched, not predicted.

SIMPLIFICATIONS AND KNOWN GAPS
    - CSF GCase activity. With the recombinant-enzyme Ki (5.2 uM) the model predicts a
      25% RISE; the trial saw a 19% FALL [3]. With the inhibition the trial authors
      measured directly in CSF (apparent Ki 0.69 uM) the model predicts a 15.5% fall.
      The two inhibition constants differ about 7.5-fold and that is not explained.
    - Dosing. The trial escalated the dose over days 1-28 [3]; the model applies the
      full dose from day 0, so it runs ahead of the trial during the first month.
    - No GlcSph inhibition of GCase and no alpha-synuclein feedback, so no bistability [4].
    - No substrate competition between GlcCer and GlcSph for GCase.

SOURCES
    [1] Motabar et al., Anal Bioanal Chem 402(2):731-739 (2012).
        https://pmc.ncbi.nlm.nih.gov/articles/PMC3351006/
    [2] Maegawa et al., J Biol Chem 284(35):23502-23516 (2009).
        https://pmc.ncbi.nlm.nih.gov/articles/PMC2749124/
    [3] Mullin et al., JAMA Neurol 77(4):427-434 (2020), the AiM-PD trial.
        https://pmc.ncbi.nlm.nih.gov/articles/PMC6990847
    [4] Reed, Best, Lansbury, Justman, Nijhout, Math Biosci 402:109827 (2026).
        https://doi.org/10.1016/j.mbs.2026.109827
    [5] Huh et al., npj Parkinson's Disease (2021), PPMI CSF GlcCer.
        https://pmc.ncbi.nlm.nih.gov/articles/PMC8608962
    [6] Alcalay et al., Ann Clin Transl Neurol 7(10):1816-1830 (2020), PPMI blood GCase.
        https://pmc.ncbi.nlm.nih.gov/articles/PMC7545591
    [7] den Heijer et al., Mov Disord 38(5):783-795 (2023), assay variability.
        https://scholarlypublications.universiteitleiden.nl/access/item%3A3720645/view

Run:  python gcase_substrate.py            full run; the identifiability ladder takes about 9 minutes
      python gcase_substrate.py --no-fit   self-test, ambroxol check, paired arms, plot (seconds)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

EFunc = Callable[[float], float]


# ==========================================================================
# 1. Substrate module
# ==========================================================================
@dataclass(frozen=True)
class Params:
    """Defaults are the ILLUSTRATIVE normalized set (no units, not sourced)."""
    q_G: float = 1.0     # GlcCer input                      [conc/day]
    V_G: float = 2.0     # GlcCer clearance capacity at e=1  [conc/day]
    K_G: float = 1.0     # GlcCer half-saturation            [conc]
    k_AC: float = 0.05   # first-order GlcCer->GlcSph        [1/day]
    V_L: float = 0.5     # GlcSph clearance capacity at e=1  [conc/day]
    K_L: float = 0.5     # GlcSph half-saturation            [conc]
    q_L: float = 0.0     # extra GlcSph input                [conc/day]
    k_G: float = 0.0     # other GlcCer removal              [1/day]
    k_L: float = 0.0     # other GlcSph removal              [1/day]
    ac_form: str = "first_order"   # or "mm"
    V_AC: float = 0.25   # ac_form == "mm" only              [conc/day]
    K_AC: float = 5.0    # ac_form == "mm" only              [conc]
    n_AC: float = 1.0    # Hill exponent, ac_form == "mm" only
    sigma_G: float = 0.0  # multiplicative noise, SDE only   [1/sqrt(day)]
    sigma_L: float = 0.0


ILLUSTRATIVE = Params()

# Same structure with slow "other removal" switched on; used for the identifiability ladder.
ILLUSTRATIVE_SLOW = replace(ILLUSTRATIVE, k_G=0.02, k_L=0.02)

# Micromolar set. K_G is measured [1]. Everything else is adapted from the model in [4]
# (per-hour values x 24) and inherits that model's guesses. e = 1 is that model's normal state.
PARAMS_UM = Params(
    # q_G: [4] feeds 50 uM/hr of GM3 into the pathway, all of which passes through GlcCer.
    #      50 x 24 = 1200 uM/day. [4] also recycles sphingosine and GlcCer back to GM3, so its
    #      true GlcCer inflow is higher; 1200 is a lower bound and recycling is ignored here.
    q_G=1200.0,
    # V_G: [4] Table 2, GCase1 V_max 400 uM/hr x 24. [4] multiplies this by 1.9/(1+GluSph) and
    #      1.66/(1+So); those factors are near 1 in its normal state and are dropped here.
    V_G=9600.0,
    # K_G: [1] Table 1. Natural GlcCer, recombinant enzyme, pH 5.9, 37 C, 10 mM taurocholate.
    #      ([4] uses 33 uM and cites a literature range of 14-650 uM.)
    K_G=108.0,
    # k_AC: [4] uses V_ACR2 = 20 G^2 / (90^2 + G^2) uM/hr. At this set's untreated steady state
    #      G = 19.1 uM that is 20*364.8/8464.8 = 0.862 uM/hr = 20.7 uM/day, and 20.7/19.1 = 1.08
    #      per day, rounded to 1. Circular: G = 19.1 is itself computed with k_AC = 1.
    k_AC=1.0,
    # V_L, K_L: ASSUMED equal to [4]'s GCase1 constants for GlcCer (400 uM/hr, 33 uM). [4] writes
    #      GlcSph hydrolysis as V_GCase1(GluSph) without separate constants, and no GlcSph-specific
    #      kinetic measurement was found.
    V_L=9600.0,
    K_L=33.0,
    # k_G: [4] Table 3, GlcCer to GM3 (0.5/hr) + GlcCer out (0.5/hr) = 1/hr = 24/day. Guesses per [4].
    k_G=24.0,
    # k_L: [4] Table 3, GlcSph to plasma, 1/hr = 24/day. A guess per [4].
    k_L=24.0,
)


def e_constant(level: float) -> EFunc:
    return lambda t: level


def e_step(before: float, after: float, t_on: float = 0.0) -> EFunc:
    return lambda t: after if t >= t_on else before


def e_ramp(before: float, after: float, t_on: float = 0.0, duration: float = 30.0) -> EFunc:
    return lambda t: before + (after - before) * min(max((t - t_on) / duration, 0.0), 1.0)


def e_from_grid(t_grid: np.ndarray, values: np.ndarray) -> EFunc:
    return lambda t: np.interp(t, t_grid, values)


def fluxes(G, L, e, p: Params):
    """Works on floats or numpy arrays."""
    v_G = p.V_G * e * G / (p.K_G + G)
    v_L = p.V_L * e * L / (p.K_L + L)
    if p.ac_form == "first_order":
        v_AC = p.k_AC * G
    elif p.ac_form == "mm":
        v_AC = p.V_AC * G**p.n_AC / (p.K_AC**p.n_AC + G**p.n_AC)
    else:
        raise ValueError(f"unknown ac_form {p.ac_form!r}")
    return v_G, v_L, v_AC


def drift(G, L, e, p: Params):
    v_G, v_L, v_AC = fluxes(G, L, e, p)
    return p.q_G - v_G - v_AC - p.k_G * G, p.q_L + v_AC - v_L - p.k_L * L


def rhs(t, y, p: Params, e_of_t: EFunc):
    dG, dL = drift(max(y[0], 0.0), max(y[1], 0.0), e_of_t(t), p)
    return [dG, dL]


def steady_state(p: Params, e: float) -> tuple[float, float]:
    """Steady state at a fixed enzyme level. Raises if removal cannot match input."""
    def root(f, what):
        hi = 1.0
        while f(hi) > 0:
            hi *= 2.0
            if hi > 1e12:
                raise ValueError(f"no finite {what} steady state at e={e}")
        return brentq(f, 0.0, hi, xtol=1e-13, rtol=1e-13)

    G = root(lambda g: drift(g, 0.0, e, p)[0], "GlcCer")
    L = root(lambda l: drift(G, l, e, p)[1], "GlcSph")
    return G, L


def max_rate(p: Params, e_max: float = 1.0) -> float:
    """Fastest relaxation rate [1/day]; sets the explicit-SDE step and the sampling timescale."""
    return max(p.V_G * e_max / p.K_G + p.k_G + p.k_AC, p.V_L * e_max / p.K_L + p.k_L)


def relaxation_times(p: Params, e: float) -> tuple[float, float]:
    """Local relaxation times [days] of G and L at the steady state for enzyme level e.
    tau = 1 / (d(removal)/d(state)); for the saturating term d/dG [V e G/(K+G)] = V e K/(K+G)^2."""
    G, L = steady_state(p, e)
    if p.ac_form == "first_order":
        d_ac = p.k_AC
    else:
        n, K = p.n_AC, p.K_AC
        d_ac = p.V_AC * n * K**n * G**(n - 1) / (K**n + G**n)**2
    rate_G = p.V_G * e * p.K_G / (p.K_G + G)**2 + d_ac + p.k_G
    rate_L = p.V_L * e * p.K_L / (p.K_L + L)**2 + p.k_L
    return 1.0 / rate_G, 1.0 / rate_L


def simulate_ode(p: Params, e_of_t: EFunc, y0, t_eval, breaks: Sequence[float] = ()) -> np.ndarray:
    """Deterministic trajectory, shape (len(t_eval), 2). `breaks` = times where e(t) jumps."""
    t_eval = np.asarray(t_eval, float)
    edges = [t_eval[0]] + sorted(b for b in breaks if t_eval[0] < b < t_eval[-1]) + [t_eval[-1]]
    out = np.empty((len(t_eval), 2))
    y = list(y0)
    for a, b in zip(edges[:-1], edges[1:]):
        last = b == edges[-1]
        mask = (t_eval >= a) & ((t_eval <= b) if last else (t_eval < b))
        te = t_eval[mask]
        if len(te) == 0 or te[-1] < b:
            te = np.append(te, b)          # also land on the segment end to carry the state over
        sol = solve_ivp(rhs, (a, b), y, args=(p, e_of_t), method="LSODA",
                        t_eval=te, rtol=1e-8, atol=1e-10)
        if not sol.success:
            raise RuntimeError(sol.message)
        out[mask] = sol.y.T[:mask.sum()]
        y = sol.y[:, -1]
    return out


def simulate_sde(p: Params, e_of_t: EFunc, y0, t_end: float, dt: float,
                 seeds: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Milstein scheme, multiplicative noise sigma * X dW, all seeds advanced together.
    Returns t (n+1,) and y (n_seeds, n+1, 2). The noise for a seed depends only on the seed."""
    n = int(round(t_end / dt))
    t = np.linspace(0.0, n * dt, n + 1)
    e = np.array([e_of_t(ti) for ti in t])
    if dt * max_rate(p, e.max()) > 1.0:
        raise ValueError(f"dt={dt} is too large for explicit stepping; use dt <= "
                         f"{0.5 / max_rate(p, e.max()):.2g} days")
    sig = np.array([p.sigma_G, p.sigma_L])
    dW = np.stack([np.random.default_rng(s).normal(0.0, np.sqrt(dt), (n, 2)) for s in seeds])
    y = np.empty((len(seeds), n + 1, 2))
    y[:, 0] = y0
    for i in range(n):
        yi = y[:, i]
        dG, dL = drift(yi[:, 0], yi[:, 1], e[i], p)
        step = (yi + np.stack([dG, dL], 1) * dt + sig * yi * dW[:, i]
                + 0.5 * sig**2 * yi * (dW[:, i]**2 - dt))
        y[:, i + 1] = np.maximum(step, 0.0)
    return t, y


def paired_comparison(p: Params, e_untreated: EFunc, e_treated: EFunc, y0, days, seeds,
                      dt: float) -> dict:
    """Both arms share noise seed-by-seed. RELATIVE % reductions, mean and SD over seeds:
       vs_untreated = 100 * (untreated - treated) / untreated     at the same day
       vs_baseline  = 100 * (treated(0) - treated(day)) / treated(0)"""
    days = np.asarray(days, float)
    idx = np.round(days / dt).astype(int)
    _, yu = simulate_sde(p, e_untreated, y0, days.max(), dt, seeds)
    _, yt = simulate_sde(p, e_treated, y0, days.max(), dt, seeds)
    vu = 100 * (yu[:, idx] - yt[:, idx]) / yu[:, idx]
    vb = 100 * (yt[:, [0]] - yt[:, idx]) / yt[:, [0]]
    return {"days": days, "vs_untreated": (vu.mean(0), vu.std(0, ddof=1)),
            "vs_baseline": (vb.mean(0), vb.std(0, ddof=1))}


# ==========================================================================
# 2. Upstream ambroxol module
# ==========================================================================
# Ambroxol free base C13H18Br2N2O: 13(12.011) + 18(1.008) + 2(79.904) + 2(14.007) + 15.999
# = 378.10 g/mol. [3] itself equates 500 nM with 189 ng/mL (0.5 x 378.1 = 189), so its ng/mL
# figures refer to the free base.
AMBROXOL_MW = 378.1
TRIAL_DOSE = 1.26                         # g/day, 420 mg three times daily      [3]
TRIAL_CSF_UM = 156.0 / AMBROXOL_MW        # 156 ng/mL  -> 0.413 uM at day 186    [3]
TRIAL_SERUM_UM = 1432.0 / AMBROXOL_MW     # 1432 ng/mL -> 3.79 uM at day 186     [3]
TRIAL_PROTEIN_FOLD = 1.0 + 88.0 / 250.0   # +88 pmol/L on a baseline of 250      [3]  = 1.352
TRIAL_ACTIVITY_FOLD = 1.0 - 0.059 / 0.309 # -0.059 on 0.309 nmol/mL/h            [3]  = 0.809

KI_RECOMBINANT_PH7 = 5.2                  # uM, recombinant GCase, artificial substrate [2]
# In [3], adding 500 nM ambroxol to healthy CSF lowered GCase activity by 42%. For one-site
# inhibition, remaining activity = 1 / (1 + C/Ki), so Ki = C * remaining / (1 - remaining)
# = 0.5 * 0.58 / 0.42 = 0.690 uM.
KI_CSF_EMPIRICAL = 0.5 * 0.58 / 0.42


@dataclass(frozen=True)
class Ambroxol:
    # css_per_g: 0.413 uM / 1.26 g/day = 0.327 uM per g/day. Proportionality to dose is ASSUMED
    #   (one dose level measured). It has no effect on results at the trial dose.
    css_per_g: float = TRIAL_CSF_UM / TRIAL_DOSE
    # k_pk [1/day]: ASSUMED. No CSF time course exists; [3] sampled CSF at days 0 and 186 only.
    #   Results from day 30 on are insensitive to it (see sensitivity()).
    k_pk: float = 1.0
    # k_deg [1/day]: DERIVED from [2] Fig. 3B. After 5 days at 60 uM, relative activity was about
    #   2.5 and was about 1.25 six days after washout (bar heights read by eye; [2] says baseline
    #   is reached "within ~6 days"). Excess over baseline fell from 1.5 to 0.25, so
    #   k = ln(1.5/0.25)/6 = ln(6)/6 = 0.30/day. Fibroblasts, and washout mixes drug loss with
    #   enzyme turnover, so this is rough.
    k_deg: float = 0.3
    # F_max: ASSUMED 2. [2] reports about 2-fold activity in N370S lymphoblasts at 30 uM (data
    #   not shown there); that is one concentration, not a measured maximum.
    F_max: float = 2.0
    # EC50 [uM]: ASSUMED 10. [2] shows enhancement between 5 and 60 uM but fits no EC50.
    EC50: float = 10.0
    # kappa: CALIBRATED by calibrate_kappa(). Only kappa/EC50 matters, and at the trial dose the
    #   gain equals the calibration target whatever F_max and EC50 are (see selftest()).
    kappa: float = 1.0
    # Ki_lys [uM]: inf. [2] found no inhibition at pH 4.3 and says ambroxol "ceases to be an
    #   inhibitor of GCase below pH 4.5". Lysosomal pH is taken to be in that range.
    Ki_lys: float = np.inf

    def gain(self, C):
        ce = self.kappa * C
        return 1.0 + (self.F_max - 1.0) * ce / (self.EC50 + ce)


def calibrate_kappa(amb: Ambroxol, fold: float = TRIAL_PROTEIN_FOLD,
                    C: float = TRIAL_CSF_UM) -> Ambroxol:
    """Choose kappa so the steady-state protein gain at CSF level C equals `fold`.
    F = 1 + (F_max-1) x/(1+x) with x = kappa*C/EC50, so x/(1+x) = (fold-1)/(F_max-1) = 0.352,
    x = 0.352/0.648 = 0.543, kappa*C = 5.43 uM, kappa = 5.43/0.4126 = 13.2."""
    x = (fold - 1.0) / (amb.F_max - 1.0)
    if not 0.0 < x < 1.0:
        raise ValueError("target fold is outside (1, F_max)")
    return replace(amb, kappa=amb.EC50 * x / (1.0 - x) / C)


def ambroxol_enzyme(amb: Ambroxol, dose_g_per_day: float, t_end: float, P0: float = 1.0,
                    step: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns t, C(t) [uM], P(t), e(t). Dosing starts at t = 0 from the untreated state."""
    t = np.linspace(0.0, t_end, int(round(t_end / step)) + 1)
    c_ss = amb.css_per_g * dose_g_per_day
    C = c_ss * (1.0 - np.exp(-amb.k_pk * t))
    sol = solve_ivp(lambda s, P: amb.k_deg * (P0 * amb.gain(c_ss * (1 - np.exp(-amb.k_pk * s))) - P),
                    (0.0, t_end), [P0], t_eval=t, rtol=1e-9, atol=1e-12)
    P = sol.y[0]
    return t, C, P, P / (1.0 + C / amb.Ki_lys)


AMB = calibrate_kappa(Ambroxol())


def ambroxol_check(amb: Ambroxol = AMB) -> dict:
    """Compare the module with the day-186 trial readouts in [3].
    Measured CSF activity = protein x rho, where rho = 1/(1 + C/Ki) is the fraction of CSF
    enzyme not inhibited by the ambroxol in the sample."""
    t, C, P, e = ambroxol_enzyme(amb, TRIAL_DOSE, 186.0)
    rho = {k: 1.0 / (1.0 + C[-1] / ki) for k, ki in
           (("recombinant", KI_RECOMBINANT_PH7), ("csf", KI_CSF_EMPIRICAL))}
    return {"csf_uM": C[-1], "protein_fold": P[-1], "e_fold": e[-1],
            "rho_recombinant": rho["recombinant"], "rho_csf": rho["csf"],
            "activity_recombinant": P[-1] * rho["recombinant"],
            "activity_csf": P[-1] * rho["csf"],
            "activity_observed": TRIAL_ACTIVITY_FOLD,
            "rho_needed": TRIAL_ACTIVITY_FOLD / TRIAL_PROTEIN_FOLD,
            "site_uM": amb.kappa * C[-1], "site_over_serum": amb.kappa * C[-1] / TRIAL_SERUM_UM}


def sensitivity(E0s=(0.3, 0.5, 0.7, 0.9)) -> dict:
    """Deterministic checks on the assumed quantities.
    'E0': steady-state % reduction in G and L when e goes from E0 to E0 * 1.352, for each set
          (nan where the untreated state has no finite steady state).
    'k_pk': e at days 30 and 186 for k_pk = 0.2, 1, 5 per day."""
    out = {"E0": {}, "k_pk": {}}
    for name, p in (("illustrative", ILLUSTRATIVE), ("micromolar", PARAMS_UM)):
        for E0 in E0s:
            try:
                a, b = np.array(steady_state(p, E0)), np.array(steady_state(p, E0 * TRIAL_PROTEIN_FOLD))
                out["E0"][(name, E0)] = 100 * (a - b) / a
            except ValueError:      # removal cannot match input: the state grows without bound
                out["E0"][(name, E0)] = np.array([np.nan, np.nan])
    for k in (0.2, 1.0, 5.0):
        t, _, _, e = ambroxol_enzyme(replace(AMB, k_pk=k), TRIAL_DOSE, 186.0, P0=0.5)
        out["k_pk"][k] = (np.interp(30, t, e), e[-1])
    return out


def baseline_artifact(seeds=range(10), day: float = 168.0) -> dict:
    """Why a paired untreated arm is needed. Illustrative set, e ramps 0.50 -> 0.65 over 30 days
    (the stub input, not the ambroxol module). Start at the untreated steady state, then 50% above."""
    pn = replace(ILLUSTRATIVE, sigma_G=0.03, sigma_L=0.03)
    ss = np.array(steady_state(ILLUSTRATIVE, 0.5))
    out = {}
    for label, y0 in (("at steady state", ss), ("50% above steady state", 1.5 * ss)):
        r = paired_comparison(pn, e_constant(0.5), e_ramp(0.5, 0.65, 0.0, 30.0), y0, [day], seeds, 0.05)
        out[label] = (r["vs_untreated"][0][0, 0], r["vs_baseline"][0][0, 0])
    return out


# ==========================================================================
# 3. Observation model
# ==========================================================================
# model quantity -> (readout, where it exists, what the mapping assumes)
OBSERVATION_MAP = {
    "G": ("CSF GlcCer", "PPMI, LC-MS/MS, 411 participants [5]",
          "CSF level = s_G * lysosomal G; s_G unknown"),
    "L": ("CSF or plasma GlcSph", "PPMI, 2026 preprint doi 10.64898/2026.06.19.733447",
          "fluid level = s_L * lysosomal L; s_L unknown"),
    "e": ("GCase activity, dried blood spot", "PPMI, 4 annual visits [6]",
          "blood activity ratio tracks neuronal lysosomal e; untested"),
    "P": ("CSF GCase protein", "AiM-PD day 0 and day 186 [3]",
          "CSF protein ratio tracks lysosomal GCase protein; untested"),
}
# PPMI is observational: it gives steady-state contrasts between genotype groups, not a
# response to treatment. The only human perturbation data are the AiM-PD CSF readouts [3].


def observe(G, L, P, s_G: float = 1.0, s_L: float = 1.0, s_P: float = 1.0) -> np.ndarray:
    return np.concatenate([s_G * np.asarray(G), s_L * np.asarray(L), s_P * np.asarray(P)])


# ==========================================================================
# 4. Identifiability
# ==========================================================================
KINETIC = ("q_G", "V_G", "K_G", "k_AC", "V_L", "K_L", "k_G", "k_L")
E_STEPS = ((0.5, 0.65), (0.5, 1.0), (1.0, 0.45))     # (before, after), relative to reference
VISITS = (90.0, 186.0, 365.0)


def predict_bench(theta: dict, base: Params, t_obs) -> np.ndarray:
    """Bench-style design: G and L measured directly, in absolute units, e known exactly,
    three separate step changes in e, each starting at steady state."""
    p = replace(base, **{k: v for k, v in theta.items() if k in KINETIC})
    t = np.concatenate([[0.0], t_obs])
    return np.concatenate([simulate_ode(p, e_constant(e1), steady_state(p, e0), t).ravel()
                           for e0, e1 in E_STEPS])


def predict_clinical(theta: dict, base: Params) -> np.ndarray:
    """One treated patient: ambroxol from day 0, CSF GlcCer, GlcSph and GCase protein at
    days 0, 90, 186, 365. e is relative to the patient's own pre-treatment level."""
    p = replace(base, **{k: v for k, v in theta.items() if k in KINETIC})
    t, _, P, e = ambroxol_enzyme(replace(AMB, kappa=theta["kappa"]), TRIAL_DOSE, VISITS[-1])
    tv = np.concatenate([[0.0], VISITS])
    Y = simulate_ode(p, e_from_grid(t, e), steady_state(p, 1.0), tv)
    return observe(Y[:, 0], Y[:, 1], np.interp(tv, t, P), theta["s_G"], theta["s_L"], theta["s_P"])


def fit(predict: Callable[[dict], np.ndarray], true: dict, cv: float, n_starts: int = 8,
        seed: int = 0, noise_seed: int = 1) -> dict:
    """Simulate data from `true`, add lognormal noise, refit from random starts.
    All parameters are fitted on a log scale with bounds of 100x either side of the truth."""
    names = list(true)
    theta0 = np.log([true[k] for k in names])
    data = predict(true) * np.exp(np.random.default_rng(noise_seed).normal(0, cv, predict(true).shape))

    def resid(theta):
        try:
            pred = predict(dict(zip(names, np.exp(theta))))
            r = (np.log(pred) - np.log(data)) / cv
            return r if np.all(np.isfinite(r)) else np.full(data.size, 1e3)
        except (ValueError, RuntimeError):
            return np.full(data.size, 1e3)

    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n_starts):
        x0 = theta0 + rng.uniform(-np.log(5), np.log(5), len(names))
        r = least_squares(resid, x0, bounds=(theta0 - np.log(100), theta0 + np.log(100)),
                          diff_step=1e-4, max_nfev=80)
        runs.append((r.cost, r.x, r.jac))
    runs.sort(key=lambda r: r[0])
    cost, best, J = runs[0]
    near = np.exp([x for c, x, _ in runs if c <= cost + 2.0])
    # Local uncertainty of each log-parameter, with a weak prior the width of the bounds so
    # that directions the data cannot see come out wide instead of being dropped.
    cov = np.linalg.inv(J.T @ J + np.eye(len(names)) / np.log(100)**2)
    return {"names": names, "true": np.exp(theta0), "best": np.exp(best), "n_data": data.size,
            "log_sd": np.sqrt(np.diag(cov)), "fold_range": near.max(0) / near.min(0),
            "n_equiv": len(near)}


def identifiable(res: dict, limit: float = 0.30) -> list[str]:
    return [k for k, sd in zip(res["names"], res["log_sd"]) if sd < limit]


def report(label: str, res: dict) -> None:
    ok = identifiable(res)
    print(f"\n{label}")
    print(f"  {res['n_data']} data points, {len(res['names'])} free parameters, "
          f"{len(ok)} recovered to within 30%: {', '.join(ok) if ok else 'none'}")
    print(f"  {'param':6s} {'true':>9s} {'fit/true':>9s} {'approx CV':>10s}")
    for k, t, b, sd in zip(res["names"], res["true"], res["best"], res["log_sd"]):
        print(f"  {k:6s} {t:9.4g} {b / t:9.2f} {(f'{100 * sd:.0f}%' if sd < 3 else '>300%'):>10s}")


# ==========================================================================
# 5. Self-test
# ==========================================================================
def selftest() -> None:
    p = ILLUSTRATIVE
    assert np.allclose(steady_state(p, 0.5), (4.0, 2.0), atol=1e-9)             # hand-derived
    y = simulate_ode(p, e_constant(0.5), (4.0, 2.0), [0.0, 500.0])
    assert np.allclose(y[-1], (4.0, 2.0), atol=1e-6)                            # fixed point
    y = simulate_ode(p, e_constant(0.0), (1.0, 1.0), [0.0, 10.0])
    assert np.isclose(y[-1].sum() - 2.0, 10.0 * (p.q_G + p.q_L), rtol=1e-6)     # mass balance
    y = simulate_ode(p, e_step(0.5, 0.8, 5.0), (4.0, 2.0), [0.0, 5.0, 400.0], breaks=[5.0])
    assert np.allclose(y[1], (4.0, 2.0), atol=1e-6)                             # step handled
    assert np.allclose(y[2], steady_state(p, 0.8), rtol=1e-4)
    _, ys = simulate_sde(p, e_constant(0.8), (4.0, 2.0), 50.0, 0.01, [0])
    yo = simulate_ode(p, e_constant(0.8), (4.0, 2.0), [0.0, 50.0])
    assert np.allclose(ys[0, -1], yo[-1], rtol=2e-3)                            # SDE -> ODE
    pn = replace(p, sigma_G=0.05, sigma_L=0.05)
    a = simulate_sde(pn, e_constant(0.5), (4.0, 2.0), 20.0, 0.05, [3, 4])[1]
    b = simulate_sde(pn, e_constant(0.5), (4.0, 2.0), 20.0, 0.05, [4])[1]
    c = simulate_sde(pn, e_constant(0.7), (4.0, 2.0), 20.0, 0.05, [3, 4])[1]
    assert np.array_equal(a[1], b[0])                                           # seed = noise
    assert np.all(c[..., 0] <= a[..., 0] + 1e-12)                               # more enzyme, less G
    pm = replace(p, ac_form="mm", n_AC=2.0)
    assert np.allclose(drift(*steady_state(pm, 0.6), 0.6, pm), 0.0, atol=1e-9)  # Hill AC form
    for bad in (lambda: steady_state(replace(p, k_AC=0.0), 0.4),                # infeasible
                lambda: simulate_sde(PARAMS_UM, e_constant(1.0), (1, 1), 1.0, 0.05, [0])):  # unstable dt
        try:
            bad(); raise AssertionError("expected ValueError")
        except ValueError:
            pass
    assert np.isclose(TRIAL_CSF_UM, 0.4126, atol=1e-4)                          # unit conversion
    assert np.isclose(0.5 * AMBROXOL_MW, 189.0, atol=0.1)                       # matches [3]'s 500 nM = 189 ng/mL
    assert np.isclose(KI_CSF_EMPIRICAL, 0.690, atol=1e-3)
    assert np.isclose(1 / (1 + 0.5 / KI_CSF_EMPIRICAL), 0.58)                   # reproduces the 42% drop
    alt = calibrate_kappa(Ambroxol(EC50=40.0, F_max=3.0))                       # other assumed values,
    assert np.isclose(ambroxol_enzyme(alt, TRIAL_DOSE, 186.0)[2][-1],           # same day-186 result
                      TRIAL_PROTEIN_FOLD, rtol=1e-4)
    tG, tL = relaxation_times(ILLUSTRATIVE, 0.5)                                # hand: 1/0.09, 1/0.02
    assert np.isclose(tG, 1 / 0.09) and np.isclose(tL, 50.0)
    chk = ambroxol_check()
    assert np.isclose(chk["csf_uM"], TRIAL_CSF_UM, rtol=1e-6)
    assert np.isclose(chk["protein_fold"], TRIAL_PROTEIN_FOLD, rtol=1e-4)       # calibration
    _, _, P0, _ = ambroxol_enzyme(AMB, 0.0, 50.0)
    assert np.allclose(P0, 1.0)                                                 # no drug, no change
    assert np.allclose(drift(*steady_state(PARAMS_UM, 0.5), 0.5, PARAMS_UM), 0.0, atol=1e-8)
    print("self-test: 21 checks passed (19 assertions, 2 expected errors)")


# ==========================================================================
# 6. Demo
# ==========================================================================
def main(plot_path: str | None = "gcase_substrate_demo.png", run_fit: bool = True) -> None:
    selftest()

    print("\n== Ambroxol module against the AiM-PD day-186 readouts [3] ==")
    chk = ambroxol_check()
    pct = lambda x: f"{100 * (x - 1):+.1f}%"
    print(f"  CSF ambroxol              {chk['csf_uM']:.4f} uM   (input: measured 156 ng/mL)")
    print(f"  CSF GCase protein         {pct(chk['protein_fold'])}     (calibrated to the observed {pct(TRIAL_PROTEIN_FOLD)})")
    print(f"  CSF GCase activity        observed {pct(chk['activity_observed'])}")
    print(f"    recombinant Ki 5.2 uM:  rho = {chk['rho_recombinant']:.4f}, predicted {pct(chk['activity_recombinant'])}")
    print(f"    in-CSF Ki {KI_CSF_EMPIRICAL:.3f} uM:     rho = {chk['rho_csf']:.4f}, predicted {pct(chk['activity_csf'])}")
    print(f"    rho needed to match:    {chk['rho_needed']:.4f}")
    print(f"  kappa = {AMB.kappa:.2f}; drug level at the enzyme = {chk['site_uM']:.2f} uM "
          f"= {chk['site_over_serum']:.2f} x serum ({TRIAL_SERUM_UM:.2f} uM)")

    print("\n== Sensitivity to assumed quantities ==")
    sens = sensitivity()
    print("  Steady-state % reduction when e rises by the trial protein gain, by untreated level E0")
    print(f"    {'E0':>4s} {'illustrative GlcCer':>20s} {'GlcSph':>8s} {'micromolar GlcCer':>19s} {'GlcSph':>8s}")
    for E0 in (0.3, 0.5, 0.7, 0.9):
        a, b = sens["E0"][("illustrative", E0)], sens["E0"][("micromolar", E0)]
        print(f"    {E0:4.1f} {a[0]:20.1f} {a[1]:8.1f} {b[0]:19.1f} {b[1]:8.1f}")
    print("  e(t) for an untreated level of 0.5, by assumed k_pk")
    for k, (e30, e186) in sens["k_pk"].items():
        print(f"    k_pk = {k:3.1f}/day: e(30) = {e30:.4f}, e(186) = {e186:.4f}")

    print("\n== Why a paired untreated arm is needed (illustrative set, stub ramp, day 168) ==")
    for label, (vu, vb) in baseline_artifact().items():
        print(f"  start {label:24s} GlcCer reduction vs untreated {vu:.1f}%, vs own baseline {vb:.1f}%")

    print("\n== Substrate response to the trial dose, e relative to reference ==")
    E0 = 0.5     # ILLUSTRATIVE untreated level for a GBA1 carrier; not sourced
    t, C, P, e = ambroxol_enzyme(AMB, TRIAL_DOSE, 186.0, P0=E0)
    days, seeds = (30, 90, 186), range(10)
    for name, p, dt in (("Illustrative set (slow turnover)", ILLUSTRATIVE, 0.05),
                        ("Micromolar set adapted from [1],[4] (fast turnover)", PARAMS_UM, 0.002)):
        pn = replace(p, sigma_G=0.03, sigma_L=0.03)
        y0 = steady_state(p, E0)
        r = paired_comparison(pn, e_constant(E0), e_from_grid(t, e), y0, days, seeds, dt)
        tG, tL = relaxation_times(p, E0)
        print(f"\n  {name}")
        print(f"    untreated steady state: GlcCer {y0[0]:.4g}, GlcSph {y0[1]:.4g};  relaxation time "
              f"GlcCer {tG:.3g} d, GlcSph {tL:.3g} d")
        print(f"    {'day':>4s} {'e(t)':>6s} {'GlcCer % reduction vs untreated':>33s} {'GlcSph % reduction vs untreated':>33s}")
        for i, d in enumerate(days):
            m, s = r["vs_untreated"]
            print(f"    {d:4.0f} {np.interp(d, t, e):6.3f} {m[i, 0]:24.1f} +/- {s[i, 0]:4.1f} {m[i, 1]:28.1f} +/- {s[i, 1]:4.1f}")

    print("\n== Identifiability ladder (synthetic data, truth known) ==")
    bench_t = (7, 14, 28, 56, 84, 126, 168, 252, 365)
    ladder = (("ILLUSTRATIVE SLOW SET", ILLUSTRATIVE_SLOW), ("MICROMOLAR SET", PARAMS_UM)) if run_fit else ()
    if not run_fit:
        print("  skipped (--no-fit)")
    for name, base in ladder:
        print(f"\n--- {name} ---")
        six = {k: getattr(base, k) for k in KINETIC[:6]}
        eight = {k: getattr(base, k) for k in KINETIC}
        report("A. Bench ideal: direct, absolute, e known, 3 step experiments, 5% noise; k_G and k_L fixed",
               fit(lambda th: predict_bench(th, base, bench_t), six, 0.05))
        report("B. Same as A with k_G and k_L free",
               fit(lambda th: predict_bench(th, base, bench_t), eight, 0.05))
        # In the clinical design e is relative to the patient's own baseline, taken as 0.5 of reference.
        pat = replace(base, V_G=base.V_G * E0, V_L=base.V_L * E0)
        clin = {k: getattr(pat, k) for k in KINETIC} | {"kappa": AMB.kappa, "s_G": 0.01, "s_L": 0.01, "s_P": 1.0}
        report("C. One treated patient: CSF GlcCer, GlcSph, GCase protein at 4 visits, unknown CSF scale "
               "factors, ambroxol effect free, 20% noise",
               fit(lambda th: predict_clinical(th, pat), clin, 0.20))
        fixed = ("K_G", "K_L", "k_AC", "k_G", "k_L")
        red = {k: v for k, v in clin.items() if k not in fixed}
        report("D. Same data as C with K_G, K_L, k_AC, k_G, k_L fixed at their true values",
               fit(lambda th: predict_clinical(th | {k: clin[k] for k in fixed}, pat), red, 0.20))

    if plot_path:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        ax[0].plot(t, e, color="C0", label="treated, 1.26 g/day")
        ax[0].axhline(E0, color="0.55", label="untreated")
        ax[0].set_title("Active GCase  e(t)"); ax[0].set_ylabel("fraction of reference")
        ax[0].set_ylim(0, 1); ax[0].legend(frameon=False)
        pn = replace(ILLUSTRATIVE, sigma_G=0.03, sigma_L=0.03)
        y0 = steady_state(ILLUSTRATIVE, E0)
        ts, yu = simulate_sde(pn, e_constant(E0), y0, 186.0, 0.05, range(10))
        _, yt = simulate_sde(pn, e_from_grid(t, e), y0, 186.0, 0.05, range(10))
        for j, name in ((0, "GlcCer  G(t)"), (1, "GlcSph  L(t)")):
            ax[j + 1].plot(ts, yu[:, :, j].T, color="0.55", lw=0.7)
            ax[j + 1].plot(ts, yt[:, :, j].T, color="C0", lw=0.7)
            ax[j + 1].set_title(name); ax[j + 1].set_ylim(bottom=0)
            ax[j + 1].set_ylabel("concentration (illustrative units)")
        for a in ax:
            a.set_xlabel("day")
        fig.suptitle("Ambroxol at the trial dose, illustrative slow-turnover set, 10 shared seeds. "
                     "Enzyme gain is calibrated to one trial readout; substrate parameters are not fitted.",
                     fontsize=9)
        fig.tight_layout(); fig.savefig(plot_path, dpi=150)
        print(f"\nplot written to {plot_path}")


if __name__ == "__main__":
    import sys
    main(run_fit="--no-fit" not in sys.argv)
