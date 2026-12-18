#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bridge scour reliability and decision model with persistent uncertainty
in foundation depth (D_F) and relative scour capacity (D_Ru).

Both D_F and D_Ru are sampled once for each hypothetical bridge and are
treated as time-invariant over that bridge's lifetime.

For each fixed total scour capacity D_Tu = D_F * D_Ru:
    - failure and monitoring event rates are calculated conditionally;
    - conditional life-cycle costs are calculated using those rates.

Information states:
    Prior:
        Marginalise conditional costs over both D_F and D_Ru, then choose
        one action using the lowest prior expected cost.

    Posterior:
        D_F is known, while D_Ru remains uncertain. Marginalise costs
        over D_Ru for the observed D_F.

    Pre-posterior:
        For each possible D_F, first marginalise costs over D_Ru, then
        choose the optimal action. Finally average the minimum costs
        over the prior distribution of D_F.

The cost equations below use the infinite decision horizon, as in the
original script (t_d -> infinity).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import lognorm


plt.rcParams.update({"font.size": 14})


# ==========================================================================
# Define costs
# ==========================================================================

C_HL = 3_000_000       # Human loss
C_RB = 2_000_000       # Bridge reconstruction
C_CB = 15_000          # Bridge closure
C_S = 5_000             # Monitoring system installation
C_RR = 80_000           # Riprap installation

# Normalise all costs by the bridge reconstruction cost
gamma_HL = C_HL / C_RB
gamma_CB = C_CB / C_RB
gamma_RR = C_RR / C_RB
gamma_S = C_S / C_RB

# Annual discount rate
DISCOUNT_RATE = 0.05


# ==========================================================================
# Conditional expected-cost functions
# ==========================================================================

def DN(lambda_F):
    """Normalised infinite-horizon do-nothing cost, conditional on capacity."""
    lambda_F = np.asarray(lambda_F)
    return (1.0 + gamma_HL) * lambda_F / (lambda_F + DISCOUNT_RATE)


def RR():
    """Normalised riprap cost; assumed to eliminate scour failure."""
    return gamma_RR


def PVCM(lambda_F, lambda_C, lambda_NF):
    """Normalised infinite-horizon monitoring cost, conditional on capacity."""
    lambda_F = np.asarray(lambda_F)
    lambda_C = np.asarray(lambda_C)
    lambda_NF = np.asarray(lambda_NF)

    return gamma_S + (
        lambda_F
        + gamma_CB * lambda_C
        + gamma_HL * lambda_NF
    ) / (lambda_F + DISCOUNT_RATE)


# ==========================================================================
# Main model
# ==========================================================================

def run_DT_failure_model(
    waterlevel_file,
    y0,
    y200,
    Wp,
    f_PS,
    f_PA,
    f_d,
    bias,
    sigma_DT_error,
    mu,
    sigma,
    DF_known,
    DFmedian,
    sigma_ln_DF,
    T=30,
    n_samples=100000,
    dt_range=(0, 7),
    seed=1,
    n_foundation_samples=20000,
    n_relative_capacity_samples=2000,
):
    """
    Run the bridge scour failure and decision model.

    Parameters
    ----------
    waterlevel_file : str
        CSV file containing the column 'Water level from Q (m)'.
    y0 : float
        Threshold water level defining a flood event.
    y200 : float
        Monitoring/bridge-closure water-level threshold.
    Wp, f_PS, f_PA, f_d, bias : float
        Parameters used in the scour-demand equation.
    sigma_DT_error : float
        Standard deviation of the multiplicative scour-demand error.
    mu : float
        Median relative scour capacity D_Ru.
    sigma : float
        Standard deviation of D_Ru on the original scale, used to derive
        its logarithmic standard deviation (coefficient-of-variation
        parameterisation).
    DF_known : float
        Foundation depth assumed known in the posterior illustration.
    DFmedian : float
        Median prior foundation depth.
    sigma_ln_DF : float
        Logarithmic standard deviation of foundation depth.
    T : float
        Duration of the water-level record in years.
    n_samples : int
        Number of conditional flood-event samples used to estimate demand
        and conditional event rates.
    dt_range : tuple
        Range of scour-demand/capacity values shown in the plots.
    seed : int
        Random seed.
    n_foundation_samples : int
        Number of prior foundation-depth samples.
    n_relative_capacity_samples : int
        Number of persistent relative scour-capacity samples used for each
        foundation-depth realisation.

    Returns
    -------
    results : dict
        Prior costs, pre-posterior cost, VoI and other summary statistics.
    Pf_prior : float
        Marginal single-event prior probability of failure.
    E_Pf_post : float
        Mean posterior single-event probability of failure over prior
        foundation-depth realisations.
    P_fail_post : list
        Posterior single-event failure probabilities for sampled D_F.
    DF_list : ndarray
        Sampled foundation depths.
    """

    rng = np.random.default_rng(seed)

    # ----------------------------------------------------------------------
    # 1. Load water levels and estimate flood-event rate and exceedance model
    # ----------------------------------------------------------------------

    df = pd.read_csv(waterlevel_file)
    data = df["Water level from Q (m)"].dropna().reset_index(drop=True)

    above = data > y0
    events_start = above & (~above.shift(1, fill_value=False))
    num_events = int(events_start.sum())

    if num_events == 0:
        raise ValueError(
            "No independent flood events above y0 were identified in the "
            "water-level record. Check y0 and the input data."
        )

    nu = num_events / T

    exceedances = data[data > y0] - y0
    beta_exp = float(exceedances.mean())

    if not np.isfinite(beta_exp) or beta_exp <= 0:
        raise ValueError(
            "The fitted exponential scale for water-level exceedances "
            "must be positive."
        )

    print(f"Number of flood events above y0: {num_events}")
    print(f"Flood-event rate, nu: {nu:.6f} per year")
    print(f"Exponential exceedance scale: {beta_exp:.6f} m")

    # ----------------------------------------------------------------------
    # 2. Scour-demand equation
    # ----------------------------------------------------------------------

    def D_T(y_SP):
        """Scour demand for a given water level."""
        if y_SP <= 2.6 * Wp:
            f_y_local = 0.78 * (y_SP / Wp) ** 0.255
        else:
            f_y_local = 1.0

        return (
            1.5 * Wp * f_PS * f_PA * f_y_local * f_d
        ) * bias

    # ----------------------------------------------------------------------
    # 3. Generate conditional single-event flood and scour-demand samples
    # ----------------------------------------------------------------------
    # Flood levels are sampled conditional on Y > y0. The same sampled
    # flood event is used to retain the association between flood level
    # and scour demand when calculating failure and monitoring event rates.
    # ----------------------------------------------------------------------

    y_samples_single = (
        y0 + rng.exponential(scale=beta_exp, size=n_samples)
    )

    demand_medians = np.array([D_T(y) for y in y_samples_single])

    # Multiplicative model error. Negative demand values are truncated at 0.
    demand_errors = rng.normal(
        loc=0.0,
        scale=sigma_DT_error,
        size=n_samples
    )

    dt_single = np.maximum(
        demand_medians * (1.0 + demand_errors),
        0.0
    )

    # ----------------------------------------------------------------------
    # 4. Empirical conditional event rates for any fixed total capacity
    # ----------------------------------------------------------------------
    # For a fixed D_Tu, estimate:
    #   Pf       = P(D_T > D_Tu | Y > y0)
    #   P_NF     = P(D_T > D_Tu, y0 < Y < y_bar | Y > y0)
    #   P_CB     = P(D_T <= D_Tu, Y >= y_bar | Y > y0)
    #
    # The annual rates are nu multiplied by these probabilities.
    # D_Tu is fixed for an individual bridge; it is not resampled at
    # each flood event.
    # ----------------------------------------------------------------------

    mask_below_closure = y_samples_single < y200
    mask_above_closure = ~mask_below_closure

    sorted_demand_all = np.sort(dt_single)
    sorted_demand_below = np.sort(dt_single[mask_below_closure])
    sorted_demand_above = np.sort(dt_single[mask_above_closure])

    n_below = len(sorted_demand_below)
    n_above = len(sorted_demand_above)

    def event_rates(D_Tu):
        """
        Conditional annual failure, closure-without-failure and
        failure-below-closure-threshold rates for fixed capacity D_Tu.
        Accepts a scalar or an array.
        """
        D_Tu = np.asarray(D_Tu)

        # Failure: scour demand exceeds capacity
        n_failure = (
            n_samples
            - np.searchsorted(sorted_demand_all, D_Tu, side="right")
        )
        Pf = n_failure / n_samples

        # False negative: failure occurs while Y is below closure threshold
        if n_below > 0:
            n_failure_below = (
                n_below
                - np.searchsorted(
                    sorted_demand_below, D_Tu, side="right"
                )
            )
        else:
            n_failure_below = np.zeros_like(D_Tu, dtype=float)

        P_NF_event = n_failure_below / n_samples

        # Closure without failure: Y >= y_bar and D_T <= D_Tu
        if n_above > 0:
            n_closure_without_failure = np.searchsorted(
                sorted_demand_above, D_Tu, side="right"
            )
        else:
            n_closure_without_failure = np.zeros_like(
                D_Tu, dtype=float
            )

        P_CB_event = n_closure_without_failure / n_samples

        lambda_F = nu * Pf
        lambda_NF = nu * P_NF_event
        lambda_C = nu * P_CB_event

        return lambda_F, lambda_C, lambda_NF, Pf

    # ----------------------------------------------------------------------
    # 5. Define the two persistent capacity distributions
    # ----------------------------------------------------------------------

    median_DR = float(mu)

    if median_DR <= 0 or sigma < 0:
        raise ValueError("mu must be positive and sigma must be non-negative.")

    # Convert the original-scale standard deviation to the lognormal
    # logarithmic standard deviation, treating mu as the MEDIAN.
    # For a lognormal variable with median m and standard deviation s:
    # (s/m)^2 = exp(2*v) - exp(v), where v = sigma_ln**2.
    cv2_DR = (sigma / median_DR) ** 2
    exp_v = (1.0 + np.sqrt(1.0 + 4.0 * cv2_DR)) / 2.0
    sigma_ln_DR = np.sqrt(np.log(exp_v))

    if DFmedian <= 0 or sigma_ln_DF < 0:
        raise ValueError(
            "DFmedian must be positive and sigma_ln_DF non-negative."
        )

    # D_F and D_Ru are independent and time-invariant for each bridge.
    DF_list = rng.lognormal(
        mean=np.log(DFmedian),
        sigma=sigma_ln_DF,
        size=n_foundation_samples
    )

    DR_samples = rng.lognormal(
        mean=np.log(median_DR),
        sigma=sigma_ln_DR,
        size=n_relative_capacity_samples
    )

    # ----------------------------------------------------------------------
    # 6. Prior marginal capacity distribution and prior single-event Pf
    # ----------------------------------------------------------------------
    # Product of independent lognormal variables:
    # ln(D_Tu) = ln(D_F) + ln(D_Ru)
    # ----------------------------------------------------------------------

    sigma_ln_DT_prior = np.sqrt(
        sigma_ln_DR**2 + sigma_ln_DF**2
    )
    scale_DT_prior = DFmedian * median_DR

    dt_vals = np.linspace(dt_range[0], dt_range[1], 300)

    pdf_prior = lognorm.pdf(
        dt_vals,
        s=sigma_ln_DT_prior,
        scale=scale_DT_prior
    )

    # Empirical single-event demand CCDF
    sorted_demand = sorted_demand_all
    demand_ccdf = (
        n_samples
        - np.searchsorted(sorted_demand, dt_vals, side="right")
    ) / n_samples

    # Marginal prior single-event probability of failure:
    # E_DF,DR[P(D_T > D_F * D_Ru | event)]
    # Use independent prior capacity samples.
    DR_prior_for_pf = rng.lognormal(
        mean=np.log(median_DR),
        sigma=sigma_ln_DR,
        size=n_foundation_samples
    )
    DT_prior_for_pf = DF_list * DR_prior_for_pf

    _, _, _, Pf_prior_samples = event_rates(DT_prior_for_pf)
    Pf_prior = float(np.mean(Pf_prior_samples))

    # ----------------------------------------------------------------------
    # 7. Conditional costs for each sampled foundation depth
    # ----------------------------------------------------------------------
    # For each fixed D_F, integrate/marginalise over D_Ru.
    # D_Ru is persistent for each hypothetical bridge, so each sampled
    # value defines a fixed D_Tu over the bridge lifetime.
    # ----------------------------------------------------------------------

    PC_DN_DF = np.empty(n_foundation_samples)
    PC_M_DF = np.empty(n_foundation_samples)
    PC_RR_DF = np.full(n_foundation_samples, RR())

    P_fail_post = np.empty(n_foundation_samples)

    for i, DF in enumerate(DF_list):

        # Inner samples of persistent relative scour capacity
        DT_u = DF * DR_samples

        lambda_F, lambda_C, lambda_NF, Pf_conditional = event_rates(
            DT_u
        )

        # Conditional costs for each fixed D_Tu, then marginalise over DR
        cost_DN_DR = DN(lambda_F)
        cost_M_DR = PVCM(lambda_F, lambda_C, lambda_NF)
        cost_RR_DR = np.full(n_relative_capacity_samples, RR())

        PC_DN_DF[i] = np.mean(cost_DN_DR)
        PC_M_DF[i] = np.mean(cost_M_DR)
        PC_RR_DF[i] = np.mean(cost_RR_DR)

        # Single-event posterior probability, marginalised over D_Ru
        P_fail_post[i] = np.mean(Pf_conditional)

    # ----------------------------------------------------------------------
    # 8. Prior expected costs
    # ----------------------------------------------------------------------
    # Average over D_F after averaging over D_Ru for each D_F.
    # A single management action is selected before either quantity
    # is observed.
    # ----------------------------------------------------------------------

    EC_DN_prior = float(np.mean(PC_DN_DF))
    EC_M_prior = float(np.mean(PC_M_DF))
    EC_RR_prior = float(np.mean(PC_RR_DF))

    EC_prior = min(
        EC_DN_prior,
        EC_M_prior,
        EC_RR_prior
    )

    # ----------------------------------------------------------------------
    # 9. Pre-posterior expected cost
    # ----------------------------------------------------------------------
    # For each possible D_F, choose the optimal action after marginalising
    # over the still-uncertain D_Ru. Then average the minimum costs over D_F.
    # ----------------------------------------------------------------------

    all_costs_by_DF = np.column_stack([
        PC_DN_DF,
        PC_M_DF,
        PC_RR_DF
    ])

    MinUt = np.min(all_costs_by_DF, axis=1)
    EC_pp = float(np.mean(MinUt))

    optimal_actions = np.argmin(all_costs_by_DF, axis=1)

    no_dn = int(np.sum(optimal_actions == 0))
    no_m = int(np.sum(optimal_actions == 1))
    no_rr = int(np.sum(optimal_actions == 2))

    E_Pf_post = float(np.mean(P_fail_post))

    # ----------------------------------------------------------------------
    # 10. Posterior costs for a specified known foundation depth
    # ----------------------------------------------------------------------
    # D_F is fixed at DF_known; D_Ru remains uncertain and is marginalised.
    # ----------------------------------------------------------------------

    DT_u_known = DF_known * DR_samples

    lambda_F_known, lambda_C_known, lambda_NF_known, Pf_known_samples = (
        event_rates(DT_u_known)
    )

    PC_DN_known = float(np.mean(DN(lambda_F_known)))
    PC_M_known = float(np.mean(
        PVCM(lambda_F_known, lambda_C_known, lambda_NF_known)
    ))
    PC_RR_known = float(RR())

    # Capacity distribution conditional on known foundation depth
    scale_DT_known = DF_known * median_DR

    pdf_post_known_DF = lognorm.pdf(
        dt_vals,
        s=sigma_ln_DR,
        scale=scale_DT_known
    )

    Pf_post_known_DF = float(np.mean(Pf_known_samples))

    # ----------------------------------------------------------------------
    # 11. Plot prior and posterior capacity distributions against demand CCDF
    # ----------------------------------------------------------------------

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5), sharey=True
    )

    axes[0].plot(
        dt_vals, pdf_prior,
        label="Prior capacity PDF"
    )
    axes[0].plot(
        dt_vals, demand_ccdf,
        label="Single-event demand CCDF"
    )
    axes[0].set_title(f"PRIOR | Pf = {Pf_prior:.2e}")
    axes[0].set_xlabel(r"$D_T$ (m)")
    axes[0].set_ylabel("Probability / density")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(
        dt_vals, pdf_post_known_DF,
        label="Posterior capacity PDF"
    )
    axes[1].plot(
        dt_vals, demand_ccdf,
        label="Single-event demand CCDF"
    )
    axes[1].set_title(
        f"POSTERIOR | D_F = {DF_known:.2f} m | "
        f"Pf = {Pf_post_known_DF:.2e}"
    )
    axes[1].set_xlabel(r"$D_T$ (m)")
    axes[1].grid(True)
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    # ----------------------------------------------------------------------
    # 12. Print cost results and return outputs
    # ----------------------------------------------------------------------

    print("\nNormalised prior expected costs:")
    print(f"Do-nothing: {EC_DN_prior:.6f}")
    print(f"Monitoring: {EC_M_prior:.6f}")
    print(f"Riprap:     {EC_RR_prior:.6f}")
    print(f"Prior minimum expected cost: {EC_prior:.6f}")

    print("\nPre-posterior expected cost:")
    print(f"EC_pp: {EC_pp:.6f}")

    print("\nValue of Information:")
    print(f"VoI (normalised): {EC_prior - EC_pp:.6f}")
    print(f"VoI (£):          {(EC_prior - EC_pp) * C_RB:,.2f}")

    print("\nOptimal pre-posterior actions:")
    print(f"Do-nothing: {no_dn}")
    print(f"Monitoring: {no_m}")
    print(f"Riprap:     {no_rr}")

    results = {
        "Pf_prior": Pf_prior,
        "EC_DN_prior": EC_DN_prior,
        "EC_M": EC_M_prior,
        "EC_RR_prior": EC_RR_prior,
        "EC_prior": EC_prior,
        "Expected_Pf_Post": E_Pf_post,
        "EC_pp": EC_pp,
        "Number of optimal DN": no_dn,
        "Number of optimal M": no_m,
        "Number of optimal RR": no_rr,
        "VoI": EC_prior - EC_pp,
        "VoI £": (EC_prior - EC_pp) * C_RB,
        "Posterior_DN_known_DF": PC_DN_known,
        "Posterior_M_known_DF": PC_M_known,
        "Posterior_RR_known_DF": PC_RR_known,
        "Posterior_Pf_known_DF": Pf_post_known_DF,
        "nu": nu,
        "beta_exp": beta_exp,
    }
    
    ctx = dict(
    nu=nu,
    y_samples=y_samples_single,
    dt_samples=dt_single,
    DR_samples=DR_samples,
    )



    return (
        results,
        Pf_prior,
        E_Pf_post,
        P_fail_post,
        DF_list,
        ctx
    )

from scipy.stats import lognorm
import numpy as np
import matplotlib.pyplot as plt

# ==========================================================================
# Decision plots
# ==========================================================================

def _make_event_rates(ctx, y_bar):
    """Same logic as event_rates() inside run_DT_failure_model, for any y_bar."""
    nu = ctx["nu"]
    y = ctx["y_samples"]
    d = ctx["dt_samples"]
    n = len(d)

    s_all = np.sort(d)
    s_below = np.sort(d[y < y_bar])
    s_above = np.sort(d[y >= y_bar])

    def event_rates(D_Tu):
        D_Tu = np.asarray(D_Tu)
        Pf = (n - np.searchsorted(s_all, D_Tu, side="right")) / n
        P_NF = (len(s_below) - np.searchsorted(s_below, D_Tu, side="right")) / n
        P_CB = np.searchsorted(s_above, D_Tu, side="right") / n
        return nu * Pf, nu * P_CB, nu * P_NF      # lambda_F, lambda_C, lambda_NF

    return event_rates




def decision_curves(ctx, y_bar, DF_grid):
    """
    Expected costs vs lambda_F for a grid of KNOWN D_F, marginalised over D_Ru.
    lambda_F is E[lambda_F | D_F] (mean over D_Ru).
    """
    event_rates = _make_event_rates(ctx, y_bar)
    DR = ctx["DR_samples"]

    lam, cDN, cM, cRR = [], [], [], []
    for DF in DF_grid:
        lF, lC, lNF = event_rates(DF * DR)
        lam.append(np.mean(lF))
        cDN.append(np.mean(DN(lF)))
        cM.append(np.mean(PVCM(lF, lC, lNF)))
        cRR.append(RR())

    lam, cDN, cM, cRR = map(np.array, (lam, cDN, cM, cRR))
    keep = lam > 0                                  # log axis needs lambda > 0
    o = np.argsort(lam[keep])
    DFg = np.asarray(DF_grid)[keep][o]
    return dict(lam=lam[keep][o], DF=DFg,
                DN=cDN[keep][o], M=cM[keep][o], RR=cRR[keep][o])

from matplotlib.ticker import NullLocator
from matplotlib.ticker import NullLocator

def plot_decision(ctx, y_bars=(2.81, 1.5), DF_grid=np.linspace(0.05, 2.5, 500),
                  xlim=(1e-5, 5), DF_ticks=(0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4),
                  tol=1e-3, ymin=10**-3.5):
    
        
    fig, axes = plt.subplots(1, len(y_bars), figsize=(7 * len(y_bars), 5), sharey=True)
    axes = np.atleast_1d(axes)
    keys = ["DN", "M", "RR"]
    cols = {"DN": "tab:blue", "M": "orange", "RR": "red"}
    names = {"DN": "Do Nothing", "M": "Monitoring", "RR": "Riprap"}
    pair_col = {("DN", "M"): "blue", ("M", "RR"): "darkred", ("DN", "RR"): "k"}

    for ax, yb, lab in zip(axes, y_bars, "abcdef"):
        c = decision_curves(ctx, yb, DF_grid)
        lam = c["lam"]
        stack = np.vstack([c[k] for k in keys])
        opt = stack.min(axis=0)

        # Monitoring only counts as optimal if it beats the others by a
        # small relative margin (avoids noise flips where curves coincide)
        adj = stack.copy()
        adj[1] *= (1 + tol)
        best = np.array(keys)[adj.argmin(axis=0)]

        for k in keys:
            ax.plot(lam, c[k], color=cols[k], label=names[k], lw=2)

        ymin = 10 ** np.floor(np.log10(opt.min() / 2))
        for k in keys:
            ax.fill_between(lam, ymin, opt, where=(best == k), color=cols[k],
                            alpha=0.3, interpolate=True, lw=0)

        # Indifference points: only where the optimal action changes
        for i in np.where(best[:-1] != best[1:])[0]:
            a, b = best[i], best[i + 1]
            d0 = c[a][i] - c[b][i]
            d1 = c[a][i + 1] - c[b][i + 1]
            t = d0 / (d0 - d1) if d0 != d1 else 0.5
            t = np.clip(t, 0, 1)
            xi = np.exp(np.log(lam[i]) + t * (np.log(lam[i + 1]) - np.log(lam[i])))
            pair = tuple(sorted((a, b), key=keys.index))
            ax.axvline(xi, color=pair_col[pair], ls="--", lw=1.4,
                       label=rf"$\lambda^*_{{{pair[0]}-{pair[1]}}}$")

        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(*xlim); ax.set_ylim(bottom=ymin)
        ax.set_xlabel(r"$\lambda_F$"); ax.grid(True, alpha=0.3)

        # Top axis: linear D_F labels placed at the matching lambda_F positions
        DFv = c["DF"]                       # decreasing as lambda_F increases
        logl = np.log(lam)
        ticks = [d for d in DF_ticks if DFv.min() <= d <= DFv.max()]
        pos = np.exp(np.interp(ticks, DFv[::-1], logl[::-1]))
        top = ax.twiny()
        top.set_xscale("log")
        top.set_xlim(*xlim)
        top.xaxis.set_minor_locator(NullLocator())
        top.set_xticks(pos)
        top.set_xticklabels([f"{d:.1f}" for d in ticks])
        top.set_xlabel(r"Foundation depth, $D_F$ (m)")
        ax.set_title(f"({lab}) $\\bar y$ = {yb} m", y=1.22)

        h, l = ax.get_legend_handles_labels()
        u = dict(zip(l, h))
        ax.legend(u.values(), u.keys(), loc="lower right")

    axes[0].set_ylabel("Expected present cost")
    plt.tight_layout()
    return fig
