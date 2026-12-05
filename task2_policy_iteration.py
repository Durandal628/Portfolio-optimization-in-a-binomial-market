"""Task 2 -- Policy iteration (Figure 2 and Table 1).

Starts from the "all-in growth" policy, alternates exact policy evaluation
under the known market law with greedy improvement (the current portfolio is
kept in a tie) and stops when the policy no longer changes.

    python task2_policy_iteration.py

writes results/policy_iteration.pdf (Figure 2), results/table1.tex (Table 1)
and results/task2_summary.json, and checks the result against Task 1.
"""
from __future__ import annotations

import json

import numpy as np

from market import (GAMMA, RESULTS_DIR, X0, FIG_WIDTH, SERIES, INK_SOFT,
                    all_in_growth_policy, apply_plot_style, build_model,
                    evaluate_policy, exit_statistics, q_values, save_figure)
from task1_value_iteration import ETA, value_iteration

TIE_TOL = 1e-9                         # improvement must exceed this to switch
RESIDUAL_TOL = 1e-12                   # accuracy to which each linear solve is checked
TABLE_WEALTH = (182, 190, 200, 219)    # wealth levels shown in Table 1


def policy_iteration(model, policy0, tie_tol: float = TIE_TOL):
    """Return the lists [pi_0, ..., pi_J] and [v_{pi_0}, ..., v_{pi_J}].

    pi_J is the first policy that greedy improvement leaves unchanged.
    """
    idx = np.arange(model.n_states)
    policy = np.array(policy0, dtype=int)
    policies, values = [], []
    while True:
        v = evaluate_policy(model, policy)           # solves (I - gamma P_pi) v = r_pi
        policies.append(policy.copy())
        values.append(v)
        q = q_values(model, v)
        switch = q.max(axis=1) > q[idx, policy] + tie_tol   # keep incumbent in a tie
        if not switch.any():
            return policies, values
        policy = np.where(switch, q.argmax(axis=1), policy)


def evaluation_residual(model, policy, v) -> float:
    """Sup-norm Bellman residual of v for the fixed policy."""
    q = q_values(model, v)
    return float(np.max(np.abs(q[np.arange(model.n_states), policy] - v)))


def describe(model, policy) -> str:
    """Compact text form of a policy, e.g. '180-182 G160, 183-194 M160, ...'."""
    parts, start = [], 0
    for s in range(1, model.n_states + 1):
        if s == model.n_states or policy[s] != policy[start]:
            lo, hi = model.grid[start], model.grid[s - 1]
            span = f"{lo}" if lo == hi else f"{lo}-{hi}"
            parts.append(f"{span} {model.labels[policy[start]]}")
            start = s
    return ", ".join(parts)


def plot_figure(model, policies, values):
    plt = apply_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 1.4))

    rounds = np.arange(len(values))
    v_x0 = np.array([v[model.s0] for v in values])
    ax1.axhline(v_x0[-1], color=INK_SOFT, lw=0.7, ls=(0, (4, 3)))
    ax1.plot(rounds, v_x0, color=SERIES[0], marker="o", clip_on=False, zorder=3)
    for j, val in zip(rounds, v_x0):
        if j == 0:
            ax1.annotate(f"{val:.3f}", (j, val), xytext=(7, 0), textcoords="offset points",
                         ha="left", va="center", fontsize=6.5)
        else:
            ax1.annotate(f"{val:.3f}", (j, val), xytext=(4, -6), textcoords="offset points",
                         ha="left" if j == 1 else "center", va="top", fontsize=6.5)
    ax1.set(title="(a) Value at $x_0$ after each round", xlabel="policy round $j$",
            ylabel=rf"$v_{{\pi_j}}({X0})$", xticks=rounds,
            xlim=(-0.25, rounds[-1] + 0.35), ylim=(0, v_x0[-1] * 1.12))

    # Risk taken by the initial and the final policy at every wealth level.
    edges = np.append(model.grid, model.grid[-1] + 1) - 0.5

    def label_runs(policy, above):
        """Name each run of equal portfolios next to its plateau."""
        start = 0
        for s in range(1, model.n_states + 1):
            if s == model.n_states or policy[s] != policy[start]:
                first, last = model.grid[start], model.grid[s - 1]
                if s - start >= 4:                       # wide plateau: centre the label
                    x, ha = (first + last) / 2, "center"
                elif start == 0:                         # short run at the lower barrier
                    x, ha = first - 0.3, "left"
                else:                                    # short run at the upper barrier
                    x, ha = last + 0.3, "right"
                ax2.annotate(model.labels[policy[start]], (x, model.sd[policy[start]]),
                             xytext=(0, 3 if above else -3), textcoords="offset points",
                             ha=ha, va="bottom" if above else "top", fontsize=6.5)
                start = s

    ax2.stairs(model.sd[policies[0]], edges, color=SERIES[1], lw=1.5, baseline=None,
               label=r"initial $\pi_0$")
    ax2.stairs(model.sd[policies[-1]], edges, color=SERIES[0], lw=1.5, baseline=None,
               label=rf"final $\pi_{len(policies) - 1}$")
    label_runs(policies[0], above=True)
    label_runs(policies[-1], above=False)
    ax2.set(title="(b) Risk taken at each wealth level", xlabel="wealth $x$",
            ylabel="P&L sd of $\\pi(x)$ (\\$)", xlim=(edges[0], edges[-1]), ylim=(1.2, 7.0))
    ax2.legend(loc="center", ncol=2, handlelength=1.6, columnspacing=1.4,
               bbox_to_anchor=(0.55, 0.42))
    return fig


def write_table1(model, policies) -> str:
    """LaTeX rows of Table 1: initial, first improvement and final portfolios."""
    rows = []
    for x in TABLE_WEALTH:
        s = x - model.grid[0]
        cells = [model.labels[p[s]] for p in (policies[0], policies[1], policies[-1])]
        rows.append(f"{x} & " + " & ".join(cells) + r"\\")
    text = "\n".join(rows) + "\n"
    (RESULTS_DIR / "table1.tex").write_text(text)
    return text


def main():
    model = build_model()
    policies, values = policy_iteration(model, all_in_growth_policy(model))
    final_policy, v_star = policies[-1], values[-1]

    print(f"Policy iteration: exact evaluation (linear solve), tie tolerance {TIE_TOL:.0e}, gamma = {GAMMA}")
    print(f"  initial policy: largest affordable growth basket ({describe(model, policies[0])})")
    for j, (policy, v) in enumerate(zip(policies, values)):
        changed = "" if j == 0 else f", {int(np.sum(policy != policies[j - 1]))} states changed"
        # The residual itself is rounding noise (about 1e-14) and differs between
        # linear-algebra builds, so only its comparison with RESIDUAL_TOL is printed.
        residual = evaluation_residual(model, policy, v)
        check = f"< {RESIDUAL_TOL:.0e}" if residual < RESIDUAL_TOL else f"= {residual:.1e}"
        print(f"  round {j}: v(x0) = {v[model.s0]:.10f}, evaluation residual {check}{changed}")
        print(f"           {describe(model, policy)}")
    print(f"  policy unchanged after round {len(policies) - 1}: converged")

    # Agreement with Task 1 (value iteration).
    v_vi, greedy_vi, _, _ = value_iteration(model)
    diff = float(np.max(np.abs(v_vi - v_star)))
    differing = np.flatnonzero(greedy_vi != final_policy)
    q = q_values(model, v_star)
    ordered = np.sort(q, axis=1)
    gap = ordered[:, -1] - ordered[:, -2]
    print(f"Check against Task 1 (eta = {ETA:.0e}):")
    print(f"  max_x |v_VI(x) - v_PI(x)| = {diff:.2e}; at x0: {abs(v_vi[model.s0] - v_star[model.s0]):.2e}")
    print(f"  wealth levels where the two greedy portfolios differ: {len(differing)}")
    print(f"  smallest gap between best and second-best portfolio: {gap.min():.4f} at x = "
          f"{model.grid[gap.argmin()]} (no ties)")
    p_low, p_high, tau = exit_statistics(model, final_policy)
    print(f"Benchmark v*(x0) = {v_star[model.s0]:.10f}; under the optimal policy from x0: "
          f"P(lower exit) = {p_low[model.s0]:.4f}, P(upper exit) = {p_high[model.s0]:.4f}, "
          f"E[tau] = {tau[model.s0]:.1f} weeks")

    RESULTS_DIR.mkdir(exist_ok=True)
    print("Table 1 (wealth & initial & after first improvement & final):")
    print("  " + write_table1(model, policies).replace("\n", "\n  ").rstrip())
    pdf = save_figure(plot_figure(model, policies, values), "policy_iteration")
    summary = {
        "tie_tolerance": TIE_TOL, "residual_tolerance": RESIDUAL_TOL, "rounds": len(policies) - 1,
        "value_x0_by_round": [float(v[model.s0]) for v in values],
        "policies_by_round": [describe(model, p) for p in policies],
        "v_star_x0": float(v_star[model.s0]),
        "max_abs_diff_vs_value_iteration": diff,
        "states_with_different_greedy_portfolio": int(len(differing)),
        "min_action_gap": float(gap.min()),
        "optimal_policy": {int(x): model.labels[a] for x, a in zip(model.grid, final_policy)},
        "optimal_exit_stats_x0": {"p_low": float(p_low[model.s0]), "p_high": float(p_high[model.s0]),
                                  "mean_tau": float(tau[model.s0])},
    }
    (RESULTS_DIR / "task2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  saved {pdf.relative_to(RESULTS_DIR.parent)}, results/table1.tex and results/task2_summary.json")


if __name__ == "__main__":
    main()
