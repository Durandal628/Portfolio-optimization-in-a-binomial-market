"""Task 1 -- Value iteration (Figure 1).

Synchronous sweeps v_{k+1} = B* v_k from v_0 = 0 under the known market law,
stopped when max_x |v_{k+1}(x) - v_k(x)| <= ETA.

    python task1_value_iteration.py

writes results/value_iteration.pdf (Figure 1) and results/task1_summary.json.
"""
from __future__ import annotations

import json

import numpy as np

from market import (GAMMA, RESULTS_DIR, X0, FIG_WIDTH, SERIES, INK_SOFT,
                    apply_plot_style, build_model, q_values, save_figure)

# Stopping tolerance on the sup-norm of one sweep's update.  With 1e-9 the rule
# stops at sweep 734, where the update (9.85e-10) and the one before it
# (1.013e-9) are both more than 1% away from the tolerance.  That distance is
# about a thousand times the rounding error of a sweep, so the number of sweeps
# is the same on every machine (with 1e-10 the update of sweep 816 would miss
# the tolerance by only 9e-15).
ETA = 1e-9


def value_iteration(model, eta: float = ETA, max_sweeps: int = 100_000):
    """Return (v, greedy policy, [v_k(x0)], [sup-norm update of sweep k])."""
    v = np.zeros(model.n_states)            # v_0 = 0; terminal values stay 0
    v_x0 = [v[model.s0]]
    updates = []
    for _ in range(max_sweeps):
        v_new = q_values(model, v).max(axis=1)   # every x in G from the same v_k
        updates.append(float(np.max(np.abs(v_new - v))))
        v = v_new
        v_x0.append(float(v[model.s0]))
        if updates[-1] <= eta:
            break
    else:
        raise RuntimeError("value iteration did not reach the tolerance")
    greedy = np.argmax(q_values(model, v), axis=1)   # lowest menu index in a tie
    return v, greedy, np.array(v_x0), np.array(updates)


def plot_figure(v_x0, updates, eta):
    plt = apply_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_WIDTH, 1.3))
    k = np.arange(len(v_x0))

    ax1.plot(k, v_x0, color=SERIES[0])
    ax1.axhline(v_x0[-1], color=INK_SOFT, lw=0.7, ls=(0, (4, 3)))
    ax1.annotate(f"final value {v_x0[-1]:.4f}", xy=(k[-1], v_x0[-1]),
                 xytext=(0, -3), textcoords="offset points", ha="right", va="top", fontsize=6.5)
    ax1.set(title="(a) Value at $x_0$", xlabel="sweep $k$", ylabel=f"$v_k({X0})$",
            xlim=(0, k[-1]), ylim=(0, None))

    ax2.semilogy(np.arange(1, len(updates) + 1), updates, color=SERIES[0])
    ax2.axhline(eta, color=INK_SOFT, lw=0.7, ls=(0, (4, 3)))
    ax2.annotate(f"tolerance $\\eta$ = {eta:.0e}", xy=(0, eta), xytext=(4, 3),
                 textcoords="offset points", ha="left", va="bottom", fontsize=6.5)
    ax2.set(title="(b) Size of the sweep update", xlabel="sweep $k$",
            ylabel=r"$\max_x\,|v_k(x)-v_{k-1}(x)|$", xlim=(0, k[-1]))
    return fig


def main():
    model = build_model()
    v, greedy, v_x0, updates = value_iteration(model)
    sweeps = len(updates)
    label = model.labels[greedy[model.s0]]

    print(f"Value iteration: eta = {ETA:.0e}, gamma = {GAMMA}")
    print(f"  stopped after {sweeps} sweeps, last update = {updates[-1]:.2e}")
    print(f"  final value v_K(x0 = {X0}) = {v[model.s0]:.10f}")
    print(f"  greedy portfolio at x0 = {label}")
    print(f"  a-posteriori bound on max|v_K - v*|: gamma/(1-gamma)*update = {GAMMA / (1 - GAMMA) * updates[-1]:.2e}")
    print("  greedy policy (wealth range: portfolio):")
    start = 0
    for s in range(1, model.n_states + 1):
        if s == model.n_states or greedy[s] != greedy[start]:
            print(f"    {model.grid[start]}-{model.grid[s - 1]}: {model.labels[greedy[start]]}")
            start = s

    pdf = save_figure(plot_figure(v_x0, updates, ETA), "value_iteration")
    summary = {
        "eta": ETA, "sweeps": sweeps, "last_update": updates[-1],
        "value_x0": float(v[model.s0]), "greedy_portfolio_x0": label,
        "values": {int(x): float(val) for x, val in zip(model.grid, v)},
        "greedy_policy": {int(x): model.labels[a] for x, a in zip(model.grid, greedy)},
    }
    (RESULTS_DIR / "task1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  saved {pdf.relative_to(RESULTS_DIR.parent)} and results/task1_summary.json")


if __name__ == "__main__":
    main()
