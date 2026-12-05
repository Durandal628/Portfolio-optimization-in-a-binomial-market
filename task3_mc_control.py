"""Task 3 -- First-visit Monte Carlo control (Figure 3 and Table 2).

Three policies are trained from sampled weekly returns only:

* exploring starts (Sutton & Barto, Sec. 5.3), and
* on-policy epsilon-greedy control for two fixed epsilon (Sec. 5.4).

The known market law is used only to score the frozen policies at the
checkpoints (exact policy evaluation) and to compute the benchmark v*.

    python task3_mc_control.py            # three training runs in parallel
    python task3_mc_control.py --jobs 1   # same results, one run at a time

writes results/exploration_sensitivity.pdf (Figure 3), results/table2.tex
(Table 2) and results/task3_summary.json.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from math import exp

import numpy as np

from market import (ALPHA, GAMMA, H, L, RESULTS_DIR, UNIT, X0, FIG_WIDTH, SERIES,
                    INK_SOFT, all_in_growth_policy, apply_plot_style, build_model,
                    epsilon_soft, evaluate_policy, exit_statistics, make_rng, q_values,
                    sample_outcomes, save_figure, uniform01, uniform_index)
from task2_policy_iteration import TIE_TOL, describe, policy_iteration

# ---- experiment settings ---------------------------------------------------
EPSILONS = (0.05, 0.20)                 # the two fixed exploration rates
N_TRAIN = 1_000_000                     # training episodes per run
CHECKPOINTS = (100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000)
TRAIN_SEEDS = {"es": 6832, EPSILONS[0]: 6833, EPSILONS[1]: 6834}
N_TEST = 100_000                        # fresh test episodes per final policy
TEST_SEEDS = {"es": 7001, "eps": 7002}
TEST_EPSILON = 0.20                     # the epsilon-greedy policy tested in Table 2
PILOT_SEED = 6800
PILOT_EPISODES = 2_000
BLOCK = 1 << 16                         # random numbers are drawn in blocks


def simulation_tables(model):
    """Plain-Python lookup tables used by the simulator (no probabilities)."""
    return {
        "gain": model.gain_units.tolist(),                     # gain[a][z] in 1e-4 $
        "feasible": [model.feasible_actions(s) for s in range(model.n_states)],
        "base": [int(x) * UNIT for x in model.grid],           # wealth in 1e-4 $
    }


def first_visit_mc_control(model, initial_policy, n_episodes, checkpoints, seed,
                           epsilon=None, improve=True):
    """First-visit Monte Carlo control with sample-mean action values.

    ``epsilon=None``  -> exploring starts: (X0, A0) is uniform on the feasible
                         pairs, afterwards the current greedy policy is followed.
    ``epsilon=e``     -> on-policy e-greedy control started at x0.

    After every episode the sample means of the visited pairs are updated with
    the discounted return that followed their first visit, and the greedy
    portfolio g_n(x) is recomputed at the visited wealth levels (ties: lowest
    menu index).  Unvisited wealth levels keep their previous portfolio.
    ``improve=False`` skips the improvement step, which turns the routine into
    first-visit Monte Carlo evaluation of the initial policy (used for checks).

    Returns (snapshots, q, counts, total_weeks); snapshots maps each checkpoint
    n to a copy of the greedy portfolios (g_n(x))_x.
    """
    tab = simulation_tables(model)
    gain, feasible, base = tab["gain"], tab["feasible"], tab["base"]
    n_s, n_a, s0 = model.n_states, model.n_actions, model.s0
    low_units, high_units = L * UNIT, H * UNIT
    rate = -ALPHA / UNIT
    gamma = GAMMA

    rng_market, rng_policy, rng_start = (make_rng(child) for child in
                                         np.random.SeedSequence(seed).spawn(3))
    q = [[0.0] * n_a for _ in range(n_s)]            # q_0 = 0
    counts = [[0] * n_a for _ in range(n_s)]
    greedy = [int(a) for a in initial_policy]

    exploring_starts = epsilon is None
    eps = 0.0 if exploring_starts else float(epsilon)
    if exploring_starts:
        pairs = [(s, a) for s in range(n_s) for a in feasible[s]]
        starts = uniform_index(rng_start, len(pairs), n_episodes).tolist()

    checkpoint_set = set(checkpoints)
    snapshots = {}
    z_buf, z_pos = sample_outcomes(rng_market, BLOCK).tolist(), 0
    u_buf, u_pos = uniform01(rng_policy, BLOCK).tolist(), 0
    total_weeks = 0

    for n in range(1, n_episodes + 1):
        if exploring_starts:
            s, a = pairs[starts[n - 1]]
        else:
            s, a = s0, -1
        states, actions, rewards = [], [], []
        while True:
            if a < 0:                                 # choose with the current policy
                a = greedy[s]
                if eps > 0.0:
                    if u_pos == BLOCK:
                        u_buf, u_pos = uniform01(rng_policy, BLOCK).tolist(), 0
                    u = u_buf[u_pos]
                    u_pos += 1
                    if u < eps:                       # explore: uniform on A(x)
                        acts = feasible[s]
                        a = acts[min(int(u / eps * len(acts)), len(acts) - 1)]
            if z_pos == BLOCK:
                z_buf, z_pos = sample_outcomes(rng_market, BLOCK).tolist(), 0
            y_units = base[s] + gain[a][z_buf[z_pos]]  # Y = x + a.Z, sampled Z
            z_pos += 1
            states.append(s)
            actions.append(a)
            rewards.append(1.0 - exp(rate * y_units))  # U(Y), also on the exit week
            if y_units < low_units or y_units >= high_units:
                break
            s = y_units // UNIT - L                    # projection onto the grid
            a = -1
        total_weeks += len(rewards)

        # Discounted returns; walking backwards, the last value written for a
        # pair is the return that followed its FIRST visit.
        g = 0.0
        first_return = {}
        for t in range(len(rewards) - 1, -1, -1):
            g = rewards[t] + gamma * g
            first_return[states[t] * n_a + actions[t]] = g
        for key, g in first_return.items():
            s, a = divmod(key, n_a)
            c = counts[s][a] + 1
            counts[s][a] = c
            q[s][a] += (g - q[s][a]) / c
        for s in set(states) if improve else ():       # greedy improvement
            row, best, best_q = q[s], -1, -1.0
            for a in feasible[s]:
                if row[a] > best_q:                    # strict: lowest index wins ties
                    best, best_q = a, row[a]
            greedy[s] = best

        if n in checkpoint_set:
            snapshots[n] = list(greedy)
    return snapshots, np.array(q), np.array(counts), total_weeks


def frozen_policy(model, greedy, epsilon):
    """The policy that is scored: greedy for ES, epsilon-greedy otherwise."""
    return np.array(greedy) if epsilon is None else epsilon_soft(model, greedy, epsilon)


def best_epsilon_soft_value(model, epsilon):
    """Value of the best epsilon-greedy policy (policy iteration on the greedy part)."""
    idx = np.arange(model.n_states)
    greedy = all_in_growth_policy(model)
    while True:
        v = evaluate_policy(model, epsilon_soft(model, greedy, epsilon))
        q = q_values(model, v)
        switch = q.max(axis=1) > q[idx, greedy] + TIE_TOL
        if not switch.any():
            return v, greedy
        greedy = np.where(switch, q.argmax(axis=1), greedy)


def simulate_episodes(model, greedy, epsilon, n_episodes, seed):
    """Run fresh episodes from x0; return (lower-exit flags, weeks to exit)."""
    tab = simulation_tables(model)
    gain, feasible, base = tab["gain"], tab["feasible"], tab["base"]
    low_units, high_units = L * UNIT, H * UNIT
    eps = 0.0 if epsilon is None else float(epsilon)
    rng_market, rng_policy = (make_rng(child) for child in
                              np.random.SeedSequence(seed).spawn(2))
    greedy = [int(a) for a in greedy]
    z_buf, z_pos = sample_outcomes(rng_market, BLOCK).tolist(), 0
    u_buf, u_pos = uniform01(rng_policy, BLOCK).tolist(), 0
    lower = np.zeros(n_episodes, dtype=bool)
    weeks = np.zeros(n_episodes, dtype=np.int64)
    for n in range(n_episodes):
        s, t = model.s0, 0
        while True:
            a = greedy[s]
            if eps > 0.0:
                if u_pos == BLOCK:
                    u_buf, u_pos = uniform01(rng_policy, BLOCK).tolist(), 0
                u = u_buf[u_pos]
                u_pos += 1
                if u < eps:
                    acts = feasible[s]
                    a = acts[min(int(u / eps * len(acts)), len(acts) - 1)]
            if z_pos == BLOCK:
                z_buf, z_pos = sample_outcomes(rng_market, BLOCK).tolist(), 0
            y_units = base[s] + gain[a][z_buf[z_pos]]
            z_pos += 1
            t += 1
            if y_units < low_units:
                lower[n] = True
                break
            if y_units >= high_units:
                break
            s = y_units // UNIT - L
        weeks[n] = t
    return lower, weeks


def pilot_episode_lengths(model):
    """Episode lengths that training can meet (sampled and exact)."""
    uniform = model.feasible / model.feasible.sum(axis=1, keepdims=True)
    out = {}
    for name, greedy, eps in (("initial policy", all_in_growth_policy(model), None),
                              ("uniformly random policy", all_in_growth_policy(model), 1.0)):
        _, weeks = simulate_episodes(model, greedy, eps, PILOT_EPISODES, PILOT_SEED)
        kernel = np.array(greedy) if eps is None else uniform
        out[name] = {"mean": float(weeks.mean()), "q99": float(np.quantile(weeks, 0.99)),
                     "max": int(weeks.max()),
                     "exact_mean": float(exit_statistics(model, kernel)[2][model.s0])}
    # The longest mean episode any policy can produce from x0: policy iteration
    # on the undiscounted number of weeks to exit.
    idx = np.arange(model.n_states)
    policy = all_in_growth_policy(model)
    while True:
        tau = exit_statistics(model, policy)[2]
        scores = np.where(model.feasible, 1.0 + model.P @ tau, -np.inf)
        switch = scores.max(axis=1) > scores[idx, policy] + 1e-9
        if not switch.any():
            break
        policy = np.where(switch, scores.argmax(axis=1), policy)
    out["longest possible mean"] = float(tau[model.s0])
    return out


def train(key):
    """One training run; ``key`` is "es" or an exploration rate.

    Top-level so that it can run in a worker process.  Every run builds its
    own model and random streams, so results do not depend on ``--jobs``.
    """
    model = build_model()
    epsilon = None if key == "es" else key
    t0 = time.time()
    snapshots, _, counts, weeks = first_visit_mc_control(
        model, all_in_growth_policy(model), N_TRAIN, CHECKPOINTS, TRAIN_SEEDS[key],
        epsilon=epsilon)
    return key, snapshots, counts, weeks, time.time() - t0


def train_all(jobs):
    keys = ["es", *EPSILONS]
    if jobs > 1:
        try:
            with ProcessPoolExecutor(max_workers=min(jobs, len(keys))) as pool:
                return list(pool.map(train, keys))
        except Exception as err:        # no working multiprocessing on this platform
            print(f"parallel training failed ({err!r}); running one run at a time")
    return [train(key) for key in keys]


def run_name(key, latex=False):
    if key == "es":
        return "exploring starts"
    return (f"$\\varepsilon$-greedy, $\\varepsilon$ = {key:.2f}" if latex
            else f"eps-greedy, eps = {key:.2f}")


def plot_figure(gaps, floors):
    plt = apply_plot_style()
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 1.6))
    markers = {"es": "o", EPSILONS[0]: "s", EPSILONS[1]: "^"}
    colors = {"es": SERIES[0], EPSILONS[0]: SERIES[1], EPSILONS[1]: SERIES[2]}
    x_min, x_max = min(CHECKPOINTS) * 0.75, max(CHECKPOINTS)
    for eps, floor in floors.items():       # smallest gap an eps-greedy policy can have
        ax.plot([x_min, x_max], [floor, floor], color=colors[eps], lw=0.8,
                ls=(0, (4, 3)), zorder=1)
    for key, gap in gaps.items():
        n = sorted(gap)
        ax.loglog(n, [gap[i] for i in n], color=colors[key], marker=markers[key],
                  label=run_name(key, latex=True), zorder=3)
        ax.annotate(f"{gap[n[-1]]:.2f}", (n[-1], gap[n[-1]]), xytext=(6, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=6.5)
    ax.plot([], [], color=INK_SOFT, lw=0.8, ls=(0, (4, 3)),
            label=r"floor: best $\varepsilon$-greedy policy")
    ticks = [0.5, 1, 2, 5, 10, 20]
    ax.set(xlabel="training episodes $n$", ylabel=rf"$v^*({X0}) - v_{{\pi_n}}({X0})$",
           xlim=(x_min, x_max * 2.4), ylim=(0.3, 25), yticks=ticks,
           yticklabels=[f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.legend(loc="lower left", ncol=2, handlelength=2.6, columnspacing=1.4)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", type=int, default=3,
                        help="training runs executed in parallel (default 3; results are identical for any value)")
    args = parser.parse_args()

    t_start = time.time()
    model = build_model()
    s0 = model.s0
    initial = all_in_growth_policy(model)

    # Benchmark from Task 2 (known law).
    policies, values = policy_iteration(model, initial)
    v_star = float(values[-1][s0])
    optimal = policies[-1]
    print(f"Benchmark from policy iteration: v*(x0 = {X0}) = {v_star:.6f}")
    print(f"Initial policy (all runs): largest affordable growth basket, "
          f"v(x0) = {values[0][s0]:.4f}, gap = {v_star - values[0][s0]:.4f}")

    pilot = pilot_episode_lengths(model)
    print(f"Pilot ({PILOT_EPISODES} episodes from x0, seed {PILOT_SEED}):")
    for name in ("initial policy", "uniformly random policy"):
        p = pilot[name]
        print(f"  {name}: mean {p['mean']:.1f} weeks (exact {p['exact_mean']:.1f}), "
              f"99% quantile {p['q99']:.0f}, max {p['max']}")
    print(f"  longest possible mean episode from x0 over all policies: "
          f"{pilot['longest possible mean']:.1f} weeks")

    floors = {}
    for eps in EPSILONS:
        v_eps, _ = best_epsilon_soft_value(model, eps)
        floors[eps] = v_star - float(v_eps[s0])
        print(f"Best eps-greedy policy, eps = {eps:.2f}: value {v_eps[s0]:.6f}, gap floor {floors[eps]:.6f}")

    # Training (sampled returns only).
    print(f"Training 3 runs of {N_TRAIN} episodes each (jobs = {args.jobs}) ...", flush=True)
    gaps, greedy_gaps, greedy_x0, final, summary_runs = {}, {}, {}, {}, {}
    for key, snapshots, counts, weeks, seconds in train_all(args.jobs):
        eps = None if key == "es" else key
        gaps[key] = {n: v_star - float(evaluate_policy(model, frozen_policy(model, g, eps))[s0])
                     for n, g in snapshots.items()}
        greedy_gaps[key] = {n: v_star - float(evaluate_policy(model, np.array(g))[s0])
                            for n, g in snapshots.items()}
        greedy_x0[key] = {n: model.labels[g[s0]] for n, g in snapshots.items()}
        final[key] = snapshots[N_TRAIN]
        agree = int(np.sum(np.array(final[key]) == optimal))
        print(f"{run_name(key)} (seed {TRAIN_SEEDS[key]}): {weeks} simulated weeks, "
              f"{weeks / N_TRAIN:.1f} per episode, {seconds:.0f} s")
        for n in CHECKPOINTS:
            extra = "" if eps is None else f" (greedy part alone: {greedy_gaps[key][n]:.4f})"
            print(f"  n = {n:>7d}: gap = {gaps[key][n]:.4f}{extra}, g_n(x0) = {greedy_x0[key][n]}")
        print(f"  final greedy portfolios: {describe(model, final[key])}")
        print(f"  agreement with the optimal policy: {agree}/{model.n_states} wealth levels; "
              f"unvisited feasible pairs: {int(np.sum((counts == 0) & model.feasible))}")
        summary_runs[str(key)] = {
            "seed": TRAIN_SEEDS[key], "training_weeks": weeks,
            "gap_by_checkpoint": {str(n): gaps[key][n] for n in CHECKPOINTS},
            "greedy_part_gap_by_checkpoint": {str(n): greedy_gaps[key][n] for n in CHECKPOINTS},
            "greedy_x0_by_checkpoint": {str(n): greedy_x0[key][n] for n in CHECKPOINTS},
            "final_greedy_policy": describe(model, final[key]),
            "states_agreeing_with_optimal": agree,
        }

    # Table 2: fresh test episodes for the two final policies.
    print(f"Table 2: {N_TEST} fresh episodes from x0 per final policy")
    rows, table = [], {}
    for name, key, eps, seed in (("Greedy after exploring starts", "es", None, TEST_SEEDS["es"]),
                                 (f"$\\varepsilon$-greedy ($\\varepsilon={TEST_EPSILON:.2f}$)",
                                  TEST_EPSILON, TEST_EPSILON, TEST_SEEDS["eps"])):
        lower, weeks = simulate_episodes(model, final[key], eps, N_TEST, seed)
        p_low, p_high, tau = (x[s0] for x in exit_statistics(model, frozen_policy(model, final[key], eps)))
        frac_low, frac_high, mean_tau = float(lower.mean()), float(1.0 - lower.mean()), float(weeks.mean())
        se_tau = float(weeks.std(ddof=1) / np.sqrt(N_TEST))
        rows.append(f"{name} & {frac_low:.3f} & {frac_high:.3f} & {mean_tau:.1f}\\\\")
        table[str(key)] = {"seed": seed, "frac_low": frac_low, "frac_high": frac_high,
                           "mean_tau": mean_tau, "se_mean_tau": se_tau,
                           "exact": {"p_low": float(p_low), "p_high": float(p_high), "mean_tau": float(tau)}}
        plain = "greedy after exploring starts" if eps is None else f"eps-greedy (eps = {eps:.2f})"
        print(f"  {plain} (seed {seed}): lower exit {frac_low:.4f}, upper exit {frac_high:.4f}, "
              f"mean tau {mean_tau:.2f} (s.e. {se_tau:.2f}) | exact: {p_low:.4f}, {p_high:.4f}, {tau:.2f}")
    p_low, p_high, tau = (x[s0] for x in exit_statistics(model, optimal))
    print(f"  for reference, optimal policy (exact): {p_low:.4f}, {p_high:.4f}, {tau:.2f}")
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "table2.tex").write_text("\n".join(rows) + "\n")

    pdf = save_figure(plot_figure(gaps, floors), "exploration_sensitivity")
    summary = {
        "v_star_x0": v_star, "initial_gap": v_star - float(values[0][s0]),
        "epsilons": list(EPSILONS), "n_train": N_TRAIN,
        "checkpoints": list(CHECKPOINTS), "pilot": pilot,
        "gap_floor_best_eps_greedy": {str(e): f for e, f in floors.items()},
        "runs": summary_runs, "n_test": N_TEST, "table2": table,
        "optimal_exit_stats_x0": {"p_low": float(p_low), "p_high": float(p_high), "mean_tau": float(tau)},
    }
    (RESULTS_DIR / "task3_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"saved {pdf.relative_to(RESULTS_DIR.parent)}, results/table2.tex and "
          f"results/task3_summary.json ({time.time() - t_start:.0f} s in total)")


if __name__ == "__main__":
    main()
