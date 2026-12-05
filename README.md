# MH6832 Assignment 1 — Portfolio optimization in a binomial market

Value iteration, policy iteration and first-visit Monte Carlo control for one
finite portfolio MDP: ten independent binomial stocks, a whole-dollar wealth
grid with a lower and an upper exit, a menu of six portfolios, and cumulative
discounted CARA utility.

| File | What it is |
|---|---|
| `task1_value_iteration.py` | **Task 1** — value iteration (Figure 1) |
| `task2_policy_iteration.py` | **Task 2** — policy iteration (Figure 2, Table 1) |
| `task3_mc_control.py` | **Task 3** — first-visit Monte Carlo control with exploring starts and with two ε-greedy policies (Figure 3, Table 2) |
| `market.py` | shared by the three tasks: market, grid, menu, the exact MDP, exact policy evaluation, random-number helpers, figure style |
| `requirements.txt` | the two dependencies |
| `results/` | everything the three scripts write: the figures and tables of the report (committed, so a fresh run can be compared with it) |

## Setup

Python 3.9 or newer with NumPy and Matplotlib; nothing else is needed.

```bash
git clone https://github.com/Durandal628/Portfolio-optimization-in-a-binomial-market.git
cd Portfolio-optimization-in-a-binomial-market
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.9.6, NumPy 2.0.2 and Matplotlib 3.9.4 on macOS (Apple M1).
All commands below are run from the repository root. Use `python3` instead of
`python` if you skip the virtual environment.

## Commands

| Task | Command | Time | Writes |
|---|---|---|---|
| 1 | `python task1_value_iteration.py` | 1 s | `results/value_iteration.pdf` (Figure 1), `results/task1_summary.json` |
| 2 | `python task2_policy_iteration.py` | 1 s | `results/policy_iteration.pdf` (Figure 2), `results/table1.tex` (Table 1), `results/task2_summary.json` |
| 3 | `python task3_mc_control.py` | 2 min | `results/exploration_sensitivity.pdf` (Figure 3), `results/table2.tex` (Table 2), `results/task3_summary.json` |

The scripts are independent: any one of them can be run first. Each also saves a
`.png` copy of its figure and prints every number quoted in the report.
`python market.py` prints the design and checks the requirements of the brief.

Every run is seeded, and no stopping or switching decision sits near a
rounding threshold, so the printed numbers and the figures do not depend on the
run or on the machine (see the notes at the end). The complete expected console
output of each task is listed below; only the run times printed by Task 3 vary.

## The model (identical in all tasks)

**Market.** Ten stocks, weekly returns `r+` with probability `p` and `r-`
otherwise, independent across stocks and weeks.

| Stock | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| `r+` (%) | 2 | 2.5 | 3 | 3.5 | 4 | 6 | 7 | 8 | 9 | 10 |
| `r-` (%) | −2 | −2.5 | −3 | −3.5 | −4 | −4.5 | −5 | −5.5 | −6 | −6.5 |
| `p` | 0.57 | 0.56 | 0.55 | 0.54 | 0.53 | 0.50 | 0.49 | 0.48 | 0.47 | 0.46 |

Stocks 1–5 are "defensive" (small symmetric moves), stocks 6–10 are "growth"
(larger, positively skewed moves, higher mean and variance).

**Wealth.** `L = 180`, `x0 = 200`, `H = 220`, grid `G = {180, 181, …, 219}`
(40 states) plus the absorbing states Low and High.

**Preferences.** `U(y) = 1 − exp(−0.005 y)`, weekly discount `γ = 0.98`.

**Menu.** Three equal-dollar baskets at two budgets. `E` and `sd` are the mean
and standard deviation of the weekly profit `a·Z` in dollars.

| Portfolio | Holdings | `b(a)` | `E` | `sd` | Feasible at |
|---|---|---|---|---|---|
| D160 | $32 in each of stocks 1–5 | 160 | 0.448 | 2.196 | every `x` |
| D200 | $40 in each of stocks 1–5 | 200 | 0.560 | 2.745 | `x ≥ 200` |
| M160 | $16 in each of the ten stocks | 160 | 0.984 | 2.676 | every `x` |
| M200 | $20 in each of the ten stocks | 200 | 1.230 | 3.346 | `x ≥ 200` |
| G160 | $32 in each of stocks 6–10 | 160 | 1.520 | 4.882 | every `x` |
| G200 | $40 in each of stocks 6–10 | 200 | 1.900 | 6.102 | `x ≥ 200` |

There are 180 feasible (wealth, portfolio) pairs. Returns are stored in basis
points and positions are whole dollars, so `Y = x + a·Z` is an exact multiple of
$0.0001 and the projection onto the grid is done in integer arithmetic.

**Known law.** `market.py` enumerates the `2^10 = 1024` return vectors once and
builds the exact transition probabilities and expected rewards. Tasks 1–2 use
them; Task 3 trains on sampled return vectors only and uses the known law just
to score the learned policies.

## Task 1 — value iteration

Starts from `v_0 = 0` and applies `v_{k+1} = B* v_k` to all 40 grid states in
each sweep (terminal values stay 0) until `max_x |v_{k+1}(x) − v_k(x)| ≤ η`
with `η = 1e-9`. Figure 1 plots `v_k(x0)` against `k`.

The rule stops at sweep 734. The updates of sweeps 733 and 734 (`1.013e-9` and
`9.85e-10`) are both more than 1% away from `η`, about a thousand times the
rounding error of a sweep, so the number of sweeps does not depend on the
machine.

```
$ python task1_value_iteration.py
Value iteration: eta = 1e-09, gamma = 0.98
  stopped after 734 sweeps, last update = 9.85e-10
  final value v_K(x0 = 200) = 25.5030673263
  greedy portfolio at x0 = D160
  a-posteriori bound on max|v_K - v*|: gamma/(1-gamma)*update = 4.83e-08
  greedy policy (wealth range: portfolio):
    180-182: G160
    183-194: M160
    195-218: D160
    219-219: G200
  saved results/value_iteration.pdf and results/task1_summary.json
```

## Task 2 — policy iteration

Starts from the deterministic "all-in growth" policy (G160 for `x < 200`, G200
for `x ≥ 200`). Each round evaluates the current policy exactly by solving
`(I − γ P_π) v = r_π` and then improves greedily; a portfolio replaces the
current one only if its action value is larger by more than `1e-9`, so the
current portfolio is kept in a tie. It stops when no state changes. The script
then reruns value iteration and compares. Figure 2 plots `v_{π_j}(x0)` against
the round `j`; Table 1 lists the portfolios at four wealth levels, one from
each region of the final policy.

```
$ python task2_policy_iteration.py
Policy iteration: exact evaluation (linear solve), tie tolerance 1e-09, gamma = 0.98
  initial policy: largest affordable growth basket (180-199 G160, 200-219 G200)
  round 0: v(x0) = 7.0714601756, evaluation residual < 1e-12
           180-199 G160, 200-219 G200
  round 1: v(x0) = 25.0236674775, evaluation residual < 1e-12, 38 states changed
           180-181 G160, 182-189 M160, 190-219 D160
  round 2: v(x0) = 25.4924436018, evaluation residual < 1e-12, 8 states changed
           180-182 G160, 183-195 M160, 196-218 D160, 219 G200
  round 3: v(x0) = 25.5030673601, evaluation residual < 1e-12, 1 states changed
           180-182 G160, 183-194 M160, 195-218 D160, 219 G200
  policy unchanged after round 3: converged
Check against Task 1 (eta = 1e-09):
  max_x |v_VI(x) - v_PI(x)| = 3.48e-08; at x0: 3.38e-08
  wealth levels where the two greedy portfolios differ: 0
  smallest gap between best and second-best portfolio: 0.0073 at x = 195 (no ties)
Benchmark v*(x0) = 25.5030673601; under the optimal policy from x0: P(lower exit) = 0.2516, P(upper exit) = 0.7484, E[tau] = 148.0 weeks
Table 1 (wealth & initial & after first improvement & final):
  182 & G160 & M160 & G160\\
  190 & G160 & D160 & M160\\
  200 & G200 & D160 & D160\\
  219 & G200 & D160 & G200\\
  saved results/policy_iteration.pdf, results/table1.tex and results/task2_summary.json
```

The line under each round is the policy evaluated in that round (wealth range
and portfolio). "evaluation residual" is `max_x |v(x) − r_π(x) − γ (P_π v)(x)|`
for the solution of the linear system.

## Task 3 — first-visit Monte Carlo control

Three policies are trained for 1,000,000 episodes each, every episode simulated
until exit. All runs start from `q = 0` and from the all-in growth policy.

* **Exploring starts** (seed 6832): `(X0, A0)` is drawn uniformly from the 180
  feasible pairs; after `A0` the current greedy policy is followed.
* **ε-greedy, ε = 0.05** (seed 6833) and **ε = 0.20** (seed 6834): every episode
  starts at `x0 = 200` and follows the current ε-greedy policy,
  `π(a|x) = (1 − ε) 1{a = g(x)} + ε / |A(x)|`.

After each episode, the sample mean of every visited pair is updated with the
discounted return that followed its first visit, and the greedy portfolio is
recomputed at the visited wealth levels (ties go to the portfolio listed first
in the menu table above; other wealth levels keep their portfolio). At nine
checkpoints the frozen policy is evaluated exactly from `x0` — the greedy policy
for exploring starts, the ε-greedy policy itself for the other two — and Figure 3
plots the gap to the Task 2 benchmark. Table 2 then runs 100,000 fresh episodes
from `x0` for the final exploring-starts policy (seed 7001) and for the final
ε = 0.20 policy (seed 7002).

The three training runs execute in parallel worker processes (about 2 minutes
in total on a four-core laptop). `python task3_mc_control.py --jobs 1` runs them
one after another instead (about 5 minutes) and gives identical results.

```
$ python task3_mc_control.py
Benchmark from policy iteration: v*(x0 = 200) = 25.503067
Initial policy (all runs): largest affordable growth basket, v(x0) = 7.0715, gap = 18.4316
Pilot (2000 episodes from x0, seed 6800):
  initial policy: mean 13.5 weeks (exact 13.5), 99% quantile 54, max 96
  uniformly random policy: mean 28.4 weeks (exact 27.9), 99% quantile 117, max 198
  longest possible mean episode from x0 over all policies: 149.1 weeks
Best eps-greedy policy, eps = 0.05: value 24.340957, gap floor 1.162110
Best eps-greedy policy, eps = 0.20: value 21.285934, gap floor 4.217133
Training 3 runs of 1000000 episodes each (jobs = 3) ...
exploring starts (seed 6832): 84081744 simulated weeks, 84.1 per episode, 63 s
  n =     100: gap = 13.5579, g_n(x0) = D200
  n =     300: gap = 8.3955, g_n(x0) = D200
  n =    1000: gap = 7.3537, g_n(x0) = D200
  n =    3000: gap = 5.7508, g_n(x0) = D200
  n =   10000: gap = 5.2947, g_n(x0) = D200
  n =   30000: gap = 3.4008, g_n(x0) = D160
  n =  100000: gap = 3.1122, g_n(x0) = D160
  n =  300000: gap = 1.3756, g_n(x0) = D160
  n = 1000000: gap = 0.5119, g_n(x0) = D160
  final greedy portfolios: 180-181 G160, 182-187 M160, 188 D160, 189-193 M160, 194 D160, 195 M160, 196-208 D160, 209 D200, 210-217 D160, 218 D200, 219 G160
  agreement with the optimal policy: 33/40 wealth levels; unvisited feasible pairs: 0
eps-greedy, eps = 0.05 (seed 6833): 110367605 simulated weeks, 110.4 per episode, 94 s
  n =     100: gap = 14.2790 (greedy part alone: 14.3013), g_n(x0) = G160
  n =     300: gap = 7.8078 (greedy part alone: 7.3506), g_n(x0) = D160
  n =    1000: gap = 6.7957 (greedy part alone: 6.2504), g_n(x0) = D160
  n =    3000: gap = 5.0376 (greedy part alone: 4.2948), g_n(x0) = M160
  n =   10000: gap = 3.9489 (greedy part alone: 3.0589), g_n(x0) = M160
  n =   30000: gap = 3.1879 (greedy part alone: 2.2020), g_n(x0) = M160
  n =  100000: gap = 2.1870 (greedy part alone: 1.0845), g_n(x0) = M160
  n =  300000: gap = 2.0615 (greedy part alone: 0.9941), g_n(x0) = D200
  n = 1000000: gap = 1.7740 (greedy part alone: 0.6732), g_n(x0) = D200
  final greedy portfolios: 180-182 G160, 183-192 M160, 193-199 D160, 200-201 D200, 202-218 D160, 219 G200
  agreement with the optimal policy: 36/40 wealth levels; unvisited feasible pairs: 0
eps-greedy, eps = 0.20 (seed 6834): 79638582 simulated weeks, 79.6 per episode, 77 s
  n =     100: gap = 11.7098 (greedy part alone: 11.0998), g_n(x0) = D200
  n =     300: gap = 8.6619 (greedy part alone: 6.7134), g_n(x0) = M200
  n =    1000: gap = 9.0279 (greedy part alone: 7.2573), g_n(x0) = M200
  n =    3000: gap = 5.7419 (greedy part alone: 2.2967), g_n(x0) = D160
  n =   10000: gap = 5.1816 (greedy part alone: 1.4121), g_n(x0) = D160
  n =   30000: gap = 5.0073 (greedy part alone: 1.1845), g_n(x0) = D160
  n =  100000: gap = 4.6347 (greedy part alone: 0.5905), g_n(x0) = D160
  n =  300000: gap = 4.4233 (greedy part alone: 0.4336), g_n(x0) = D160
  n = 1000000: gap = 4.2171 (greedy part alone: 0.0860), g_n(x0) = D160
  final greedy portfolios: 180-182 G160, 183-192 M160, 193-218 D160, 219 G200
  agreement with the optimal policy: 38/40 wealth levels; unvisited feasible pairs: 0
Table 2: 100000 fresh episodes from x0 per final policy
  greedy after exploring starts (seed 7001): lower exit 0.2583, upper exit 0.7417, mean tau 135.40 (s.e. 0.37) | exact: 0.2565, 0.7435, 135.19
  eps-greedy (eps = 0.20) (seed 7002): lower exit 0.1967, upper exit 0.8033, mean tau 81.49 (s.e. 0.22) | exact: 0.1976, 0.8024, 81.63
  for reference, optimal policy (exact): 0.2516, 0.7484, 148.02
saved results/exploration_sensitivity.pdf, results/table2.tex and results/task3_summary.json (102 s in total)
```

The seconds depend on the machine; everything else is reproduced exactly.
"gap" is `v*(x0) − v_{π_n}(x0)`, the quantity plotted in Figure 3. "greedy part
alone" evaluates the greedy portfolios of an ε-greedy run without the
exploration; it is printed for information and is not plotted. The "gap floor"
is the gap of the best possible ε-greedy policy, drawn as a dashed line in
Figure 3. "exact" in the Table 2 lines is the same quantity computed from the
known law, as a check on the simulation.

## Notes on reproducibility

* **Seeds.** Each Task 3 run turns its seed into separate PCG64 streams for
  the market, the exploration and the exploring starts with
  `numpy.random.SeedSequence(seed).spawn`. Nothing depends on wall-clock time or
  on the number of worker processes.
* **Independence from the NumPy version.** All random numbers are built in
  `market.py` from the raw 64-bit outputs of PCG64, the part of NumPy's random
  module whose stream is guaranteed not to change between releases, and not
  through `Generator.random` or `Generator.integers`.
* **Checked on two environments.** NumPy 2.0.2 with Matplotlib 3.9.4 and
  NumPy 1.26.4 with Matplotlib 3.8.4 (Python 3.9.6, macOS, Apple M1) print the
  same console output for all three tasks, run times aside. Every policy,
  portfolio and count in `results/*.json` is identical and the floating-point
  values agree to better than `1e-12`.
* Tasks 1–2 are deterministic. Value iteration and policy iteration agree to
  `3.5e-8`, inside the bound `γ/(1−γ)·η = 4.9e-8` implied by the stopping rule.
  No stopping or switching decision is close to its threshold: the nearest is
  the value-iteration stop above, and every policy-iteration switch improves
  the action value by at least `0.006` against a tie tolerance of `1e-9`.
* The committed `results/` folder holds the outputs behind the report. On the
  test machine, running the three scripts again leaves every file in it
  byte-for-byte unchanged (`git status` stays clean). On another machine or
  with other versions, floating-point values can differ in digits beyond those
  printed and the figures are re-rendered, so files can differ in their bytes
  while showing the same curves and numbers.
