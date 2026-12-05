# MH6832 Assignment 1 — Portfolio optimization in a binomial market

Value iteration, policy iteration and first-visit Monte Carlo control for one
finite portfolio MDP: ten independent binomial stocks, a whole-dollar wealth
grid `{180, …, 219}` with a lower exit (`L = 180`) and an upper exit
(`H = 220`), a menu of six portfolios, and discounted CARA utility
(`α = 0.005`, `γ = 0.98`).

## Files

| File | What it does |
|---|---|
| `task1_value_iteration.py` | **Task 1.** Value iteration from `v_0 = 0` until the largest update is at most `η = 1e-9`. Writes Figure 1. |
| `task2_policy_iteration.py` | **Task 2.** Policy iteration from the "largest affordable growth basket" policy, with exact policy evaluation (linear solve), and a comparison with Task 1. Writes Figure 2 and Table 1. |
| `task3_mc_control.py` | **Task 3.** First-visit Monte Carlo control, 1,000,000 episodes each with exploring starts, ε = 0.05 and ε = 0.20; then 100,000 fresh episodes for two final policies. Writes Figure 3 and Table 2. |
| `market.py` | Shared by the three tasks: market, wealth grid, portfolio menu, exact MDP, exact policy evaluation, random-number helpers, figure style. |
| `requirements.txt` | The dependencies. |
| `results/` | Output of the three scripts (figures, tables, summaries), committed for comparison. |

## Dependencies

Python 3.9 or newer, NumPy (≥ 1.22) and Matplotlib (≥ 3.5). Nothing else.
Tested with Python 3.9.6, NumPy 2.0.2 and Matplotlib 3.9.4 on macOS.

## Setup

```bash
git clone https://github.com/Durandal628/Portfolio-optimization-in-a-binomial-market.git
cd Portfolio-optimization-in-a-binomial-market
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Commands

Run from the repository root, with the virtual environment active. The three
scripts are independent and can be run in any order.

| Task | Command | Time | Writes to `results/` |
|---|---|---|---|
| 1 | `python task1_value_iteration.py` | 1 s | `value_iteration.pdf` (Figure 1), `task1_summary.json` |
| 2 | `python task2_policy_iteration.py` | 1 s | `policy_iteration.pdf` (Figure 2), `table1.tex` (Table 1), `task2_summary.json` |
| 3 | `python task3_mc_control.py` | about 2 min | `exploration_sensitivity.pdf` (Figure 3), `table2.tex` (Table 2), `task3_summary.json` |

Each script also saves a `.png` copy of its figure and prints the numbers
quoted in the report. Task 3 trains its three runs in parallel processes;
`python task3_mc_control.py --jobs 1` runs them one after another (about
5 minutes) with identical results.

## Expected results

All runs are seeded (the seeds are fixed in the scripts), so the output is the
same on every run; only the run times printed by Task 3 vary.

| Task | Key lines of the console output |
|---|---|
| 1 | `stopped after 734 sweeps, last update = 9.85e-10`<br>`final value v_K(x0 = 200) = 25.5030673263`<br>`greedy portfolio at x0 = D160` |
| 2 | `policy unchanged after round 3: converged`<br>`Benchmark v*(x0) = 25.5030673601`<br>`max_x \|v_VI(x) - v_PI(x)\| = 3.48e-08`<br>final policy `180-182 G160, 183-194 M160, 195-218 D160, 219 G200` |
| 3 | gap at `n = 1000000`: `0.5119` (exploring starts), `1.7740` (ε = 0.05), `4.2171` (ε = 0.20)<br>Table 2, exploring starts: `lower exit 0.2583, upper exit 0.7417, mean tau 135.40`<br>Table 2, ε = 0.20: `lower exit 0.1967, upper exit 0.8033, mean tau 81.49` |

Portfolio names: D, M and G are equal-dollar baskets of stocks 1–5, of all ten
stocks and of stocks 6–10; the number is the amount invested (160 or 200
dollars). The full model is defined at the top of `market.py`.
