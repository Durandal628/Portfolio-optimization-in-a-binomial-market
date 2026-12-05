"""Market, wealth grid, portfolio menu and exact MDP model shared by Tasks 1-3.

MH6832 Assignment 1 -- Portfolio optimization in a binomial market.

All three task scripts import this module, so they use exactly the same
market, grid, portfolio menu, risk aversion and discount factor.

Run ``python market.py`` to print the design and check every requirement of
the assignment brief (it produces no figure).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Design choices
# --------------------------------------------------------------------------
# Ten stocks.  Stocks 1-5 are "defensive" (small symmetric moves, up-move
# more likely than not); stocks 6-10 are "growth" (large positively skewed
# moves).  Returns are stored in basis points (1 bp = 0.01%) so that every
# dollar profit is an exact integer multiple of 1e-4 dollars.
R_UP_BP = (200, 250, 300, 350, 400, 600, 700, 800, 900, 1000)
R_DOWN_BP = (-200, -250, -300, -350, -400, -450, -500, -550, -600, -650)
P_UP = (0.57, 0.56, 0.55, 0.54, 0.53, 0.50, 0.49, 0.48, 0.47, 0.46)

# Wealth: lower barrier L, initial wealth x0, upper barrier H (dollars) and
# the whole-dollar grid G = {L, L+1, ..., H-1}.
L = 180
X0 = 200
H = 220

# Preferences, fixed across tasks.
ALPHA = 0.005  # constant absolute risk aversion in U(y) = 1 - exp(-ALPHA * y)
GAMMA = 0.98   # weekly discount factor

# Portfolio menu: three equal-dollar baskets, each at two total budgets.
# The $200 portfolios are affordable only when x >= 200, so A(x) depends on x.
BASKETS = {
    "D": (1, 1, 1, 1, 1, 0, 0, 0, 0, 0),  # defensive: stocks 1-5
    "M": (1, 1, 1, 1, 1, 1, 1, 1, 1, 1),  # market: all ten stocks
    "G": (0, 0, 0, 0, 0, 1, 1, 1, 1, 1),  # growth: stocks 6-10
}
BUDGETS = (160, 200)  # dollars invested, b(a)

UNIT = 10_000  # (whole dollars) x (basis points) = units of 1e-4 dollar

RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class Model:
    """Finite MDP induced by the market, the grid and the menu.

    Outcome ``z`` in ``0 .. 2**d - 1`` encodes one weekly return vector:
    bit ``i`` of ``z`` is 1 when stock ``i + 1`` goes up.
    """

    grid: np.ndarray          # (m,)   wealth levels in dollars
    menu: np.ndarray          # (nA, d) dollars invested in each stock
    labels: tuple             # (nA,)  e.g. "D160"
    budget: np.ndarray        # (nA,)  b(a)
    feasible: np.ndarray      # (m, nA) True where b(a) <= x
    outcome_prob: np.ndarray  # (2**d,) probability of each return vector
    gain_units: np.ndarray    # (nA, 2**d) a . Z in units of 1e-4 dollar
    P: np.ndarray             # (m, nA, m) transition probabilities inside G
    p_low: np.ndarray         # (m, nA) probability of the lower exit
    p_high: np.ndarray        # (m, nA) probability of the upper exit
    R: np.ndarray             # (m, nA) expected one-week reward E[U(Y)]
    mean: np.ndarray          # (nA,)  E[a . Z] in dollars
    sd: np.ndarray            # (nA,)  sd(a . Z) in dollars

    @property
    def n_states(self) -> int:
        return len(self.grid)

    @property
    def n_actions(self) -> int:
        return len(self.labels)

    @property
    def s0(self) -> int:
        """Index of the initial wealth x0 in the grid."""
        return X0 - L

    def feasible_actions(self, s: int) -> list:
        return [int(a) for a in np.flatnonzero(self.feasible[s])]


def utility(y):
    """CARA utility U_alpha(y) = 1 - exp(-alpha * y)."""
    return 1.0 - np.exp(-ALPHA * np.asarray(y, dtype=float))


def build_model() -> Model:
    """Enumerate the 2**d return vectors and build the exact MDP."""
    r_up = np.array(R_UP_BP, dtype=np.int64)
    r_dn = np.array(R_DOWN_BP, dtype=np.int64)
    p = np.array(P_UP, dtype=float)
    d = len(p)

    z = np.arange(2 ** d)
    ups = (z[:, None] >> np.arange(d)) & 1                  # (2**d, d)
    ret_bp = np.where(ups == 1, r_up, r_dn)                 # (2**d, d)
    outcome_prob = np.prod(np.where(ups == 1, p, 1.0 - p), axis=1)

    menu, labels = [], []
    for name, pattern in BASKETS.items():
        pattern = np.array(pattern, dtype=np.int64)
        for b in BUDGETS:
            per_stock, rest = divmod(b, int(pattern.sum()))
            if rest:
                raise ValueError(f"budget {b} is not divisible for basket {name}")
            menu.append(pattern * per_stock)
            labels.append(f"{name}{b}")
    menu = np.array(menu, dtype=np.int64)                   # (nA, d)
    budget = menu.sum(axis=1)
    gain_units = menu @ ret_bp.T                            # (nA, 2**d)

    grid = np.arange(L, H)
    m, n_a = len(grid), len(menu)
    feasible = budget[None, :] <= grid[:, None]

    P = np.zeros((m, n_a, m))
    p_low = np.zeros((m, n_a))
    p_high = np.zeros((m, n_a))
    R = np.zeros((m, n_a))
    for s, x in enumerate(grid):
        for a in range(n_a):
            if not feasible[s, a]:
                continue
            y_units = int(x) * UNIT + gain_units[a]         # Y in 1e-4 dollars
            R[s, a] = outcome_prob @ utility(y_units / UNIT)
            low = y_units < L * UNIT
            high = y_units >= H * UNIT
            stay = ~(low | high)
            p_low[s, a] = outcome_prob[low].sum()
            p_high[s, a] = outcome_prob[high].sum()
            nxt = y_units[stay] // UNIT - L                 # floor onto the grid
            P[s, a] = np.bincount(nxt, weights=outcome_prob[stay], minlength=m)

    mu_bp = p * r_up + (1.0 - p) * r_dn
    var_bp = p * (1.0 - p) * (r_up - r_dn) ** 2
    mean = (menu * mu_bp).sum(axis=1) / UNIT
    sd = np.sqrt((menu ** 2 * var_bp).sum(axis=1)) / UNIT

    return Model(grid=grid, menu=menu, labels=tuple(labels), budget=budget,
                 feasible=feasible, outcome_prob=outcome_prob,
                 gain_units=gain_units, P=P, p_low=p_low, p_high=p_high, R=R,
                 mean=mean, sd=sd)


# --------------------------------------------------------------------------
# Exact computations under the known law (used by Tasks 1-3)
# --------------------------------------------------------------------------
def q_values(model: Model, v: np.ndarray) -> np.ndarray:
    """q(x, a) = E[U(Y) + gamma * v(Phi(Y))], with -inf for infeasible pairs.

    The two terminal states have value zero, so they drop out of the sum.
    """
    q = model.R + GAMMA * (model.P @ v)
    return np.where(model.feasible, q, -np.inf)


def as_kernel(model: Model, policy) -> np.ndarray:
    """Return a policy as an (m, nA) matrix of action probabilities."""
    policy = np.asarray(policy)
    if policy.ndim == 1:
        kernel = np.zeros((model.n_states, model.n_actions))
        kernel[np.arange(model.n_states), policy] = 1.0
    else:
        kernel = policy.astype(float)
    if np.any(kernel[~model.feasible] != 0.0):
        raise ValueError("policy puts mass on an infeasible portfolio")
    if not np.allclose(kernel.sum(axis=1), 1.0):
        raise ValueError("policy rows must sum to one")
    return kernel


def epsilon_soft(model: Model, greedy, eps: float) -> np.ndarray:
    """pi(a|x) = (1 - eps) 1{a = g(x)} + eps / |A(x)| on feasible portfolios."""
    kernel = model.feasible / model.feasible.sum(axis=1, keepdims=True) * eps
    kernel[np.arange(model.n_states), np.asarray(greedy)] += 1.0 - eps
    return kernel


def evaluate_policy(model: Model, policy) -> np.ndarray:
    """Exact v_pi on the grid: solve (I - gamma P_pi) v = r_pi."""
    kernel = as_kernel(model, policy)
    P_pi = np.einsum("sa,sat->st", kernel, model.P)
    r_pi = (kernel * model.R).sum(axis=1)
    return np.linalg.solve(np.eye(model.n_states) - GAMMA * P_pi, r_pi)


def exit_statistics(model: Model, policy):
    """Exact (P(lower exit), P(upper exit), E[tau]) from every grid state."""
    kernel = as_kernel(model, policy)
    P_pi = np.einsum("sa,sat->st", kernel, model.P)
    A = np.eye(model.n_states) - P_pi
    rhs = np.column_stack([(kernel * model.p_low).sum(axis=1),
                           (kernel * model.p_high).sum(axis=1),
                           np.ones(model.n_states)])
    sol = np.linalg.solve(A, rhs)
    return sol[:, 0], sol[:, 1], sol[:, 2]


def all_in_growth_policy(model: Model) -> np.ndarray:
    """Initial policy of Tasks 2-3: the largest affordable growth basket."""
    policy = np.empty(model.n_states, dtype=int)
    for s in range(model.n_states):
        growth = [a for a in model.feasible_actions(s) if model.labels[a].startswith("G")]
        policy[s] = max(growth, key=lambda a: model.budget[a])
    return policy


# --------------------------------------------------------------------------
# Random numbers.  Everything random in Task 3 is built from the raw 64-bit
# outputs of PCG64 seeded through SeedSequence.  NumPy guarantees that this
# stream is the same in every release, so the simulated episodes do not
# depend on how a particular version implements Generator.random or
# Generator.integers (with the versions tested, the helpers below return
# exactly what those two methods return).
# --------------------------------------------------------------------------
def make_rng(seed_sequence) -> np.random.Generator:
    """Generator on an explicitly named PCG64 bit generator."""
    return np.random.Generator(np.random.PCG64(seed_sequence))


def uniform01(rng: np.random.Generator, shape) -> np.ndarray:
    """Uniform [0, 1) numbers: the top 53 bits of each raw output, times 2**-53."""
    raw = rng.bit_generator.random_raw(int(np.prod(shape)))
    return ((raw >> np.uint64(11)) * (1.0 / 9007199254740992.0)).reshape(shape)


def uniform_index(rng: np.random.Generator, n: int, size: int) -> np.ndarray:
    """`size` integers uniform on {0, ..., n - 1}.

    Lemire's multiply-and-shift with rejection, applied to the two 32-bit
    halves of each raw output (low half first), so the result is exactly
    uniform.
    """
    n = int(n)
    assert 0 < n < 2 ** 32
    threshold = np.uint64((2 ** 32 - n) % n)
    mask = np.uint64(0xFFFFFFFF)
    chunks, count = [], 0
    while count < size:
        raw = rng.bit_generator.random_raw((size - count + 1) // 2 + 4)
        halves = np.column_stack((raw & mask, raw >> np.uint64(32))).ravel()
        prod = halves * np.uint64(n)
        accepted = (prod >> np.uint64(32))[(prod & mask) >= threshold]
        chunks.append(accepted)
        count += accepted.size
    return np.concatenate(chunks)[:size].astype(np.int64)


def sample_outcomes(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample n weekly return vectors; returns their outcome indices."""
    ups = uniform01(rng, (n, len(P_UP))) < np.array(P_UP)
    return ups @ (1 << np.arange(len(P_UP)))


# --------------------------------------------------------------------------
# Shared figure style (figures are sized for 0.9 x linewidth of the report)
# --------------------------------------------------------------------------
FIG_WIDTH = 5.86                                  # inches
SERIES = ("#257de0", "#f47230", "#00b894")       # blue, orange, aqua
INK, INK_SOFT, GRID_COLOR, AXIS_COLOR = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def apply_plot_style():
    """Configure matplotlib for file output and return ``pyplot``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "mathtext.fontset": "dejavusans",
        "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 7, "axes.labelcolor": INK_SOFT, "axes.edgecolor": AXIS_COLOR,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID_COLOR,
        "grid.linewidth": 0.5, "grid.linestyle": "-",
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "text.color": INK,
        "legend.fontsize": 6.5, "legend.frameon": False,
        "lines.linewidth": 1.5, "lines.markersize": 5.5,
        "lines.markeredgecolor": "white", "lines.markeredgewidth": 1.0,
        "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42,
        "figure.constrained_layout.use": True,
    })
    return plt


def save_figure(fig, stem: str) -> Path:
    """Save ``results/<stem>.pdf`` (for the report) and a PNG preview."""
    RESULTS_DIR.mkdir(exist_ok=True)
    pdf = RESULTS_DIR / f"{stem}.pdf"
    fig.savefig(pdf, metadata={"CreationDate": None})   # no time stamp: reruns give identical files
    fig.savefig(RESULTS_DIR / f"{stem}.png")
    return pdf


# --------------------------------------------------------------------------
# Requirement checks and summary
# --------------------------------------------------------------------------
def check_design(model: Model) -> dict:
    """Assert every structural requirement of the brief; return key facts."""
    r_up, r_dn, p = map(np.array, (R_UP_BP, R_DOWN_BP, P_UP))
    assert len(p) >= 10, "need d >= 10 stocks"
    assert np.all(r_up > 0) and np.all((r_dn > -UNIT) & (r_dn < 0))
    assert np.all((p > 0) & (p < 1)) and len(set(P_UP)) == len(P_UP), "p_i must be pairwise distinct"
    assert 0 < L < X0 < H and X0 in model.grid
    assert model.grid[0] == L and model.grid[-1] < H and np.all(np.diff(model.grid) > 0)
    assert np.all(model.menu >= 0) and np.all(model.budget > 0)
    assert model.budget.min() <= L, "some portfolio must be affordable at L"
    assert np.all(model.feasible.any(axis=1))
    assert np.isclose(model.outcome_prob.sum(), 1.0)
    total = model.P.sum(axis=2) + model.p_low + model.p_high
    assert np.allclose(total[model.feasible], 1.0)

    # Non-trivial menu: a, b feasible at x0 with higher mean AND higher variance.
    feas0 = model.feasible_actions(model.s0)
    pairs = [(a, b) for a in feas0 for b in feas0
             if model.mean[a] > model.mean[b] and model.sd[a] > model.sd[b]]
    assert pairs, "menu has no risk-return trade-off at x0"
    a, b = max(pairs, key=lambda ab: model.sd[ab[0]] - model.sd[ab[1]])

    # High must be reachable from x0 under some admissible policy.
    reach = {model.s0}
    frontier = [model.s0]
    high_reachable = False
    while frontier:
        s = frontier.pop()
        for act in model.feasible_actions(s):
            high_reachable |= bool(model.p_high[s, act] > 0)
            for t in np.flatnonzero(model.P[s, act] > 0):
                if int(t) not in reach:
                    reach.add(int(t))
                    frontier.append(int(t))
    assert high_reachable, "High is not reachable from x0"

    # Every week with all stocks down strictly lowers wealth, so tau < infinity.
    assert np.all(model.gain_units[:, 0] < 0)
    return {"risky": a, "safe": b}


def print_summary(model: Model) -> None:
    facts = check_design(model)
    r_up, r_dn, p = map(np.array, (R_UP_BP, R_DOWN_BP, P_UP))
    mu = (p * r_up + (1 - p) * r_dn) / 100
    sd = np.sqrt(p * (1 - p)) * (r_up - r_dn) / 100
    print("Market: d = %d independent stocks, weekly binomial returns" % len(p))
    print("  stock    r+ (%)   r- (%)     p    mean (%)  sd (%)")
    for i in range(len(p)):
        print(f"  {i + 1:>5d} {r_up[i] / 100:>8.2f} {r_dn[i] / 100:>8.2f} {p[i]:>6.2f} {mu[i]:>9.3f} {sd[i]:>7.2f}")
    print(f"Wealth: L = {L}, x0 = {X0}, H = {H}, whole-dollar grid with m = {model.n_states} states")
    print(f"Preferences: alpha = {ALPHA}, gamma = {GAMMA}")
    print("Menu (dollars per stock; E and sd of the weekly profit a.Z in dollars):")
    for a, label in enumerate(model.labels):
        held = model.menu[a][model.menu[a] > 0]
        first = int(np.flatnonzero(model.menu[a])[0]) + 1
        last = int(np.flatnonzero(model.menu[a])[-1]) + 1
        n_feas = int(model.feasible[:, a].sum())
        print(f"  {label}: ${held[0]} in each of stocks {first}-{last}, b(a) = {model.budget[a]},"
              f" E = {model.mean[a]:+.3f}, sd = {model.sd[a]:.3f}, feasible at {n_feas}/{model.n_states} wealth levels")
    a, b = facts["risky"], facts["safe"]
    print(f"Risk-return trade-off at x0: {model.labels[a]} has E = {model.mean[a]:+.3f}, sd = {model.sd[a]:.3f}"
          f"  versus {model.labels[b]} with E = {model.mean[b]:+.3f}, sd = {model.sd[b]:.3f}")
    print(f"Feasible (wealth, portfolio) pairs: {int(model.feasible.sum())}")
    print("All design requirements of the brief hold.")


if __name__ == "__main__":
    print_summary(build_model())
