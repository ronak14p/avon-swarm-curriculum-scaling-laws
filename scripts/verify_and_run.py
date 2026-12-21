#!/usr/bin/env python3
"""Reproduce every numerical exhibit from local source, without a network."""
from pathlib import Path
import os
import hashlib
import json
import math
from fractions import Fraction
from itertools import combinations_with_replacement

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "mpl"))
os.environ["SOURCE_DATE_EPOCH"] = "1797768000"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom
import sympy as sp

N, M, A, Q = 128, 8, 0.8, 2**-1.5
EPS = 0.00072
CUR = [8, 16, 32, 64, 128]
C = math.sqrt(math.pi / 2)
SEED = 314159
BLUE, GOLD, DARK = "#11688a", "#b54a25", "#162e40"


def symbolic():
    r, w, x, q, z, b = sp.symbols("r w x q z b", positive=True)
    f = x + w / sp.sqrt(x)
    optimum = (w / 2)**sp.Rational(2, 3)
    assert sp.simplify(sp.diff(f, x).subs(x, optimum)) == 0
    assert sp.diff(f, x, 2).is_positive
    ratio = sp.simplify(optimum / optimum.subs(w, q*w))
    assert ratio.subs(q, 2**sp.Rational(-3, 2)) == 2
    # Check the conversion from a two-sided value bound to the shifted recurrence.
    assert sp.expand(q*(z+b) + b - (q*z+(1+q)*b)) == 0
    # One step of the chaos recursion with a geometric partial sum.
    S = (r**x - 1) / (r - 1)
    assert sp.simplify(1 + r*S - S.subs(x, x+1)) == 0
    assert sp.simplify(q*(z-b) + b - (q*z+(1-q)*b)) == 0
    k = sp.symbols("k", integer=True, positive=True)
    assert sp.simplify(sp.summation(8*2**sp.Symbol("j"),
                       (sp.Symbol("j"), 0, k)) - (2*8*2**k-8)) == 0
    return {"stationary_size": str(optimum), "ratio": str(ratio),
            "strict_convexity": True, "geometric_identities": True}


def deviation(n):
    k = n//2
    return Fraction(math.comb(2*k, k), 2*4**k)


def threshold():
    price = Fraction(7, 100)
    rows = []
    for n in range(1, 257):
        d = sum(math.comb(n, i)*abs(2*i-n) for i in range(n+1))
        assert Fraction(d, 2*n*2**n) == deviation(n)
        assert (price > deviation(n)) == (n >= 32)
        rows.append(float(deviation(n)))
    return {"first_go": 32, "cost": float(price), "d_n_from_1": rows,
            "target_regret_below_threshold": float(price-deviation(N))}


def chaos():
    # Compute the complete count distribution, including random initial counts.
    # Conditional Bernoulli success probability is the clipped affine map.
    rows = []
    for rho in (0.6, 1., 1.4):
        for n in CUR + [256]:
            k = np.arange(n+1)
            p = k/n
            K = binom.pmf(k[None, :], n, np.clip(.5+rho*(p-.5), 0, 1)[:, None])
            assert np.allclose(K.sum(axis=1), 1, rtol=0, atol=1e-13)
            v = binom.pmf(k, n, .5)
            bound = .5/math.sqrt(n)
            for t in range(13):
                obs = float(v @ abs(p-.5))
                assert abs(v.sum()-1) < 1e-12 and obs <= bound + 1e-13
                if not t:
                    assert abs(obs-float(deviation(n))) < 1e-14
                rows.append(dict(n=n, t=t, rho=rho, W1=obs, bound=bound))
                v = v @ K
                bound = .5/math.sqrt(n)+rho*bound
    # Stage reward +/- (price - |p-.5|), one sign held throughout.
    tests = []
    for rho in (.6, 1., 1.4):
        for horizon in (1, 4, 13):
            def total(n, key):
                return sum(d[key] for d in rows if d["rho"] == rho
                           and d["n"] == n and d["t"] < horizon)
            for n in CUR[:-1]:
                for price in (.07, .15, .25):
                    seed = horizon*price-total(n, "W1")
                    target = horizon*price-total(N, "W1")
                    regret = abs(target) - (1 if seed >= 0 else -1)*target
                    cap = 2*(total(n, "bound")+total(N, "bound"))
                    assert -1e-14 <= regret <= cap+1e-13
                    tests.append(dict(rho=rho, H=horizon, seed=n, price=price,
                                      regret=regret, cap=cap))
    assert any(x["regret"] > 0 for x in tests)
    return {"laws": rows, "policy_transfers": tests}


def radius(path, n=N, a=A, q=Q):
    z = a
    for size in path:
        z = q*z + (1-q)/math.sqrt(size)
    return z-1/math.sqrt(n)


def allocate(n, m, a, q, delta):
    """Exact marginal allocation rule, evaluated in double precision."""
    direct = max(1, math.ceil(math.log(delta/(a-1/math.sqrt(n)), q)))
    best = [n]*direct
    for s in range(1, 2+(n*direct-n)//m):
        if n+(s-1)*m > sum(best):
            break
        path = [m]*(s-1)+[n]
        # Only the largest affordable increments can be used.
        choices = sorted(((q**j*(1/math.sqrt(h)-1/math.sqrt(h+1)), j)
                          for j in range(1, s) for h in range(m, n)), reverse=True)
        for _, j in choices:
            if radius(path, n, a, q) <= delta or sum(path) >= sum(best):
                break
            path[-1-j] += 1
        if radius(path, n, a, q) <= delta and sum(path) < sum(best):
            best = path
    return best


def schedule():
    # Check the independent integer solver against full small-instance enumeration.
    comparisons = 0
    for n in range(5, 10):
        for q in (.3, .5, .65):
            for delta in (.08, .13, .2):
                best = allocate(n, 3, 1, q, delta)
                assert radius(best, n, 1, q) <= delta
                for k in range((sum(best)-n)//3+1):
                    for prefix in combinations_with_replacement(range(3, n+1), k):
                        if sum(prefix)+n < sum(best):
                            assert radius(prefix+(n,), n, 1, q) > delta
                comparisons += 1
    opt = allocate(N, M, A, Q, math.sqrt(EPS))
    assert opt == CUR
    assert all(abs((Q**(-2/3))*m-n) < 1e-12 for m, n in zip(opt, opt[1:]))
    assert 4*sum(opt) == 992 and 4*4*N == 2048
    lam = 2*N**1.5/(1-Q)
    terms = []
    for j in range(1, 7):
        h = max(M, N/2**j)
        terms.append(h+lam*(1-Q)*Q**j*(1/math.sqrt(h)-A))
    assert max(terms[:4]) < 0 < min(terms[4:])
    budget_lower = sum(CUR)-lam*(math.sqrt(EPS)-radius(CUR))
    assert 247 < budget_lower <= 248
    # Exact algebraic comparisons, independent of numerical schedule search.
    qq = sp.sqrt(2)/4
    aa = sp.Rational(4, 5)
    z = aa
    for n in CUR:
        z = sp.expand(qq*z+(1-qq)/sp.sqrt(n))
    rr = z-1/sp.sqrt(N)
    tol = sp.sqrt(sp.Rational(72, 100000))
    ll = 2*N*sp.sqrt(N)/(1-qq)
    assert bool(0 < sp.simplify(tol-rr)) and bool(sp.simplify(ll*(tol-rr)) < 1)
    assert bool(qq**4*(aa-1/sp.sqrt(N)) < tol) and bool(tol < qq**3*(aa-1/sp.sqrt(N)))
    return {"integer_optimum": opt, "small_exhaustive_checks": comparisons,
            "dual_terms_j1_to_j6": terms, "cost_lower_bound": budget_lower,
            "exact_target_gap": str(sp.simplify(rr**2)), "price": lam,
            "ratio": Q**(-2/3), "direct_updates": 4,
            "speedup": 4*N/sum(opt), "fraction_saved": 1-sum(opt)/(4*N)}


def rollout(x, theta):
    """Two transitions. Inputs end in (rollouts, agents)."""
    y = .5*(x+x.mean(axis=-1, keepdims=True))
    signal = C*abs(y.mean(axis=-1, keepdims=True))
    u = theta[..., None, None]
    terminal = np.broadcast_to(u*(2*(A-signal)-u), y.shape)
    tangent = np.broadcast_to(2*(A-signal-u), y.shape)
    return terminal.mean(axis=(-1, -2)), tangent.mean(axis=(-1, -2))


def train(path):
    theta = np.asarray(0.)
    rows = []
    cost = 0
    for n in path:
        # Equal-weight cubature of the signed mean. The residual can be zero.
        x = np.broadcast_to(np.array([[-1.], [1.]])/(C*math.sqrt(n)), (2, n))
        reward, grad = rollout(x, theta)
        old = float(theta)
        theta = np.asarray(old+(1-Q)*grad/2)
        optimum = A-1/math.sqrt(n)
        assert abs(reward-(2*old*optimum-old**2)) < 1e-13
        assert abs(float(theta)-optimum-Q*(old-optimum)) < 1e-13
        cost += 4*n
        rows.append(dict(n=n, theta=float(theta), agent_steps=cost,
                         stage_gap=float((theta-optimum)**2),
                         target_gap=float((theta-(A-1/math.sqrt(N)))**2),
                         optimal_policy_transfer_gap=(1/math.sqrt(n)-1/math.sqrt(N))**2))
    assert abs(rows[-1]["target_gap"]-radius(path)**2) < 1e-14
    return rows


def sampled(path, batch, runs, seed):
    rng = np.random.default_rng(seed)
    theta = np.zeros(runs)
    var = 0.
    for n in path:
        for i in range(0, runs, 32):
            block = theta[i:i+32]
            _, grad = rollout(rng.standard_normal((len(block), batch, n)), block)
            block += (1-Q)*grad/2
        var = Q**2*var+(1-Q)**2*(C**2-1)/(batch*n)
    gap = (theta-(A-1/math.sqrt(N)))**2
    exact = radius(path)**2+var
    se = float(gap.std(ddof=1)/math.sqrt(runs))
    assert abs(gap.mean()-exact) < 6*se
    return dict(batch=batch, runs=runs, seed=seed, expected_gap=exact,
                observed_mean=float(gap.mean()), standard_error=se,
                hit_rate=float(np.mean(gap <= EPS)), agent_steps=2*batch*sum(path))


def figures(d):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": DARK,
                         "text.color": DARK, "pdf.fonttype": 42,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    def save(fig, name):
        for ax in fig.axes:
            ax.grid(axis="y", color="#dbe4e7", lw=.65)
            ax.set_axisbelow(True)
        fig.tight_layout(w_pad=2)
        fig.savefig(ROOT/"figures"/(name+".pdf"), metadata={"CreationDate": None})
        plt.close(fig)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.25, 2.85))
    for rho, col in zip((.6, 1., 1.4), (BLUE, DARK, GOLD)):
        series = [v for v in d["chaos"]["laws"] if v["rho"] == rho and v["n"] == N]
        ax.semilogy([v["W1"] for v in series], "o-", ms=3, color=col,
                    label=rf"$\rho={rho:g}$")
        ax.semilogy([v["bound"] for v in series], "--", color=col, lw=1.1)
    ax.set(title="A   Counting noise over time", xlabel="Transition index",
           ylabel="Expected distance", xticks=range(0, 13, 3))
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
    ns = np.arange(8, 129)
    bx.plot(ns, d["threshold"]["d_n_from_1"][7:128], color=BLUE, lw=2)
    bx.axhline(.07, linestyle="--", color=GOLD)
    bx.axvline(32, ls=":", color=DARK)
    bx.annotate("First switch at 32", xy=(32, .07), xytext=(46,.105),
                arrowprops=dict(arrowstyle="->", color=DARK))
    bx.set(title="B   A discrete policy switch", xlabel="Population",
           ylabel="Mean absolute imbalance", xticks=[8, 32, 64, 96, 128])
    save(fig, "transfer")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.25, 2.8))
    for key, name, col in (("curriculum", "Curriculum", BLUE), ("direct", "Direct", GOLD)):
        rows = d[key]
        ax.semilogy([0]+[v["agent_steps"] for v in rows],
                    [(A-1/math.sqrt(N))**2]+[v["target_gap"] for v in rows],
                    "o-", ms=4, label=name, color=col)
    ax.axhline(EPS, linestyle=":", color=DARK)
    ax.set(title="A   From zero to tolerance", xlabel="Agent-steps",
           ylabel="Target regret", xticks=[0, 512, 1024, 1536, 2048])
    ax.legend(frameon=False, fontsize=8)
    sizes = np.arange(8,129)
    for j, col in zip((1, 2, 3, 4), (GOLD, DARK, BLUE, "#549373")):
        y = sizes+2*N**1.5*Q**j/np.sqrt(sizes)
        bx.plot(sizes, y-y.min(), color=col, label=f"j = {j}")
        bx.scatter(sizes[y.argmin()], 0, color=col, s=23, zorder=5)
    bx.set(title="B   Price of a mistimed size", xlabel="Population",
           ylabel="Excess penalized cost", ylim=(-6, 105), xticks=[8, 32, 64, 96, 128])
    bx.legend(frameon=False, fontsize=8, ncol=2)
    save(fig, "curriculum")


def main():
    for sub in ("figures", "data"):
        (ROOT/sub).mkdir(exist_ok=True)
    d = dict(parameters=dict(target=N, floor=M, amplitude=A, contraction=Q, epsilon=EPS),
             symbolic=symbolic(), threshold=threshold(), chaos=chaos(), schedule=schedule(),
             curriculum=train(CUR), direct=train([N]*4))
    assert d["direct"][-2]["target_gap"] > EPS >= d["direct"][-1]["target_gap"]
    assert d["curriculum"][-2]["target_gap"] > EPS >= d["curriculum"][-1]["target_gap"]
    d["sampled"] = {label: [sampled(path, batch, 2048, SEED+2*i+k)
                            for i, batch in enumerate((2, 512))]
                    for k, (label, path) in enumerate((("curriculum", CUR), ("direct", [N]*4)))}
    for name in ("curriculum", "direct"):
        g = d[name][-1]["target_gap"]
        variance = 2*(d["sampled"][name][0]["expected_gap"]-g)
        batch = math.ceil(variance/(EPS-g))
        assert g+variance/batch <= EPS < g+variance/(batch-1)
        d.setdefault("minimum_uniform_batch", {})[name] = dict(
            batch=batch, agent_steps=2*batch*sum(v["n"] for v in d[name]))
        lower = 2*(C*C-1)*(1-Q**len(d[name]))**2/(EPS-g)
        d["minimum_uniform_batch"][name]["variable_batch_cost_lower_bound"] = lower
        assert lower <= d["minimum_uniform_batch"][name]["agent_steps"]
    assert d["minimum_uniform_batch"]["curriculum"]["variable_batch_cost_lower_bound"] > 219088
    figures(d)
    (ROOT/"data/results.json").write_text(json.dumps(d, sort_keys=True, indent=2,
                                                   allow_nan=False)+"\n")
    files = ["data/results.json", "figures/curriculum.pdf", "figures/transfer.pdf",
             "scripts/verify_and_run.py"]
    files += [p for p in ("README.md", "paper/main.tex", "paper/main.pdf")
              if (ROOT/p).is_file()]
    (ROOT/"SHA256SUMS.txt").write_text("".join(
        f"{hashlib.sha256((ROOT/p).read_bytes()).hexdigest()}  {p}\n" for p in sorted(files)))
    print(json.dumps({k: d[k] for k in ("schedule", "curriculum", "direct", "sampled")}, indent=2))


if __name__ == "__main__":
    main()
