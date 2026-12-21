# Training Swarms from Small Seeds

**Mean-Field Transfer and Optimal Population Growth**
Ronak Patel, Avon Labs · ronak@avonlabs.com

Read the [13-page paper](paper/main.pdf) or its [LaTeX source](paper/main.tex).
The [verification program](scripts/verify_and_run.py) writes
[results](data/results.json), [transfer bounds](figures/transfer.pdf),
[training curves](figures/curriculum.pdf) and [checksums](SHA256SUMS.txt).

## Results and scope

The paper derives an explicit one-dimensional Wasserstein estimate, including
finite-to-finite policy regret and horizon dependence. A separate binary task
has a sharp action switch at 32 agents. That threshold applies to deployment
of an unchanged seed optimum on that task.

For a specified contractive update and inverse-square-root drift of the
optimum, the interior population ratio is q^(-2/3). Doubling follows at
q = 2^(-3/2). The integer solver allows repeated and skipped sizes. It
optimizes over nondecreasing training populations with floor 8 and a final
update at 128 in the example. Both methods start with one scalar set to zero.

| Fixed update sequence | Exact final regret | Exact agent-steps | Minimum constant batch for expected regret | Sampled agent-steps at that batch |
|---|---:|---:|---:|---:|
| 8, 16, 32, 64, 128 | 0.000714847 | 992 | 482 | 239,072 |
| 128 four times | 0.000123631 | 2,048 | 4 | 4,096 |

The target is 0.00072. Each exact update evaluates two deterministic
integration nodes with two transitions per agent. The sampled columns use
the analytical variance of independent Gaussian rollouts and the smallest
uniform batch satisfying the expectation constraint for each fixed path.
The script also runs 2,048 random restarts per schedule and batch at
batches 2 and 512. The exact 51.5625% saving depends on the gradient
estimator and tolerance. It gives no wall-clock or general neural training
guarantee.

## Reproduce

The tested versions were Python 3.14.8, NumPy 2.5.5, SciPy 1.18.1,
SymPy 1.14.0, Matplotlib 3.11.2 and Tectonic 0.17.0.
From the repository root, check the delivered files before regenerating them.

```sh
sha256sum -c SHA256SUMS.txt
OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 python scripts/verify_and_run.py
SOURCE_DATE_EPOCH=1797768000 tectonic paper/main.tex
sha256sum -c SHA256SUMS.txt
```

The script uses no network, pretrained weights or external data. Run with
assertions enabled. Tectonic needs its standard bundle available. Byte
identity across different fonts, TeX bundles and numerical libraries is
not assumed. The program refreshes the manifest, including the paper PDF
when present. After changing the paper, rebuild it before regenerating
the final manifest. To compare a replay with the delivered checksums,
use `git diff -- SHA256SUMS.txt`.

## Verification map

- `symbolic` checks the first-order condition, curvature, growth ratio,
  transfer recursion and geometric cost identity.
- `chaos` propagates full count probabilities. It checks 234 expected
  distances and 108 signed-policy transfers. `threshold` verifies 256
  binomial expectations by rational arithmetic.
- `allocate` uses ranked marginal reductions. `schedule` checks
  45 small cases by exhaustive enumeration and proves the 128-agent
  integer cost bound by exact algebraic comparisons.
- `train` computes gradients through the two-step swarm and evaluates
  target regret after each update. `sampled` uses independent draws with
  fixed seeds and checks sample means against exact second moments.
