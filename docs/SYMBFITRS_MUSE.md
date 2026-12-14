# symbfitrs and Muse in the knowledge frontier

The knowledge-frontier search now fits its equations with
[symbfitrs](https://github.com/wd7512/symbfitrs) 0.3.4 and can propose with Meta's
`muse-ember-1.1` through the Muse API. The EDGAR discovery loop keeps its JAX fitter because
upstream programs are arbitrary Python callables, not expressions; the frontier is where every
candidate is a symbolic expression, which is exactly what symbfitrs compiles.

## Fitting

`edgar_study/frontier/symbfit.py` translates a grammar equation to symbfitrs's language:

- `wrap(x)` becomes `2*atan(tan(x/2))`, the signed circular displacement.
- `a < b` (and `<=`) becomes `0.5 + 0.5*tanh(10*(b - a))`, the same soft cutoff the grammar
  evaluates; `>` and `>=` swap the operands.

Every start of the shared multistart protocol is fitted, and the winner is chosen by the
model's own float32 training error, not by symbfitrs's float64 loss: a float64 fit can find
parameter combinations with huge cancelling terms that collapse in the float32 scoring path.
Fits are also boxed within `10 * (|start| + 1)` plus the largest response magnitude of each
starting value, which keeps them in the region a starting value describes instead of drifting
to absurd widths and amplitudes.

Select it with `--fitter symbfitrs` (and `--fit-budget-ms` for the per-start budget). It is the
default fitter for `--provider muse`; the Go provider defaults to `lm-bounded`.

## Muse

`edgar_study/go_client.py`'s `ChatClient` speaks the OpenAI-compatible Muse API at
`https://api.meta.ai/v1` when constructed with `provider="muse"`, as the frontier runner does.
The key is read from `MUSE_API_KEY_FILE`, `MUSE_API_KEY`, or a dotenv file named by
`MUSE_DOTENV`. It is never written into a run.

```bash
export MUSE_DOTENV=$HOME/Repos/OpenFrontIO-Env/.env.local
uv run edgar frontier --output results/runs/example \
  --dataset data/gratings_drifting_GT1_2019_04_12_1.npy \
  --provider muse --model muse-ember-1.1 \
  --fitter symbfitrs --starts 10 --batches 6 --waves 30
```

`muse-ember-1.1` reasons by default; the frontier runner sends it `effort="low"`, the lowest
effort the API accepts.

## The long session

`scripts/frontier_session.sh` keeps a run alive until a UTC deadline, resumes it after a crash,
and every five minutes interprets new fitted equations with Muse
(`scripts/interpret_wave.py`), exports the equation families and the accuracy/complexity front
(`scripts/export_families.py`), and commits the experiment directory to the current branch.
Raw runs and API logs stay in the gitignored `results/`; `experiments/symbfitrs-muse-session/`
and `experiments/symbfitrs-muse-wide/` hold the committed families, interpretations and status
from the 14 Dec 2026 session runs.

## Fitting benchmark

`uv run edgar fitbench --fitters protocol,warm,symbfitrs,symbfitrs-warm --cells 64` on the
pinned recording (64 exploration cells, 16 nested equations), 14 Dec 2026:

| Fitter | Seconds | Violations | Mean regret | At best |
| --- | ---: | ---: | ---: | ---: |
| protocol (JAX, cold) | 23.9 | 181 of 1280 | 2.28% | 68% |
| warm (JAX, warm) | 14.7 | 2 of 1280 | 0.36% | 78% |
| symbfitrs (cold) | 3.2 | 349 of 1280 | 6.33% | 59% |
| symbfitrs-warm | 1.7 | 5 of 1280 | 0.82% | 72% |

Warm-started symbfitrs is 14x faster than the cold JAX protocol and 8.6x faster than warm JAX,
with a tenth of the cold protocol's parent-containment violations. Warm starts matter more for
symbfitrs than for JAX; the frontier fits with warm starts from parents after the first idea,
which is the regime the session runs in.
