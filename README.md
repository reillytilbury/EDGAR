# EDGAR × OpenCode Go

[EDGAR](https://github.com/reillytilbury/EDGAR)'s equation-discovery loop, unchanged, with OpenCode Go models instead of Gemini. Results: [docs/PHASE_0.md](docs/PHASE_0.md). Differences from the paper: [METHOD_DIFFS.md](METHOD_DIFFS.md).

## Setup

```bash
uv sync --locked
```

```bash
mkdir -p data && curl -fL https://ndownloader.figshare.com/files/15479246 -o data/gratings_drifting_GT1_2019_04_12_1.npy
```

Set `OPENCODE_API_KEY_FILE` to a file holding your OpenCode Go key.

## Run

```bash
export JAX_PLATFORMS=cpu DATA=data/gratings_drifting_GT1_2019_04_12_1.npy
```

```bash
uv run edgar run --model hy4-flash-free --dataset $DATA
```

```bash
uv run edgar rescore --run results/runs/<run-id> --dataset $DATA
```

`run` searches the discovery cells; `rescore` picks a winner on the selection cells and scores it on the locked test cells. Add `--iterations 2 --islands 4 --cell-fraction 0.25` for a 30-minute run. Paid models need `--allow-paid`; spend stops at $9.50.

## Frontier search

`frontier` defaults to Go (HY4 Flash Free, bounded LM). `--provider muse` selects
Muse Ember 1.1 and symbfitrs (10 starts, 5 ms per neuron per start). Set `MUSE_API_KEY_FILE`,
`MUSE_API_KEY` or `MUSE_DOTENV` for Muse. Both providers accept `--fitter adam`,
`--fitter symbfitrs` or `--fitter lm-bounded`.

```bash
uv run edgar frontier --dataset "$DATA" --output results/runs/fresh --provider muse --complexity-score
uv run edgar frontier --dataset "$DATA" --output results/runs/linear-100 --provider muse --spawn linear --batches 10 --waves 10 --complexity-score
uv run edgar frontier --dataset "$DATA" --output results/runs/inherited --provider muse --complexity-score --seed-ideas results/runs/fresh
uv run edgar frontier --dataset "$DATA" --output results/runs/inherited --resume
```

The default is six batches of four proposals. `--spawn linear` starts a from-scratch
generated search from `b + a*cos(theta) + c*sin(theta)` only; the double Gaussian remains
the hidden comparator. `--seed-ideas` snapshots the previous
Pareto equations (or an exported JSON list) and refits them as independent roots
before batch one. Resume restores that snapshot and the original settings. Use the
seed option with older experimental symbfitrs runs: their fitting bounds differed.
`--complexity-score` keeps the best reference by 10 × held-out MSE + 0.01 × complexity.
`--rank-bias` also changes the mode mix; omit it for the original sampling policy.
Serve several runs from one landing page (each run links to its frontier page; **View all** is the combined Pareto chart):

```bash
uv run edgar frontier-view --runs results/runs/linear-100 results/runs/<run> --port 8767
```

A `charts.json` beside a wave adds the neuron grid and EDGAR reference to its charts page;
generate one with `scripts/pareto_grid.py --run <run> --output <dir>`, and pass a pooled
`--charts` file to `--runs` for the same grid on **View all**.

## Develop

```bash
uv run gate
```

```bash
uv run check
```

See [AGENTS.md](AGENTS.md).
