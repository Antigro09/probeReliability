# Probe reliability

This repository tests whether a probe's geometry or its alignment with the
training-loss Hessian predicts how reliably it identifies an intended feature, rather
than a shortcut. It contains a six-model benchmark and controlled synthetic
experiments with known ground truth.

## Get started

Run commands from the repository root. Use Python 3.12 and install a PyTorch
build compatible with your hardware. The full benchmark is intended for a CUDA
machine; the code also detects Apple MPS or falls back to CPU.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q tests
```

On Windows, activate with `.venv\Scripts\Activate.ps1` instead. See
[requirements.txt](requirements.txt) for the original CUDA setup notes.

To preview a small SVA run without loading model weights, then run it:

```sh
python -m scripts.ws8_rerun --models pythia --tasks sva --smoke --dry-run --out-dir results/benchmark_v2/smoke
python -m scripts.ws8_rerun --models pythia --tasks sva --smoke --out-dir results/benchmark_v2/smoke
```

Smoke mode caps examples, trains fewer probes, and skips TVD. Its output is
not a reproduction of the paper. Inspect the sweep summary for per-run status;
a completed sweep is not evidence that every sub-run passed.

## Reproduce the repaired benchmark

1. **SVA:** Uses the bundled `data/numpred.*` files. **SST-2:** Uses
   `data/sst2.tsv` if supplied, otherwise downloads SST-2 from Hugging Face.
   **Gender agreement:** Review [the generator](scripts/generate_gender_data.py)
   and the provenance file before regenerating the Winogender data. The tracked
   `gender.tsv` is a historical artifact, not a substitute for validating the
   current task's data and learnability gate.
2. Accept access terms for
   [Llama 3.2 3B](https://huggingface.co/meta-llama/Llama-3.2-3B) and
   [Gemma 2 2B](https://huggingface.co/google/gemma-2-2b), then run
   `hf auth login` if running those models.
3. Run the sweep and the preregistered evaluator:

```sh
python -m scripts.ws8_rerun
python -m scripts.prereg_v2_eval --input-dir results/benchmark_v2
```

The sweep uses [`run_benchmark_v2`](scripts/run_benchmark_v2.py) and resumes
completed cells from its output. Use a separate output directory for each
experimental variant. The older `run_benchmark` and `run_model` entry points
remain available for the original analysis; do not mix their outputs with the
repaired benchmark. Raw v2 benchmark records are not tracked in Git. The copy
includes the scripts and tracked artifacts, not the researchers' untracked
outputs, cached representations, or model weights.

## Repository map

| Path | What it contains |
| --- | --- |
| [`src/`](src/) | Representation extraction, probes, interventions, and metrics |
| [`scripts/`](scripts/) | Benchmark runners, synthetic experiments, evaluators, and figures |
| [`configs/`](configs/) | Model configurations and small test settings |
| [`tests/`](tests/) | Regression tests for data, metrics, and resume logic |
| [`results/`](results/) | Tracked figures and selected result artifacts |
| [`docs/`](docs/) | Results, design notes, and interpretation |

Start with the [v2 results](docs/RESULTS_v2.md) and
[preregistration](PREREGISTRATION_v2.md) for the distinction between the
original metric and repaired per-probe reliability. The reported primary result
was negative: alignment did not predict repaired reliability on the benchmark.

## Provenance

This handoff is based on
[`886b558`](https://github.com/Antigro09/probeReliabilityScript/commit/886b5583969f70f5588aae60ab48c454fe3f281a)
of the original repository. The handoff changes the documentation, not the
experiment code or data, and does not replace the original repository or its attribution.

This source snapshot has no local Git metadata. For a benchmark manifest with
an independently resolvable commit, run from a checkout of the linked source
commit; otherwise the runner may record the commit as unknown.
