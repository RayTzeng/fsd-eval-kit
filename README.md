# fsd-eval-kit: scoring and model-running code for the FullSpectrum audio benchmark

This kit scores model answers on the FullSpectrum eval sets and runs audio-language models over them. It is the code
behind the published results: the same scorer (`fsd_eval`), the same runner and adapters, the same frozen list of
**315 approved eval sets** (`approved_sets.txt`). It ships no audio, data or model weights. The eval items and audio
are distributed separately as the FullSpectrum test release (Hugging Face link to follow).

## Run this, then this

**1. Install** (Linux, Python 3.11; Java 11 for the caption metrics METEOR/SPICE):

```bash
./setup.sh                     # main venv: scorer, runner, audio reader (+ CoreNLP jars for SPICE)
./setup.sh --comet --fense     # optional: the COMET-22 and FENSE side venvs + their models (model-based headlines)
./setup.sh --models            # optional: torch/transformers for the model adapters
source .venvs/main/bin/activate
```

**2. Get the eval items and audio.** Download the release into `./release` (or anywhere, and point the variables at it):

```bash
FSD_HF_REPO=<org>/<repo> ./setup.sh --release            # everything
FSD_HF_REPO=<org>/<repo> FSD_RELEASE_ROWS_ONLY=1 ./setup.sh --release   # eval items + tools only (enough to score)
```

**3. Check the install** (re-scores published answers of Qwen2.5-Omni-7B; needs no audio):

```bash
python tests/selftest.py                  # WER, accuracy, cpWER on 3 sets: must match exactly
python tests/selftest.py --comet --fense  # also COMET-22 and FENSE
```

**4. Score your own model.** Write one JSON line per answered item, `{"eval_id": "...", "prediction": "<raw output>"}`, then:

```bash
python -m fsd_eval.run_eval --pred my_outputs.jsonl --keys $(grep -v '^#' approved_sets.txt | paste -sd,) \
    --include-draft --only-predicted --out reports/my_model
# reports/my_model/report.md: one row per eval set + per taxonomy task; report.json; items/<set>.jsonl per item
```

Add `--comet-gpu auto` (COMET on an idle GPU instead of CPU) or `--llm-judge` (G-Eval with the local Qwen3.5-27B judge,
two 46 GB GPUs) for the model-based headlines; `FSD_EVAL_SKIP_MODEL_METRICS=1` skips them (reported as NaN).

**5. Or run one of the models we evaluated** with the harness, then score all its runs:

```bash
python models/harness/run.py --adapter models/adapters/qwen.py --model Qwen2.5-Omni-7B --pass 1 --gpu 0
python models/score_runs.py --models Qwen2.5-Omni-7B --passes 1           # -> $FSD_REPORTS_DIR/<model>__main__p1/
python models/build_results_page.py --passes 1                           # -> $FSD_REPORTS_DIR/results_page/index.html
```

Pass 1 = the first 100 items per set (md5 order), pass 2 = items 100-199, pass 3 = the rest; `--passes 1,2,3` scores the
full sets. Per-model environments and notes: `docs/MODELS.md`.

## Configuration

All paths come from environment variables with defaults under the kit folder (`fsd_eval/config.py` lists them):

| Variable | Default | Meaning |
|---|---|---|
| `FSD_RELEASE` | `./release` | local copy of the Hugging Face test release |
| `FSD_EVAL_ROOT` | `$FSD_RELEASE/_rows/eval` | eval items: `tasks/<Dataset>__<Task>/{eval.jsonl,task_eval.json}` |
| `FSD_AUDIO_PACKS` | `$FSD_RELEASE` | read audio straight from the tar shards |
| `FSD_AUDIO_ROOT` | unset | or: a folder with every shard extracted |
| `FSD_RUNS_DIR` | `./runs` | model outputs of `run.py` |
| `FSD_REPORTS_DIR` | `./reports` | scored reports of `score_runs.py` |
| `FSD_VENVS` | `./.venvs` | venvs made by `setup.sh` |
| `FSD_COMET_PYTHON`, `FSD_AAC_PYTHON` | `$FSD_VENVS/comet`, `$FSD_VENVS/fense` | side-venv pythons |
| `HF_HOME` | Hugging Face default | model cache (metric models, model weights) |

## Layout

```
fsd_eval/              the scorer: core.py (per-item forms), metrics.py + metric_ext/ (aggregators), run_eval.py (CLI),
                       build.py (eval-set helpers), textnorm/ (vendored Whisper normaliser), data/units.json, config.py
models/harness/        run.py (generic runner), common.py (item order, audio loading, prompt segments, records)
models/adapters/       one module per model
models/score_runs.py   scores every run directory on the approved sets
models/aggregation/, models/baselines/, models/grouping/, models/results/   results-page inputs and naive baselines
models/build_results_page.py
release_tools/         audio_store.py (key resolver: shards or extracted folder) and audio_load.py (reference loader)
approved_sets.txt      the 315 approved eval sets (frozen 2026-12-15)
docs/                  EVAL_SPEC.md (how the sets were built), INSTALL_NOTES.md (original install notes), MODELS.md
tests/                 selftest.py + fixtures (published Qwen2.5-Omni-7B answers for 5 sets and their scores)
requirements-*.txt     core, models, api, comet, fense
```

## Notes

- **Eval sets are final.** They were selected once by md5 order over the original clip paths; do not rebuild them.
- Vendored code: `fsd_eval/textnorm/whisper_english.py` and `english.json` are OpenAI Whisper's English text
  normaliser (MIT; as shipped in transformers, Apache-2.0).
- Model licences belong to the model authors; several are research or academic use only.

## Licence

Apache License 2.0 (see `LICENSE` and `NOTICE`). The eval data and audio have their own licences, set by their
upstream datasets.

## Citation

A citation for the FullSpectrum benchmark will be added here.
