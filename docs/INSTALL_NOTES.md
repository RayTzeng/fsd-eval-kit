> **Build notes from the original installation (2026-11/12), kept for reference.** Paths and host names are
> anonymised: `<kit>` = this repository, `<main venv>` = the venv from `setup.sh`, `<gpu-host-A/B>` = our two GPU
> servers (8x RTX 8000 and 8x L40). For a fresh install follow `README.md` and `setup.sh`; per-model notes are in
> `docs/MODELS.md`.

# Installing the FullSpectrum eval suite

The scorer is the `fsd_eval` package in this folder. Everything was set up in the `fsd-enrich` venv on
2026-11-19 (Python 3.11).

```bash
source <main venv>/bin/activate
cd <kit>
python3 -m fsd_eval.run_eval --pred my_model_outputs.jsonl --out reports/my_model   # see README.md
```

## Python packages

| Package | Version installed | Used for |
|---|---|---|
| `regex` | (already present) | Whisper text normaliser (vendored in `fsd_eval/textnorm/`) |
| `jiwer` | 4.0.0 (already present) | cross-check of corpus WER/CER |
| `scipy`, `numpy`, `scikit-learn` | 1.15.0 / 1.26.0 / 1.6.0 (already present) | Pearson/Spearman, per-class metrics |
| `sacrebleu` | 2.6.0 | BLEU and chrF for speech translation |
| `meeteval` | 0.4.3 | cpWER / tcpWER for multi-talker and speaker-attributed ASR |
| `sed_eval` | 0.2.1 | event- and segment-based F1 for sound event detection |
| `mir_eval` | 0.8.2 (already present) | beat, onset, key, chord, melody and structure metrics |
| `rouge_score` | 0.1.2 | ROUGE-1/2/L for summarisation |
| `pycocoevalcap` | 1.2 | BLEU-1..4, METEOR, ROUGE-L, CIDEr-D, SPICE, SPIDEr for captioning |
| `errant` (+ `spacy` en model) | 3.0.0 / 3.8.16 (already present) | ERRANT F0.5 for grammatical error correction |
| `whisper_normalizer` | 1.0.1 | source of `english.json` only; the normaliser itself is vendored (see below) |

One-line install for a fresh venv:

```bash
pip install regex jiwer scipy numpy scikit-learn sacrebleu==2.6.0 meeteval==0.4.3 sed_eval==0.2.1 \
    mir_eval==0.8.2 rouge_score==0.1.2 pycocoevalcap==1.2 errant==3.0.0 spacy==3.8.16
python3 -m spacy download en_core_web_sm      # ERRANT
```

## Java (METEOR and SPICE)

`pycocoevalcap`'s METEOR and SPICE run on Java. **OpenJDK 11** (`/usr/bin/java`, 11.0.24) is used here.
SPICE also needs Stanford CoreNLP 3.6.0 in `pycocoevalcap/spice/lib/`. The package's own downloader
(`http://nlp.stanford.edu/...zip`) timed out from this machine, so the two jars were fetched from Maven
Central and checked against Maven's SHA-1 files:

```bash
L=$(python3 -c "import pycocoevalcap,os;print(os.path.dirname(pycocoevalcap.__file__))")/spice/lib
B=https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0
curl -sSfo $L/stanford-corenlp-3.6.0.jar        $B/stanford-corenlp-3.6.0.jar          # sha1 078d1303...
curl -sSfo $L/stanford-corenlp-3.6.0-models.jar $B/stanford-corenlp-3.6.0-models.jar   # sha1 e23de94a... (378 MB)
```

SPICE writes a cache under `pycocoevalcap/spice/cache/` on first use.

## Vendored code

- `fsd_eval/textnorm/whisper_english.py` is a verbatim copy of OpenAI Whisper's English text normaliser, as
  shipped in transformers 5.18.0 (`models/whisper/english_normalizer.py`, Apache-2.0).
- `fsd_eval/textnorm/english.json` is Whisper's British-to-American spelling map.

The normaliser is vendored, not imported: the `whisper_normalizer` 1.0.1 package on PyPI has changed the English
normaliser (it rewrites "'s" differently from OpenAI's original), so its WERs would not match published numbers.

## Browser scorer (review page only)

Pyodide could not be used: the artifact CSP blocks its CDN fetches, and the atlas is near its size cap. So the atlas
"Evaluation" subpage scores typed answers with `fsd_eval/web/score.js` plus the lane twins `fsd_eval/web/forms_*.js`,
a JavaScript port of `core.py`, the lane forms and the vendored Whisper normalisers. `tools/parity.py` checks with
deno (`~/.deno/bin/deno`) that the port agrees with Python. The Python form files may only import the standard library
and `regex`, so the port stays exact.

## Added 2026-11-24
- `psds_eval==0.5.3` and `mweralign==1.4.1` in fsd-enrich (PSDS intersection-based F1; mwerSegmenter-style re-segmentation
  of long-form translation).
- **COMET-22** lives in its own venv, because unbabel-comet pins transformers 4.57, which would downgrade the fsd-enrich
  transformers 5.18:

  ```bash
  python3 -m venv <kit>/.venvs/comet
  <kit>/.venvs/comet/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
  <kit>/.venvs/comet/bin/pip install unbabel-comet==2.2.7
  # checkpoint: Unbabel/wmt22-comet-da (downloaded into $HF_HOME=$HF_HOME)
  ```

  The suite calls it through a subprocess, on an idle GPU when one is free.

## Model-based metrics (added 2026-11-24)

Three secondary or headline metrics need models or packages beyond the rule-based core. None of them is needed to run
the suite's checks.

| Package / model | Version | Where | Used for |
|---|---|---|---|
| `psds_eval` | 0.5.3 | fsd-enrich | intersection-based F1 (PSDS criteria) on the `l4_events` units (`metric_ext/psds_f1.py`) |
| `mweralign` | 1.4.1 | fsd-enrich | mwerSegmenter re-segmentation for MUST-C LongFormTalkTranslation (`metric_ext/longform_st.py`); `-m none` / `cj` tokenisation, so no SentencePiece model is downloaded |
| `unbabel-comet` + torch | 2.2.7 + 2.5.1+cu124 | separate venv `<kit>/.venvs/comet` | COMET-22 headline of the speech-translation units (`metric_ext/comet.py`) |
| `Unbabel/wmt22-comet-da` | snapshot `2760a223ac957f30acfb18c8aa649b01cf1d75f2` | `$HF_HOME/hub/models--Unbabel--wmt22-comet-da/.../checkpoints/model.ckpt` (its `xlm-roberta-large` tokenizer is in `$TRANSFORMERS_CACHE`) | the pinned COMET checkpoint |

**COMET venv.** COMET is kept out of fsd-enrich because installing it there would downgrade transformers. The
aggregator calls it through a subprocess, `<kit>/.venvs/comet/bin/python -m
fsd_eval.metric_ext._comet_worker`, run offline (`HF_HUB_OFFLINE=1`) with batch size 16. To recreate it:

```bash
python3.11 -m venv <kit>/.venvs/comet
<kit>/.venvs/comet/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
<kit>/.venvs/comet/bin/pip install unbabel-comet==2.2.7
HF_HOME=$HF_HOME <kit>/.venvs/comet/bin/python -c \
  "from comet import download_model; download_model('Unbabel/wmt22-comet-da')"
```

**GPU.** COMET runs on CPU by default (about 2.5 min per 1000 segments, using all cores; about 30 s per call on an idle GPU, mostly model loading). `run_eval --comet-gpu auto` picks the idle
GPU with the least memory in use (idle = no compute process, under 500 MiB, under 5% utilisation);
`--comet-gpu N` asks for GPU N. A busy GPU is never shared or preempted, so both fall back to CPU when no GPU is idle.

**G-Eval (optional LLM judge; superseded 2026-11-25 by the local judge below).** `run_eval --llm-judge` added G-Eval coherence / consistency / fluency / relevance
(1-5) to the three summarisation units, judged by `claude-sonnet-5` through the raw Messages API (urllib; no SDK
needed). It needs `ANTHROPIC_API_KEY` and caches judgments in `<out>/geval_cache.jsonl`. It is never computed
without the flag, and never in check_cases.

**Skip flag.** `FSD_EVAL_SKIP_MODEL_METRICS=1` turns off every model-based aggregator: COMET values are reported as
NaN (with `comet22_status` saying why) and G-Eval is not computed. BLEU, chrF, ROUGE and the PSDS F1 still run. Run the
checks with it, so they need neither the COMET venv nor a GPU:

```bash
FSD_EVAL_SKIP_MODEL_METRICS=1 python3 -m fsd_eval.check_cases --all
```

## FENSE and the local G-Eval judge (added 2026-11-25, issues round 2)

Two model-based headlines, by user decision 2026-11-25: **FENSE** for the four captioning units (AudioCaps
ConciseAudioCaptioning, FusionAudio AudioCaptioning, ParaSpeechCaps SpeakingStyleCaptioning, JamendoQA MusicCaptioning)
and **G-Eval with a local Qwen3.5-27B judge** for the three summarisation units (MediaSum Concise / Detailed
SpeechSummarization, Spoken-DREAM SpeechDialogueSummarization). The SPIDEr family and ROUGE stay as secondaries. Neither
model is needed for the checks: with `FSD_EVAL_SKIP_MODEL_METRICS=1` both report NaN (`fense_status`, `geval_status`).

| Package / model | Version | Where | Used for |
|---|---|---|---|
| `aac-metrics` + torch | 0.5.5 + 2.5.1+cu124 (sentence-transformers 5.7.0, transformers 4.57.6, torchmetrics 1.9.0) | separate venv `<kit>/.venvs/fense` | FENSE (`metric_ext/fense.py` -> `_fense_worker.py`) |
| `sentence-transformers/paraphrase-TinyBERT-L6-v2` | revision `68ed8e61dc7009b863c86c2ea2f748e864cd6b34` | `$HF_HOME=$HF_HOME` (sentence-transformers files under `hub/`, BERT weights under `$TRANSFORMERS_CACHE=hf_cache/models/`) | FENSE's Sentence-BERT similarity |
| `echecker_clotho_audiocaps_base.ckpt` | md5 `cecb80558f126601b1d502e4d25de0f1` (aac-metrics checks its SHA-256) | `~/.cache/torch/hub/fense_data/` | FENSE's fluency error checker |
| `Qwen/Qwen3.5-27B` | snapshot `fc05daec18b0a78c049392ed2e771dde82bdf654` (52 GB bf16) | `$HF_HOME/hub/models--Qwen--Qwen3.5-27B` | the G-Eval judge (`metric_ext/geval.py` -> `_geval_worker.py`) |
| torch + transformers | 2.5.1 + 5.18.0 | fsd-enrich (local judge); judge venv `<venvs>/fsd-judge` (for <gpu-host-B>) | running the judge |

**FENSE venv.** Kept apart from fsd-enrich and the COMET venv because aac-metrics upgrades torch / torchmetrics. The
aggregator calls `<kit>/.venvs/fense/bin/python -m fsd_eval.metric_ext._fense_worker` offline
(`HF_HUB_OFFLINE=1`), always on CPU (deterministic; about 1 min per 1000 captions with 8 threads). To recreate it:

```bash
python3.11 -m venv <kit>/.venvs/fense
<kit>/.venvs/fense/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
<kit>/.venvs/fense/bin/pip install aac-metrics==0.5.5
# the SBERT model (once, online), then the error checker
HF_HOME=$HF_HOME TRANSFORMERS_CACHE=$TRANSFORMERS_CACHE \
  <kit>/.venvs/fense/bin/python -c "from sentence_transformers import SentenceTransformer as S; \
  S('sentence-transformers/paraphrase-TinyBERT-L6-v2', revision='68ed8e61dc7009b863c86c2ea2f748e864cd6b34')"
mkdir -p ~/.cache/torch/hub/fense_data && curl -sSfLo ~/.cache/torch/hub/fense_data/echecker_clotho_audiocaps_base.ckpt \
  https://github.com/blmoistawinde/fense/releases/download/V0.1/echecker_clotho_audiocaps_base.ckpt
# smoke test
<kit>/.venvs/fense/bin/python -c "from aac_metrics.functional import fense; \
  print(fense(['a dog barks'], [['a dog is barking']], device='cpu')[0])"
```

Empty or failed outputs are scored FENSE 0 / sbert_sim 0 / a fluency error without a model call. The headline is
FENSE with full-length inputs (2026-11-25 follow-up): standard FENSE truncates texts (SBERT 128 word pieces, error
checker 64), which on the ~300-word JamendoQA descriptions compared the openings only, so the worker raises SBERT's
max_seq_length to 512 (texts beyond that are embedded as sentence chunks of at most 512 word pieces, mean-pooled) and
runs the error checker per sentence (at most 64 word pieces per piece; error probability = max over sentences, threshold
0.9). Identical to standard FENSE for captions under 128 / 64 word pieces. The same worker call also reports standard
truncated FENSE as `fense_std` / `sbert_sim_std` / `fer_std` (aac-metrics `fense`, unchanged) for comparison with
published numbers. No extra model or package is needed. JamendoQA MusicCaptioning is headlined by section-wise FENSE
(`fense_sectioned`: the worker's optional mode `sections`, rule-based sectioning in `metric_ext/fense_sections.py`),
which uses the same two models.

**Local G-Eval judge.** `run_eval --llm-judge` runs Qwen3.5-27B through transformers (`AutoModelForCausalLM`, i.e. the
text-only `Qwen3_5ForCausalLM`; the loader refuses to run if any language-model weight is missing), bf16, chat
template with `enable_thinking=False`, batch size 1, greedy decoding (temperature 0), at most 8 new tokens. Each
judgment's score is G-Eval's probability-weighted score at the first generated 1-5 digit (the five digit probabilities,
renormalised); the greedy integer is the fallback. The 27B needs two 46 GB GPUs (`device_map="auto"`). Judgments are
cached in `<out>/geval_cache.jsonl`, keyed on md5(model | revision | dimension | prompt).

```bash
# on this machine, if two GPUs are idle (auto = the idle GPUs with the least memory in use)
python3 -m fsd_eval.run_eval --pred preds.jsonl --keys MediaSum__ConciseSpeechSummarization --include-draft \
    --llm-judge --judge-gpus auto --out reports/m
# or on <gpu-host-B> over ssh (inputs staged in $FSD_EVAL_JUDGE_STAGE, judge venv below)
python3 -m fsd_eval.run_eval ... --llm-judge --judge-host <gpu-host-B> --judge-gpus 0,1 --out reports/m
```

`--judge-gpus` takes `auto` (default), a list such as `0,1` (used only if every listed GPU is idle), or `cpu` (only for a
small test judge: `FSD_EVAL_JUDGE_MODEL=Qwen/Qwen3.5-9B`). Idle means no compute process, under 500 MiB and under 5%
utilisation; a busy GPU is never shared, so with too few idle GPUs G-Eval is not computed and `geval_status` says why.
`FSD_EVAL_JUDGE_PYTHON` overrides the judge python.

The judge venv for <gpu-host-B> (whose `/home` has no fsd-enrich; `<shared storage>` is shared, so the venv lives there):

```bash
ssh <gpu-host-B>
~/miniconda3/bin/python3.11 -m venv <venvs>/fsd-judge
V=<venvs>/fsd-judge/bin
$V/pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
$V/pip install --no-cache-dir transformers==5.18.0 accelerate==1.15.0 safetensors==0.8.0 tokenizers==0.23.2 \
    huggingface_hub==1.33.0 numpy==1.26.0 Jinja2==3.1.5 sentencepiece==0.2.3
```

Qwen3.5's linear-attention layers run on transformers' torch reference path (flash-linear-attention and causal-conv1d
are not installed), which is slower but exact.


## Model runs (2026-11-25)

### QWEN lane: Qwen2.5-Omni-7B (<gpu-host-A> GPU 6)
- No new venv and no pip install: runs in `<main venv>` (torch 2.5.1+cu124, transformers 5.18.0) unchanged.
  torchvision is absent there, so the adapter builds `Qwen2_5OmniProcessor` with a stub video processor instead of `from_pretrained`.
- Download (HF_HOME=$HF_HOME, unauthenticated): `Qwen/Qwen2.5-Omni-7B` @ ae9e1690543ffd5c0221dc27f79834d0294cba00,
  configs/tokenizer + `model-0000{1..4}-of-00005.safetensors` (~19.9 GB). Shard 5 (talker + token2wav only, 2.4 GB) and `spk_dict.pt` skipped.
- Thinker-only checkpoint view: `$FSD_RUNS_DIR/Qwen2.5-Omni-7B/ckpt_thinker` (symlinks to the cache blobs +
  `model.safetensors.index.json` filtered to `thinker.*` keys).

### AF3 lane (AudioFlamingo3, `nvidia/audio-flamingo-3-hf`)

No install. The lane uses `<main venv>` as is (Python 3.11.4, torch 2.5.1+cu124, transformers 5.18.0)
on <gpu-host-A>, and <gpu-host-B>'s own `<main venv>` (same torch/transformers; no librosa there, so the
parity audio was pre-loaded to .npy on <gpu-host-A>). Weights were already complete in `HF_HOME=$HF_HOME`
(snapshot 7d4bae64); runs use `HF_HUB_OFFLINE=1`, nothing downloaded. The think adapter is not loaded.

### Lane AFN: AudioFlamingo-Next Instruct (`nvidia/audio-flamingo-next-hf`)

- No package installs. Runs in the existing fsd-enrich venv (torch 2.5.1+cu124, transformers 5.18.0,
  `MusicFlamingoForConditionalGeneration`) on <gpu-host-A>.
- Downloaded `nvidia/audio-flamingo-next-hf` (snapshot `5634886e2615c2f587dcf8b93c6edfe9907930ca`, all 12 repo files,
  16.5 GB `model.safetensors`) into `HF_HOME=$HF_HOME` with `huggingface_hub.snapshot_download`.
- fp16-vs-bf16 parity on <gpu-host-B> GPU 1 used the existing `<venvs>/fsd-judge` python
  (same torch 2.5.1 / transformers 5.18.0), read-only; nothing installed into it.

### Lane DESTA: DeSTA2.5-Audio (`DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B`, <gpu-host-A> GPU 7)

- New venv `<venvs>/desta25` (Python 3.11 from `~/miniconda3/bin/python3.11`; usable on <gpu-host-A>
  and <gpu-host-B>, which has the same miniconda path). Versions: torch 2.5.1+cu124, torchaudio 2.5.1+cu124,
  transformers 4.49.0 (the version the checkpoint was saved with), huggingface_hub 0.34.3 (setup.py pin), tokenizers 0.21.0,
  numpy 1.26.0 (the package uses `np.sctypes`, gone in numpy 2), librosa 0.10.1, soundfile 0.12.1, scipy 1.15.0,
  numba 0.60.0, llvmlite 0.43.0, scikit-learn 1.6.0, accelerate 1.3.0, peft 0.14.0, safetensors 0.8.0, pydub 0.25.1,
  whisper_normalizer 1.0.1, lulutils 0.1.0 (git), wheel 0.45.1, and `desta` 0.1.0 editable (`pip install -e --no-deps`)
  from `<venvs>/src/desta25-src` = github.com/kehanlu/DeSTA2.5-Audio @ e9b28ffd (2026-01-23).
- How: <shared storage> small-file writes were ~0.7 s per file, so packages were installed with
  `pip install --no-deps --no-compile --target /tmp/desta25_build/...` (pip cache `<pip cache>`)
  and copied into the venv's site-packages with a 128-way parallel `cp --parents` (/tmp/desta25_build/pcopy.sh).
  The venv was created with an interrupted ensurepip, so `bin/activate*` were written from a fresh local venv with the
  path substituted; pip 23.1.2 + setuptools 65.5 are in the venv.
- Downloads (unauthenticated, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, into `$HF_HOME/hub`):
  `DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B` @ 1427f872 (config.json, generation_config.json, model.safetensors 0.53 GB) and
  `DeSTA-ntu/Llama-3.1-8B-Instruct` @ eec9276a (configs, tokenizer, chat template, 4 safetensors shards, 16.1 GB).
  Downloaded by explicit revision, so `refs/main` was written by hand for both repos (offline lookup needs it).
  `openai/whisper-large-v3` was already cached.
- silero-vad (DeSTA's speech check, loaded through torch.hub): the cached `snakers4_silero-vad_master` (v6.2.3) was copied
  to `<venvs>/desta25_torchhub` so both hosts use the same VAD; the adapter sets torch.hub's dir there.
- The adapter sets HF_HOME / HF_HUB_CACHE / TRANSFORMERS_CACHE to `.../hf_cache/hub` inside its process (the package
  passes `os.getenv("HF_HOME")` as `cache_dir`), plus `HF_HUB_OFFLINE=1`.

### KIMI lane (Kimi-Audio-7B-Instruct, <gpu-host-B>)

- Conda env (Python 3.10.22, from <gpu-host-B> `~/miniconda3`, `CONDA_PKGS_DIRS=<conda pkgs>`):
  `<venvs>/kimi`. Installer: `<third_party>/install.sh`; freeze:
  `<third_party>/pip_freeze.txt`.
  - torch 2.6.0+cu124, torchaudio 2.6.0+cu124 (pytorch cu124 index; runs on driver 535 / CUDA 12.2 via minor-version compat).
  - flash-attn 2.7.4.post1, prebuilt wheel `flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl`
    (Dao-AILab GitHub release; no compile).
  - Kimi-Audio `requirements.txt` minus torch/flash_attn, with transformers pinned to 4.51.3 (repo leaves it unpinned;
    remote code targets 4.4x). deepspeed 0.16.9, librosa 0.11.0, soundfile 0.14.0, openai-whisper 20250625.
- Code: `git clone --recursive https://github.com/MoonshotAI/Kimi-Audio` -> `<third_party>/Kimi-Audio`
  (commit 349251e, 2025-06-03; Matcha-TTS submodule dd9105b). Not pip-installed; the adapter puts it on sys.path.
- Weights (HF_HOME=$HF_HOME): `moonshotai/Kimi-Audio-7B-Instruct` @ 9a82a84 without
  `audio_detokenizer/*` and `vocoder/*` (~23.6 GB instead of 42.6 GB); `THUDM/glm-4-voice-tokenizer` @ a5f2404 (1.46 GB).
- Eval inputs on <gpu-host-B> (its /home is not shared): read-only copy of `eval/tasks`, `units.json`, `models/harness`,
  `models/adapters/kimi.py` and `summary/audio_load.py` in
  `$FSD_RUNS_DIR/Kimi-Audio-7B-Instruct/mirror/`, exposed through two symlinks on <gpu-host-B>:
  `<project>/{eval,summary}` -> the mirror (so `common.EVAL` paths resolve unchanged).
  Tasks verified identical (md5 of the concatenated eval.jsonl files 1e200b0b...).

### 2026-11-28: <gpu-host-B> add-on folder (unused)
- `<venvs>/l40_extra` was installed with `pip --target`: librosa 0.10.1, pillow 11.1.0, numba 0.60.0, soxr 0.5.0.post1 and their deps, constrained to the L40 fsd-enrich freeze (`<venvs>/l40_fsd_freeze.txt`).
- It was meant for running Qwen, AF3 and AF-Next on the L40s via `PYTHONPATH`. The user kept the original plan instead (the L40s take DeSTA shards after Kimi), so nothing uses this folder. It is left in place; the user decides whether to remove it.

## Model runs round 2 (2026-11-29)

### QWEN3 lane: Qwen3-Omni-30B-A3B-Instruct (<gpu-host-A> GPUs 0-3)
- No new venv and no pip install: fsd-enrich as is (torch 2.5.1+cu124, transformers 5.18.0, accelerate 1.15.0).
  torchvision is absent; the adapter stubs the image/video sub-processors (same trick as `adapters/qwen.py`).
- Download (unauthenticated, `HF_HOME=$HF_HOME`): `Qwen/Qwen3-Omni-30B-A3B-Instruct` @
  `26291f793822fb6be9555850f06dfe95f2d7e695`, configs/tokenizer (`*.json`, `*.txt`, `*.jinja`) + shards 1-13 (~65 GB).
  Shards 14-15 (talker / code2wav only) were skipped.
- Thinker-only view: `$FSD_RUNS_DIR/Qwen3-Omni-30B-A3B-Instruct/ckpt_thinker` (symlinks + an
  index filtered to `thinker.*`).

### COVO lane: Covo-Audio-Chat (<gpu-host-A> GPUs 6-7)
- No new venv and no pip install: fsd-enrich as is (Python 3.11.4, torch 2.5.1+cu124, torchaudio 2.5.1,
  transformers 5.18.0). The remote code runs under 5.18 after three in-process fixes in `models/adapters/covo.py`
  (config passed explicitly, `_supports_sdpa`, mel-filter path); nothing in site-packages or the snapshot is edited.
- Download (unauthenticated, `HF_HOME=$HF_HOME`): `tencent/Covo-Audio-Chat` @
  `eea9ecc9e420a5c5941ecbeb6c455f102625e2f6`, everything except `token2wav/` (16.8 GB: 4 bf16 shards, configs,
  tokenizer, remote code, `assets/mel_filters.npz`). The 1.86 GB speech decoder was skipped (text output only).
  Licence: custom "License Terms of Covo-Audio", academic use only.

### MOSS lane: MOSS-Audio-8B-Instruct (<gpu-host-A> GPUs 4-5)
- New venv `<venvs>/moss`: Python 3.11.4 (`~/miniconda3/bin/python3.11 -m venv --without-pip`,
  so the venv has no pip of its own). Packages were installed with fsd-enrich's pip
  (`pip install --no-compile --target /tmp/moss_build/sp`, `PIP_CACHE_DIR=<pip cache>`, extra index
  `https://download.pytorch.org/whl/cu124`) and copied into the venv's site-packages with a parallel `cp --parents`
  (`/tmp/moss_build/pcopy.sh`; <shared storage> small-file writes are slow). File lists and sizes checked against the build dir.
  Versions: torch 2.5.1+cu124, torchaudio 2.5.1+cu124, triton 3.1.0, transformers 4.57.1 (the repo pin; 5.x breaks the
  model code), tokenizers 0.22.2, huggingface-hub 0.36.2, accelerate 1.15.0, safetensors 0.8.0, numpy 2.0.2, scipy 1.17.1,
  librosa 0.10.2.post1, numba 0.60.0, llvmlite 0.43.0, soundfile 0.14.0, soxr 1.2.0, tiktoken 0.14.0, einops 0.8.2,
  scikit-learn 1.9.1 (librosa dep), plus their dependencies. Not installed: torchcodec, flash-attn, gradio/streamlit
  (only the repo's demo app uses them).
  The pin to torch 2.5.1+cu124 instead of the repo's 2.9.1+cu128 is because the driver is CUDA 12.4.
- Model code: GitHub `OpenMOSS/MOSS-Audio` @ `66326e6e0db34f036c86a76ba005efa4830c69dd` (2026-09-06), fetched with a
  shallow `git fetch` (a full clone failed with an HTTP/2 framing error), and the code files copied to
  `<venvs>/src/moss-audio-66326e6e` (`src/`, `infer.py`, `pyproject.toml`, docs; no assets).
  The adapter puts that directory on `sys.path`. The failed clone left an empty
  `<venvs>/src/moss-audio-src/` (not deleted).
- Weights (unauthenticated, `HF_HOME=$HF_HOME`): `OpenMOSS-Team/MOSS-Audio-8B-Instruct` @
  `d4dc5a6d8cd79b43dcd82884c75e303b1ecd016d`, the full repo snapshot: 4 safetensors shards (18.1 GB), configs, tokenizer,
  plus the README's `assets/` images (a few MB, downloaded by mistake with the snapshot).
- First imports from the new venv wrote `__pycache__` files onto <shared storage> (about 15 min, once).
- 2026-11-29 21:00 CT, approved by the orchestrator: the thinker files (shards 1-13 + configs, 61 GB) are copied with
  `cp -L` to the tmpfs `/dev/shm/fsd_qwen3omni/` (script `.../Qwen3-Omni-30B-A3B-Instruct/tools/stage_shm.sh`;
  sizes verified against the blobs; HF cache untouched). The adapter loads from there (27 s instead of >2.5 h over
  NFS) and writes a `thinker.*`-filtered `model.safetensors.index.json` beside the copied full index. The copy is
  lost on reboot; rerun the script to restore it. Kept until the orchestrator decides.

### Lane B, 2026-12-03: G-Eval judge on <gpu-host-A> (fp16)
- No install. The judge runs locally on <gpu-host-A> in fsd-enrich (torch 2.5.1+cu124, transformers 5.18.0, the same
  versions as the <gpu-host-B> judge venv; driver 550 / CUDA 12.4), `--judge-host` unset. The fsd-judge venv also works
  here (its base python `~/miniconda3/bin/python3.11` exists on <gpu-host-A>) but is not needed.
- Turing has no native bf16, so the judge runs in fp16 through a lane copy of the worker
  (`models/lanes/laneb_geval/_geval_worker_rtx.py`, dtype from `FSD_GEVAL_DTYPE`) driven by
  `models/lanes/laneb_geval/run_geval_rtx.py`, which runs `fsd_eval.run_eval` unchanged with `geval.WORKER` and
  `geval.HUB` swapped in-process. fp16 vs L40 bf16 parity on 60 items: per-item mean |d| 0.005, per-model shift <= 0.006
  (details in `models/lanes/LANEB_20261203.md`). Cache records written this way carry `judge_dtype: float16`.
- The judge snapshot (55.6 GB) is copied with `cp -L` to the tmpfs
  `/dev/shm/fsd_geval_hub/models--Qwen--Qwen3.5-27B/snapshots/fc05daec18b0a78c049392ed2e771dde82bdf654/` (same
  revision dir name, so cache keys are unchanged; byte sizes checked). NFS reads ran at ~80 MB/s. Lost on reboot;
  kept until the orchestrator decides.

### Qwen API pilot, 2026-12-07: openai SDK in fsd-enrich
- `pip install openai` in fsd-enrich: added openai 3.66.0 and jiter 0.19.0; dry run showed no other package changed.
  Used by `models/adapters/qwen_api.py` (Alibaba Cloud Model Studio, OpenAI-compatible endpoint).

## Model runs round 3 (2026-12-07)

### STEPAUDIO_R1 lane: Step-Audio-R1.1 (`stepfun-ai/Step-Audio-R1.1`)
- New venv `<venvs>/stepaudio`: Python 3.11.4 (`~/miniconda3/bin/python3.11 -m venv`; its pip was
  then upgraded to 26.3). Packages were installed with the base python's pip into a local dir
  (`pip install --no-compile --target /tmp/stepaudio_build/sp`, `PIP_CACHE_DIR=<pip cache>`, extra
  index `https://download.pytorch.org/whl/cu129`) and copied into the venv's site-packages in parallel
  (`fsd_eval_runs/Step-Audio-R1.1/logs/{build_target,pcopy}.sh`; 44,608 files, names and sizes checked against the build
  dir; 4 files with spaces in their names copied by hand). Console scripts are in `venvs/stepaudio/sp_bin/` (not on PATH).
- vLLM = StepFun's fork, the official inference path: `github.com/stepfun-ai/vllm` branch `feat/step-audio-support` @
  `484a5a5a5b478858ce8b091fbfe201c0fbaae08f` (2026-03-10). It is upstream vLLM main `006aea17d7de` plus 2 commits that
  touch 20 python files only. Installed as: the upstream precompiled wheel for that exact base commit
  (`wheels.vllm.ai/006aea17.../vllm-0.17.0rc1.dev202+g006aea17d-cp38-abi3-manylinux_2_31_x86_64.whl`, cu129; this is
  what the fork's README `VLLM_USE_PRECOMPILED=1 pip install -e .` resolves to), then the fork's 20 changed files copied
  over it (the upstream versions of the 12 replaced files are kept next to them as `*.upstream_006aea17`).
  Docker (the README's first choice) is not available to us (no docker group).
- Versions: torch 2.10.0+cu129, torchaudio 2.10.0+cu129, torchvision 0.25.0+cu129, triton 3.6.0, transformers 4.57.6,
  vllm 0.17.0rc1.dev202+g006aea17d (+fork files), flashinfer-python 0.6.4, xgrammar 0.1.29, librosa 0.11.0, soundfile,
  soxr. CUDA 12.9 user-space on the CUDA 12.4 driver (550) works through minor-version compatibility: checked on
  <gpu-host-A> with a cuBLAS fp16 matmul, a Triton kernel and vLLM's `_C` rms_norm (sm_75 is in torch's arch list).
- Weights (unauthenticated, `HF_HOME=$HF_HOME`): `stepfun-ai/Step-Audio-R1.1` @
  `8abb296c09123345b09de57dbc2830b6a12134b1`, the full repo minus README/.gitattributes: 7 safetensors shards
  (66.97 GB bf16, sizes checked against the Hub), configs, tokenizer, remote code.
