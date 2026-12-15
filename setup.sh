#!/usr/bin/env bash
# fsd-eval-kit setup: creates the venvs and downloads the metric models.
#
#   ./setup.sh                 main venv only (rule-based scoring + harness + audio reader)
#   ./setup.sh --comet         + COMET-22 side venv and checkpoint (speech-translation headline)
#   ./setup.sh --fense         + FENSE side venv, SBERT and error-checker models (captioning headline)
#   ./setup.sh --models        + torch/transformers in the main venv (model adapters, local G-Eval judge)
#   ./setup.sh --api           + google-genai / openai in the main venv (API adapters)
#   ./setup.sh --all           all of the above
#   ./setup.sh --release       also download the test release from Hugging Face into ./release (needs FSD_HF_REPO,
#                              about 157 GiB; add FSD_RELEASE_ROWS_ONLY=1 for the eval rows and tools only)
#
# Environment: PYTHON (default python3.11), FSD_VENVS (default ./.venvs), HF_HOME (default ~/.cache/huggingface),
# TORCH_INDEX (default https://download.pytorch.org/whl/cu124).
set -euo pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3.11}"
VENVS="${FSD_VENVS:-$KIT/.venvs}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
DO_COMET=0; DO_FENSE=0; DO_MODELS=0; DO_API=0; DO_RELEASE=0
for a in "$@"; do
  case "$a" in
    --comet) DO_COMET=1 ;;
    --fense) DO_FENSE=1 ;;
    --models) DO_MODELS=1 ;;
    --api) DO_API=1 ;;
    --release) DO_RELEASE=1 ;;
    --all) DO_COMET=1; DO_FENSE=1; DO_MODELS=1; DO_API=1 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

say() { printf '\n== %s\n' "$*"; }
command -v "$PYTHON" >/dev/null || { echo "need $PYTHON (Python 3.11); set PYTHON=..." >&2; exit 1; }
mkdir -p "$VENVS"

# ---------------------------------------------------------------- main venv
say "main venv: $VENVS/main"
[ -x "$VENVS/main/bin/python" ] || "$PYTHON" -m venv "$VENVS/main"
M="$VENVS/main/bin"
"$M/pip" install -q --upgrade pip
"$M/pip" install -q -r "$KIT/requirements-core.txt"
"$M/python" -m spacy download en_core_web_sm-3.8.0 --direct -q 2>/dev/null || "$M/python" -m spacy download en_core_web_sm

# SPICE (pycocoevalcap) needs Java 11 and Stanford CoreNLP 3.6.0 jars; fetched from Maven Central, SHA-1 checked
if command -v java >/dev/null; then
  java -version 2>&1 | head -1
else
  echo "WARNING: no java on PATH. METEOR and SPICE (caption metrics) need OpenJDK 11; install it (e.g. apt install openjdk-11-jre-headless)."
fi
L="$("$M/python" -c 'import os, pycocoevalcap.spice.spice as s; print(os.path.join(os.path.dirname(s.__file__), "lib"))')"
B=https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0
fetch_jar() {  # name sha1
  if [ ! -s "$L/$1" ] || ! echo "$2  $L/$1" | sha1sum -c --quiet - 2>/dev/null; then
    echo "downloading $1"
    curl -sSfLo "$L/$1" "$B/$1"
    echo "$2  $L/$1" | sha1sum -c --quiet -
  fi
}
fetch_jar stanford-corenlp-3.6.0.jar        078d130323856e71e4223ab4962a3f86bc98bd8a
fetch_jar stanford-corenlp-3.6.0-models.jar e23de94a12edac0dd04dc67db94d18d8982b516f

if [ "$DO_MODELS" = 1 ]; then
  say "model runner packages (torch 2.5.1, transformers 5.18.0) in the main venv"
  "$M/pip" install -q torch==2.5.1 torchaudio==2.5.1 --index-url "$TORCH_INDEX"
  "$M/pip" install -q -r "$KIT/requirements-models.txt"
  echo "Per-model notes (weights, extra venvs for Kimi-Audio, DeSTA2.5, MOSS-Audio, Step-Audio-R1.1): docs/MODELS.md"
fi
if [ "$DO_API" = 1 ]; then
  say "API adapter packages"
  "$M/pip" install -q -r "$KIT/requirements-api.txt"
fi

# ---------------------------------------------------------------- COMET-22
if [ "$DO_COMET" = 1 ]; then
  say "COMET venv: $VENVS/comet"
  [ -x "$VENVS/comet/bin/python" ] || "$PYTHON" -m venv "$VENVS/comet"
  C="$VENVS/comet/bin"
  "$C/pip" install -q --upgrade pip
  "$C/pip" install -q torch==2.5.1 --index-url "$TORCH_INDEX"
  "$C/pip" install -q -r "$KIT/requirements-comet.txt"
  # pinned checkpoint + the xlm-roberta-large tokenizer COMET loads with it (both into the HF cache)
  "$C/python" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('Unbabel/wmt22-comet-da', revision='2760a223ac957f30acfb18c8aa649b01cf1d75f2')
from comet import load_from_checkpoint
import os, glob
from huggingface_hub.constants import HF_HUB_CACHE
ck = os.path.join(HF_HUB_CACHE, 'models--Unbabel--wmt22-comet-da', 'snapshots',
                  '2760a223ac957f30acfb18c8aa649b01cf1d75f2', 'checkpoints', 'model.ckpt')
load_from_checkpoint(ck)   # fetches the tokenizer once, online
print('COMET checkpoint ready:', ck)
PY
fi

# ---------------------------------------------------------------- FENSE
if [ "$DO_FENSE" = 1 ]; then
  say "FENSE venv: $VENVS/fense"
  [ -x "$VENVS/fense/bin/python" ] || "$PYTHON" -m venv "$VENVS/fense"
  F="$VENVS/fense/bin"
  "$F/pip" install -q --upgrade pip
  "$F/pip" install -q torch==2.5.1 --index-url "$TORCH_INDEX"
  "$F/pip" install -q -r "$KIT/requirements-fense.txt"
  "$F/python" -c "from sentence_transformers import SentenceTransformer as S; \
S('sentence-transformers/paraphrase-TinyBERT-L6-v2', revision='68ed8e61dc7009b863c86c2ea2f748e864cd6b34')"
  E="$HOME/.cache/torch/hub/fense_data/echecker_clotho_audiocaps_base.ckpt"
  mkdir -p "$(dirname "$E")"
  [ -s "$E" ] || curl -sSfLo "$E" https://github.com/blmoistawinde/fense/releases/download/V0.1/echecker_clotho_audiocaps_base.ckpt
  echo "cecb80558f126601b1d502e4d25de0f1  $E" | md5sum -c --quiet -
  "$F/python" -c "from aac_metrics.functional import fense; print('FENSE smoke test:', float(fense(['a dog barks'], [['a dog is barking']], device='cpu')[0]['fense']))"
fi

# ---------------------------------------------------------------- release download
if [ "$DO_RELEASE" = 1 ]; then
  : "${FSD_HF_REPO:?set FSD_HF_REPO=<org>/<dataset repo>}"
  say "downloading $FSD_HF_REPO into $KIT/release"
  if [ "${FSD_RELEASE_ROWS_ONLY:-0}" = 1 ]; then
    "$M/hf" download "$FSD_HF_REPO" --repo-type dataset --local-dir "$KIT/release" --include "_rows/eval/*" "_tools/*" "README.md" "SHA256SUMS*"
  else
    "$M/hf" download "$FSD_HF_REPO" --repo-type dataset --local-dir "$KIT/release"
  fi
fi

say "done"
echo "Activate:   source $VENVS/main/bin/activate"
echo "Self-check: python -m fsd_eval.selftest     (see README.md)"
