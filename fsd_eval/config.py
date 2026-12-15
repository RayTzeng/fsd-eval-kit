"""One place for every path the kit uses. Each value comes from an environment variable, else a default under the
kit folder. Nothing here is required for plain rule-based scoring except FSD_EVAL_ROOT.

| Variable              | Default                                  | What it is |
|-----------------------|------------------------------------------|------------|
| FSD_RELEASE           | <kit>/release                            | local copy of the Hugging Face test release (pack folders, _rows/, _tools/) |
| FSD_EVAL_ROOT         | $FSD_RELEASE/_rows/eval                  | folder holding tasks/<Dataset>__<Task>/{eval.jsonl,task_eval.json} |
| FSD_AUDIO_PACKS       | $FSD_RELEASE if it has pack folders      | read audio straight from the tar shards (in-place mode); used by release_tools/audio_store.py |
| FSD_AUDIO_ROOT        | (unset)                                  | or: a folder where every shard was extracted (extracted mode) |
| FSD_RUNS_DIR          | <kit>/runs                               | model outputs written by models/harness/run.py |
| FSD_REPORTS_DIR       | <kit>/reports                            | scored reports written by models/score_runs.py |
| FSD_VENVS             | <kit>/.venvs                             | the side venvs made by setup.sh (comet, fense, per-model) |
| FSD_MODEL_VIEWS       | <kit>/model_views                        | thinker-only symlink views some adapters create from the HF cache |
| FSD_COMET_PYTHON      | $FSD_VENVS/comet/bin/python              | python of the COMET-22 venv |
| FSD_COMET_CKPT        | resolved from the HF cache               | Unbabel/wmt22-comet-da checkpoint (model.ckpt) at the pinned revision |
| FSD_AAC_PYTHON        | $FSD_VENVS/fense/bin/python              | python of the aac-metrics (FENSE) venv |
| FSD_EVAL_JUDGE_PYTHON | sys.executable                           | python that runs the local G-Eval judge |
| FSD_EVAL_JUDGE_STAGE  | $FSD_REPORTS_DIR/_judge_stage            | staging folder for remote (--judge-host) judge runs; must be visible on that host |
| FSD_SPICE_CACHE       | ~/.cache/fsd_eval/spice                  | SPICE result cache (only speeds up re-runs) |
| HF_HOME               | the Hugging Face default (~/.cache/huggingface) | model cache for COMET / FENSE / judge / model adapters |
"""
import os

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(name, default):
    v = os.environ.get(name, '').strip()
    return os.path.abspath(os.path.expanduser(v)) if v else default


RELEASE = _env('FSD_RELEASE', os.path.join(KIT, 'release'))
EVAL_ROOT = _env('FSD_EVAL_ROOT', os.path.join(RELEASE, '_rows', 'eval'))
RUNS_DIR = _env('FSD_RUNS_DIR', os.path.join(KIT, 'runs'))
REPORTS_DIR = _env('FSD_REPORTS_DIR', os.path.join(KIT, 'reports'))
VENVS = _env('FSD_VENVS', os.path.join(KIT, '.venvs'))
MODEL_VIEWS = _env('FSD_MODEL_VIEWS', os.path.join(KIT, 'model_views'))
COMET_PY = _env('FSD_COMET_PYTHON', os.path.join(VENVS, 'comet', 'bin', 'python'))
AAC_PY = _env('FSD_AAC_PYTHON', os.path.join(VENVS, 'fense', 'bin', 'python'))
SPICE_CACHE = _env('FSD_SPICE_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'fsd_eval', 'spice'))
JUDGE_STAGE = _env('FSD_EVAL_JUDGE_STAGE', os.path.join(REPORTS_DIR, '_judge_stage'))
UNITS = os.path.join(KIT, 'fsd_eval', 'data', 'units.json')
APPROVED = os.path.join(KIT, 'approved_sets.txt')
RELEASE_TOOLS = os.path.join(KIT, 'release_tools')


def hf_home():
    """HF_HOME if set, else the Hugging Face default."""
    return os.environ.get('HF_HOME') or os.path.join(os.path.expanduser('~'), '.cache', 'huggingface')


def hf_hub():
    return os.environ.get('HF_HUB_CACHE') or os.path.join(hf_home(), 'hub')


def eval_dir():
    """EVAL_ROOT with a trailing slash (the scorer builds paths as EVAL + 'tasks/<key>/...')."""
    return EVAL_ROOT.rstrip('/') + '/'


def setup_audio_env():
    """Point release_tools/audio_store.py at the release if the user set neither FSD_AUDIO_PACKS nor FSD_AUDIO_ROOT."""
    if not os.environ.get('FSD_AUDIO_PACKS') and not os.environ.get('FSD_AUDIO_ROOT') and os.path.isdir(RELEASE):
        os.environ['FSD_AUDIO_PACKS'] = RELEASE


def approved_sets(path=None):
    """The frozen list of approved eval sets (approved_sets.txt; '#' lines are comments)."""
    with open(path or APPROVED, encoding='utf-8') as fh:
        return [l.strip() for l in fh if l.strip() and not l.startswith('#')]
