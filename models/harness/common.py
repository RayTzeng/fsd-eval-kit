"""Shared pieces of the model-eval harness (2026-11-25 run; see eval/models/PLAN.md).

Every model lane imports this module. It provides:
- item selection: per-unit md5 order, so pass 1 (first 100) is a prefix of pass 2 (first 200);
- audio loading through release_tools/audio_load.py, at 16 kHz mono unless an adapter asks otherwise;
- prompt segmentation: question text interleaved with audio slots, or the concatenated single-audio form;
- the output record schema, a resumable writer, think-block stripping, and the idle-GPU guard.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time

# Kit: paths from fsd_eval/config.py (environment variables with defaults). EVAL = the release eval rows
# (FSD_EVAL_ROOT, default <kit>/release/_rows/eval/); audio through the release loader in release_tools/, which reads
# keys from the tar shards (FSD_AUDIO_PACKS) or an extracted folder (FSD_AUDIO_ROOT).
_KIT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _KIT)
from fsd_eval import config  # noqa: E402

config.setup_audio_env()
sys.path.insert(0, config.RELEASE_TOOLS)
import audio_load  # noqa: E402

EVAL = config.eval_dir()

SR = 16000
TAG = re.compile(r'<audio_(\d+)>')
# 2: tagged multi-audio questions label each clip "Audio k: " where its tag stands (2026-11-25, QWEN lane finding:
#    2,801 tagged pass-1 items refer to clips by number, 134 with tags out of order). Records carry seg_version.
SEG_VERSION = 2


def md5(s):
    return hashlib.md5(s.encode('utf-8')).hexdigest()


def max_new_tokens(gold):
    """Generation budget from the gold length: room for the answer plus some preamble; at least 256, at most 3072."""
    g = gold if isinstance(gold, str) else json.dumps(gold, ensure_ascii=False)
    n = max(len(g.split()), len(re.findall(r'[぀-ヿ㐀-鿿가-힯]', g)))
    return int(min(3072, max(256, 3 * n + 128)))


def load_audios(item, sr=SR, mono=True):
    """One float32 array per audio slot of the item (crop / concat / gain per the audio_load spec)."""
    out = []
    for e in item['audio']:
        x = audio_load.load(e, sr=sr)
        if mono and x.ndim == 2:
            x = x.mean(axis=0)
        out.append(x.astype('float32'))
    return out


def segments(question, n_audio):
    """The prompt as a list of ('text', str) and ('audio', k) parts, k 0-based.
    Tagged questions are split at their <audio_k> tags (each tag appears once); with 2+ clips each tag becomes
    'Audio k: ' + the clip (SEG_VERSION 2), so the clip numbers the question uses are named. An untagged question gets its audio
    first: a single clip as is, several clips each labelled 'Audio k:'."""
    if TAG.search(question):
        parts, pos = [], 0
        for m in TAG.finditer(question):
            if m.start() > pos:
                parts.append(('text', question[pos:m.start()]))
            if n_audio > 1:
                parts.append(('text', 'Audio %s: ' % m.group(1)))
            parts.append(('audio', int(m.group(1)) - 1))
            pos = m.end()
        if pos < len(question):
            parts.append(('text', question[pos:]))
        seen = {k for t, k in parts if t == 'audio'}
        missing = [k for k in range(n_audio) if k not in seen]
        if missing:   # defensive: a slot the text never names goes first, labelled
            pre = []
            for k in missing:
                pre += [('text', 'Audio %d: ' % (k + 1)), ('audio', k), ('text', '\n')]
            parts = pre + parts
        return parts
    if n_audio == 1:
        return [('audio', 0), ('text', question)]
    parts = []
    for k in range(n_audio):
        parts += [('text', 'Audio %d: ' % (k + 1)), ('audio', k), ('text', '\n')]
    return parts + [('text', question)]


def concat_form(question, audios, gap=1.0, sr=SR):
    """Single-audio form for models that take one clip: the clips joined in order with `gap` s of silence, and the
    question rewritten so every <audio_k> tag reads 'Audio k', after a note on how the clips are laid out."""
    import numpy as np
    if len(audios) == 1:
        return TAG.sub('the audio', question), audios[0]
    sil = np.zeros(int(round(gap * sr)), dtype='float32')
    joined = [audios[0]]
    for a in audios[1:]:
        joined += [sil, a]
    note = ('The recording contains %d clips played one after another, separated by %g second%s of silence. '
            'Audio 1 is the first clip, Audio 2 the second%s.\n'
            % (len(audios), gap, '' if gap == 1 else 's', ', and so on' if len(audios) > 2 else ''))
    return note + TAG.sub(lambda m: 'Audio ' + m.group(1), question), np.concatenate(joined)


THINK = re.compile(r'<think>.*?</think>\s*', re.S)


def strip_think(text):
    """Remove reasoning blocks before scoring; an unclosed <think> leaves nothing scorable after it."""
    if text is None:
        return None
    t = THINK.sub('', text)
    if '<think>' in t:
        t = t.split('<think>')[0]
    return t.strip()


def manifest(pass_no, keys=None):
    """Items of pass 1 (positions 0-99 in md5 order per unit), pass 2 (100-199) or pass 3 (200 onward: the rest of the
    full set, user 2026-11-26 "run the full-set evaluation ... after finishing the 200-samples set")."""
    lo, hi = {1: (0, 100), 2: (100, 200), 3: (200, None)}[pass_no]
    U = sorted(d for d in os.listdir(EVAL + 'tasks') if os.path.exists(EVAL + 'tasks/%s/eval.jsonl' % d))
    for k in U:
        if keys and k not in keys:
            continue
        its = [json.loads(l) for l in open(EVAL + 'tasks/%s/eval.jsonl' % k, encoding='utf-8')]
        its.sort(key=lambda it: md5(it['eval_id']))
        for it in its[lo:hi]:
            yield dict(eval_id=it['eval_id'], key=k, question=it['question'], audio=it['audio'],
                       max_new_tokens=max_new_tokens(it['gold']),
                       dur=sum(a.get('loaded_duration') or 0 for a in it['audio']))


class Writer:
    """Append-only jsonl; done() gives the eval_ids already answered (records with an error are retried)."""

    def __init__(self, path, redo_tagged=None):
        """redo_tagged: eval_ids of tagged multi-audio items whose records from before SEG_VERSION 2 are redone
        (the new record is appended; readers keep the LAST record per eval_id)."""
        self.path = path
        self.redo_tagged = redo_tagged or set()
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def done(self):
        ids = set()
        if os.path.exists(self.path):
            for l in open(self.path, encoding='utf-8'):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if r.get('error') is None and not (self.redo_tagged and r.get('seg_version', 1) < SEG_VERSION
                                                   and r['eval_id'] in self.redo_tagged):
                    ids.add(r['eval_id'])
        return ids

    def write(self, rec):
        with open(self.path, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()


def record(item, model, variant, prediction, raw=None, error=None, t=None, **meta):
    return dict(eval_id=item['eval_id'], key=item['key'], model=model, variant=variant, prediction=prediction,
                raw=raw if raw is not None else prediction, error=error, seconds=t,
                n_audio=len(item['audio']), seg_version=SEG_VERSION, audio_sec=round(item['dur'], 3), at=time.strftime('%Y-%m-%dT%H:%M:%S'),
                **meta)


def gpu_idle(idx, max_mib=1500):
    """True when GPU idx (this host) runs no compute process and uses under max_mib MiB. Never share a busy GPU."""
    q = subprocess.run(['nvidia-smi', '-i', str(idx), '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True).stdout.strip()
    apps = subprocess.run(['nvidia-smi', '-i', str(idx), '--query-compute-apps=pid', '--format=csv,noheader'],
                          capture_output=True, text=True).stdout.strip()
    return bool(q) and int(q.split()[0]) < max_mib and not apps


def gpu_free_mib(idx):
    """Free memory (MiB) on GPU idx of this host, or 0 if nvidia-smi fails."""
    q = subprocess.run(['nvidia-smi', '-i', str(idx), '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True).stdout.strip()
    try:
        return int(q.split()[0])
    except (ValueError, IndexError):
        return 0


def item_seed(eval_id, base=0):
    return (int(md5(eval_id)[:8], 16) + base) % (2 ** 31)
