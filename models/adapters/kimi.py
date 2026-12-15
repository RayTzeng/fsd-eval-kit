"""Kimi-Audio-7B-Instruct adapter (lane KIMI; see eval/models/PLAN.md and MODEL_FACTS.md section 6).

Official stack: MoonshotAI/Kimi-Audio `kimia_infer` (commit 349251e), its own conda env (docs/MODELS.md)
(Python 3.10, torch 2.6.0+cu124, flash-attn 2.7.4.post1, transformers 4.51.3). bf16, text-only output, no detokenizer.

Prompt: Kimi has no system role, so the whole prompt is one user turn built from common.segments(question, n_audio):
each ('text', s) part becomes a user text message and each ('audio', k) part a user audio message (consecutive
same-role messages merge in KimiAPromptManager.get_prompt). Several clips = several audio messages: the official
multi-message path, which Moonshot does not test for more than one audio.

The 16 kHz mono arrays from the harness are written to per-process scratch wavs (float32, 16 kHz, overwritten every
item) because kimia_infer takes audio paths; librosa reloads them at 16 kHz, so the samples are unchanged.

Generation: the model card's sampling_params (text greedy: text_temperature 0, text_top_k 5, no text repetition
penalty; the audio-stream settings are inert in text mode), max_new_tokens = item['max_new_tokens'].
Context: max_position_embeddings 8192. If prompt + max_new_tokens would exceed it, the generation budget is first
cut (never below max(256, item budget // 2)), then the longest clips are trimmed at their ends; the removed
seconds go to meta.truncated_sec. With the current suite (max 463 s) nothing is trimmed.
"""
# --- fsd-eval-kit: kit root on sys.path, paths from fsd_eval/config.py (environment variables with defaults)
import os as _os  # noqa: E402
import sys as _sys  # noqa: E402
_KIT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
for _p in (_os.path.join(_KIT, 'models', 'harness'), _KIT):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
from fsd_eval import config as _cfg  # noqa: E402
# ---
import math
import os
import re
import sys

import numpy as np
import soundfile as sf
import torch

KIMI_REPO = _os.environ.get('KIMI_AUDIO_REPO') or _os.path.join(_KIT, 'third_party', 'Kimi-Audio')   # github.com/MoonshotAI/Kimi-Audio @ 349251e
MODEL_ID = 'moonshotai/Kimi-Audio-7B-Instruct'
MODEL_REV = '9a82a84c37ad9eb1307fb6ed8d7b397862ef9e6b'
CTX = 8192
FPS = 12.5            # audio tokens per second (GLM-4-Voice tokens; Whisper features pooled to the same rate)
SR = 16000
MONO = True

NAME = 'Kimi-Audio-7B-Instruct'
VARIANTS = {'main': 'kimia_infer official stack, bf16, text-only output; one user turn, text and audio messages '
                    'interleaved per common.segments (several audio messages for multi-clip items)'}

SPECIAL = re.compile(r'<\|im_[A-Za-z0-9_]*\|>')   # e.g. a trailing <|im_msg_end|> the text stream can emit before EOS

GEN = dict(audio_temperature=0.8, audio_top_k=10, text_temperature=0.0, text_top_k=5,
           audio_repetition_penalty=1.0, audio_repetition_window_size=64,
           text_repetition_penalty=1.0, text_repetition_window_size=16)


def _model_path():
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL_ID, revision=MODEL_REV, ignore_patterns=['audio_detokenizer/*', 'vocoder/*'])


def load(device, variant):
    if KIMI_REPO not in sys.path:
        sys.path.insert(0, KIMI_REPO)
    import tqdm as _tqdm
    import kimia_infer.api.kimia as K
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level='WARNING')

    class _Quiet(_tqdm.tqdm):   # the official token loop draws a progress bar per item; keep the logs readable
        def __init__(self, *a, **kw):
            kw['disable'] = True
            super().__init__(*a, **kw)
    K.tqdm.tqdm = _Quiet

    torch.cuda.set_device(0 if device.startswith('cuda') else device)
    model = K.KimiAudio(model_path=_model_path(), load_detokenizer=False)
    tmp = _os.path.join(_os.environ.get('KIMI_TMP', '/dev/shm'), 'kimi_eval_%d' % os.getpid())
    os.makedirs(tmp, exist_ok=True)
    return dict(model=model, tmp=tmp)


def _messages(question, paths):
    import common
    msgs, buf = [], ''

    def flush():
        if buf.strip():
            msgs.append({'role': 'user', 'message_type': 'text', 'content': buf.strip()})

    for t, v in common.segments(question, len(paths)):
        if t == 'text':
            buf += v                     # adjacent text parts (e.g. "... compare " + "Audio 1: ") form one message
        else:
            flush()
            buf = ''
            msgs.append({'role': 'user', 'message_type': 'audio', 'content': paths[v]})
    flush()
    return msgs


def _trim(lengths, cut):
    """Water-fill: shorten the longest clips (from their ends) by `cut` samples in total."""
    lengths = list(lengths)
    while cut > 0:
        m = max(lengths)
        idx = [i for i, l in enumerate(lengths) if l == m]
        others = [l for l in lengths if l < m]
        nxt = max(others) if others else 0
        step = min(m - nxt, int(math.ceil(cut / len(idx))))
        for i in idx:
            d = min(step, cut)
            lengths[i] -= d
            cut -= d
            if cut <= 0:
                break
    return lengths


def generate(state, item, audios, variant, seed):
    model, pm = state['model'], state['model'].prompt_manager
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2 ** 32))

    want = int(item['max_new_tokens'])
    floor = min(want, max(256, want // 2))
    lens = [len(a) for a in audios]
    truncated = 0.0
    for attempt in range(4):
        paths = []
        for k, (a, n) in enumerate(zip(audios, lens)):
            p = '%s/slot%d.wav' % (state['tmp'], k)
            sf.write(p, a[:n], SR, subtype='FLOAT')
            paths.append(p)
        history = pm.get_prompt(_messages(item['question'], paths), output_type='text')
        a_ids, t_ids, cmask, _, _ = history.to_tensor()
        plen = a_ids.shape[1]
        budget = min(want, CTX - plen)
        if budget >= floor:
            break
        over = floor - budget                                 # tokens to free from the audio
        cut = int(math.ceil((over + 8) / FPS * SR))
        lens = _trim(lens, cut)
        truncated = sum(len(a) - n for a, n in zip(audios, lens)) / SR
    else:
        raise RuntimeError('prompt does not fit the %d-token context (prompt %d)' % (CTX, plen))

    feats = [f.to(torch.cuda.current_device()) for f in history.continuous_feature]
    dev = torch.cuda.current_device()
    _, text_tokens = model._generate_loop(
        audio_input_ids=a_ids.to(dev), text_input_ids=t_ids.to(dev), max_new_tokens=budget,
        is_continuous_mask=cmask.to(dev), continous_feature=feats, output_type='text', **GEN)
    text_tokens = [t for t in text_tokens if t < model.kimia_token_offset]
    raw = model.detokenize_text(text_tokens)
    n_gen = len(text_tokens)
    return dict(text=SPECIAL.sub('', raw).strip(), raw=raw,
                meta=dict(truncated_sec=round(truncated, 3), mode='native', dtype='bfloat16',
                          gen=dict(GEN, max_new_tokens=budget, max_new_tokens_item=want),
                          prompt_tokens=int(plen), gen_tokens=n_gen, hit_max=bool(n_gen >= budget),
                          downmixed=any(e.get('channels') == 'keep' or
                                        any(p.get('channels') == 'keep' for p in e.get('concat', []))
                                        for e in item['audio'])))
