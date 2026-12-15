"""DeSTA2.5-Audio adapter (lane DESTA, eval run 2026-11-25; see eval/models/PLAN.md and lanes/DESTA_STATUS.md).

Model: DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B (Q-Former connector) + DeSTA-ntu/Llama-3.1-8B-Instruct + openai/whisper-large-v3,
through the authors' `desta` package (github.com/kehanlu/DeSTA2.5-Audio @ e9b28ff), its own venv (setup.sh: desta25).

- Prompt: the question verbatim as the only user turn (no system message; DeSTA was trained on user-only turns, and
  Llama-3.1's template then adds its stock date header). Audio slots go where `common.segments` puts them, each as
  `<|AUDIO|>`; an untagged single clip is `<|AUDIO|>\n<question>` as on the model card.
- Multi-audio: native (one `<|AUDIO|>` per slot, `audios` in the same order).
- Long audio (user decision "Chunk for DeSTA"): a clip over 30 s is split into n = ceil(len / 30 s) equal consecutive
  chunks (each <= 30 s), passed as n consecutive `<|AUDIO|>` slots in place of the clip; the "Audio k:" label (if any)
  stays before the first chunk only. Nothing is truncated, so truncated_sec is 0.
- DeSTA reads audio from files only: every slot/chunk is written as a float32 16 kHz mono wav in a per-process temp dir
  (overwritten per item).
- Decoding: the model card's generate call (do_sample=False, temperature=1.0, top_p=1.0), i.e. greedy; the package
  default (sampling T=0.7, top_p=0.9) is what the card overrides. Every item is still seeded (torch/cuda/numpy/random).
  max_new_tokens = item['max_new_tokens'].
- dtype (DESTA_DTYPE): fp16 (default; Turing) = LLM fp16 + Whisper fp16 + Q-Former connector fp32 (an all-fp16 model
  gives NaN out of the connector on every audio item, so the connector stays fp32 as shipped). ref = the package as
  shipped (LLM bf16, Whisper + connector fp32), used for the parity check on an L40. SDPA attention for the LLM and
  Whisper; the Q-Former is eager BERT, hard-coded by the package.
- Spatial (channels: keep) clips arrive downmixed to mono from common.load_audios; meta.downmix_to_mono records it.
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
import random

HUB = _cfg.hf_hub()
# The desta package passes os.getenv("HF_HOME") as `cache_dir` (a hub cache dir), so HF_HOME must point at the hub
# folder of the shared cache for the cached whisper-large-v3 to be found. HF_HUB_CACHE keeps every other lookup there.
os.environ['HF_HOME'] = HUB
os.environ['HF_HUB_CACHE'] = HUB
os.environ['TRANSFORMERS_CACHE'] = HUB
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

NAME = 'DeSTA2.5-Audio'
VARIANTS = {'main': 'native multi-audio; clips over 30 s split into <=30 s chunks as consecutive audio slots; '
                    'model-card decoding (greedy), seeded'}
SR = 16000
MONO = True
REPO = 'DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B'
TORCH_HUB = _os.environ.get('DESTA_TORCH_HUB') or _os.path.join(_cfg.VENVS, 'desta25_torchhub')   # torch.hub dir holding snakers4/silero-vad
MAX_SEC = 30.0
LOC = '<|AUDIO|>'


def _modes():
    import torch
    h, b, f = torch.float16, torch.bfloat16, torch.float32
    # (LLM, Whisper, Q-Former connector)
    return {'fp16': (h, h, f),        # default on Turing: the all-fp16 Q-Former overflows to NaN
            'fp16_p32': (h, f, f),
            'allfp16': (h, h, h),     # broken: NaN from the connector on every audio item
            'ref': (b, f, f),         # the package as shipped (authors' setup)
            'bf16': (b, b, b)}


def load(device, variant):
    import torch
    torch.hub.set_dir(TORCH_HUB)
    from desta import DeSTA25AudioModel
    MODES = _modes()
    mode = os.environ.get('DESTA_DTYPE', 'fp16')
    model = DeSTA25AudioModel.from_pretrained(REPO)   # as shipped: LLM bf16, Whisper + Q-Former fp32
    llm_dt, wh_dt, qf_dt = MODES[mode]
    model.llm_model.to(llm_dt)
    model.perception.whisper.to(wh_dt)
    model.perception.connector.to(qf_dt)
    model = model.to(device).eval()
    # Whisper's feature extractor yields fp32 mels: cast them to the encoder's dtype (forward_whisper and
    # whisper.generate both enter through conv1). The Q-Former gets its inputs in its own dtype.
    conv1 = model.perception.whisper.model.encoder.conv1
    conv1.register_forward_pre_hook(lambda m, a: tuple(x.to(m.weight.dtype) if torch.is_tensor(x) else x for x in a))

    def _qf_cast(m, a, kw):
        c = lambda x: x.to(qf_dt) if torch.is_tensor(x) and x.is_floating_point() else x  # noqa: E731
        return tuple(c(x) for x in a), {k: c(v) for k, v in kw.items()}
    model.perception.connector.qformer.register_forward_pre_hook(_qf_cast, with_kwargs=True)
    # _setup_generation calls torch.hub.load('snakers4/silero-vad', ...), which pings github.com to resolve the branch
    # even when the repo is cached; a GitHub 504 on 2026-11-27 12:25 failed unit s038 three times. Load the same cached
    # repo (TORCH_HUB/snakers4_silero-vad_master, the copy every earlier run used) with source='local' instead.
    _hub_load = torch.hub.load

    def _local_vad(repo_or_dir, model, *a, **kw):
        if repo_or_dir == 'snakers4/silero-vad':
            return _hub_load(os.path.join(TORCH_HUB, 'snakers4_silero-vad_master'), model, *a, source='local', **kw)
        return _hub_load(repo_or_dir, model, *a, **kw)
    torch.hub.load = _local_vad
    try:
        model._setup_generation()
    finally:
        torch.hub.load = _hub_load
    tmp = '/tmp/desta25_%d' % os.getpid()
    os.makedirs(tmp, exist_ok=True)
    dt = 'llm %s / whisper %s / qformer %s' % tuple(str(x).replace('torch.', '') for x in MODES[mode])
    attn = dict(llm=model.llm_model.config._attn_implementation,
                whisper=model.perception.whisper.config._attn_implementation, qformer='eager')
    print('DeSTA2.5 loaded: dtype %s, attention %s' % (dt, attn), flush=True)
    return dict(model=model, tmp=tmp, dtype=dt, attn=attn)


def _chunks(x):
    n = max(1, math.ceil(len(x) / (MAX_SEC * SR)))
    if n == 1:
        return [x]
    b = np.linspace(0, len(x), n + 1).round().astype(int)
    return [x[b[i]:b[i + 1]] for i in range(n)]


def build(question, audios):
    """User content string, ordered list of chunk arrays, chunks per clip."""
    import common
    per = [_chunks(a) for a in audios]
    parts = common.segments(question, len(audios))
    untagged_single = len(audios) == 1 and not common.TAG.search(question)
    content, order = '', []
    for t, v in parts:
        if t == 'text':
            content += v
        else:
            content += LOC * len(per[v])
            order += per[v]
            if untagged_single:
                content += '\n'
    return content, order, [len(p) for p in per]


def generate(state, item, audios, variant, seed):
    import torch
    model = state['model']
    content, chunks, nper = build(item['question'], audios)
    paths = []
    for i, c in enumerate(chunks):
        p = '%s/slot_%02d.wav' % (state['tmp'], i)
        if len(c) == 0:          # an empty slot would break VAD / the feature extractor; feed 0.1 s of silence
            c = np.zeros(SR // 10, dtype='float32')
        sf.write(p, c.astype('float32'), SR, subtype='FLOAT')
        paths.append(p)
    messages = [{'role': 'user', 'content': content, 'audios': [{'audio': p, 'text': None} for p in paths]}]
    gen = dict(do_sample=False, temperature=1.0, top_p=1.0, max_new_tokens=int(item['max_new_tokens']))
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        out = model.generate(messages=messages, **gen)
    text = out.text[0]
    n_tok = len(out.generated_ids[0])
    chunked = any(n > 1 for n in nper)
    return dict(text=text.strip(), raw=text, meta=dict(
        mode='chunked' if chunked else 'native', n_chunks=len(chunks), n_chunks_per_clip=nper,
        truncated_sec=0.0, dtype=state['dtype'], attn=state['attn'], gen=dict(gen, seed=seed),
        n_new_tokens=n_tok, hit_max_new_tokens=n_tok >= gen['max_new_tokens'],
        whisper_transcripts=[t for _, t in out.audios], downmix_to_mono=any(a.get('channels') == 'keep' for a in item['audio']), system_prompt=None))
