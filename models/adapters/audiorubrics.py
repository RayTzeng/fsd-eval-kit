"""AudioRubrics adapter (lane AUDIORUBRICS, 2026-12-07; see eval/models/MODEL_FACTS.md "AudioRubrics" and
lanes/AUDIORUBRICS_20261207.md).

umd-zhou-lab/AudioRubrics is Qwen2.5-Omni-7B whose thinker was GRPO-trained (arXiv 2608.02831) to reason inside
<think>...</think> and answer inside <answer>...</answer>. Config, tokenizer, chat template and preprocessor are
byte-identical to Qwen/Qwen2.5-Omni-7B, so this adapter reuses adapters/qwen.py (processor without torchvision, the
SDPA GQA patch for Turing) and changes only the checkpoint, the prompt and the answer extraction.

- Thinker only: the repo stores the trained thinker in thinker-model-0000{1-4}-of-00004.safetensors (bf16, the same
  1,346 thinker.* keys as the base) and the base talker/token2wav in model-0000{4,5}-of-00005; only the thinker shards
  are downloaded, and CKPT is a symlink view with the index filtered to thinker.* keys.
- Variants:
  * think: the authors' own open-question reasoning prompt (HF Space umd-zhou-lab/audio-rubrics app.py,
    enable_thinking=True): system "You are an expert audio understanding assistant. ... Always think step by step
    inside <think> tags, then give the final answer inside <answer> tags." and the user turn
    "Listen to the audio carefully and answer the following question.\n\nQuestion: {question}\n\nFirst, reason step by
    step inside <think> ... </think> tags.\nThen output your final answer inside <answer> ... </answer> tags."
    The question is still verbatim inside it; audio slots stay where common.segments puts them (untagged: clips first,
    as in the Space; tagged: clips inline inside the question).
  * plain: the question verbatim as the user turn, no system prompt (template default "You are a helpful
    assistant."), exactly like adapters/qwen.py, so it is directly comparable with the base model.
- Answer extraction (both variants; the whole decoded output stays in `raw`): the last <answer>...</answer>; else the
  text after an unclosed <answer>; else the text after the last </think>; else, when a <think> never closed (budget ran
  out while reasoning), the empty string; else the whole output. meta.answer_source says which.
- Decoding: greedy (Space default temperature 0.0; authors' eval scripts temperature 0.0), repetition_penalty 1.0.
  max_new_tokens: plain = item['max_new_tokens']; think = item['max_new_tokens'] + THINK_EXTRA (default 768, the
  Space/README budget; training allowed 500 completion tokens and penalised reasoning beyond 256 tokens).
- Audio: 16 kHz mono, 300 s per-clip cap of the HF feature extractor (truncated_sec as for Qwen2.5-Omni).
- dtype fp16 + SDPA on the RTX 8000; RUBRICS_DTYPE=bf16|fp32 for the parity check.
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
import json
import os
import random
import re
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'harness'))
sys.path.insert(0, _HERE)
import common  # noqa: E402
import qwen as _qwen  # noqa: E402  (processor + SDPA GQA patch, unchanged)

NAME = 'AudioRubrics'
VARIANTS = {
    'think': "authors' reasoning prompt (Space app.py, enable_thinking), <answer> extracted, greedy, "
             "budget = item + %s" % os.environ.get('RUBRICS_THINK_EXTRA', '768'),
    'plain': 'question verbatim (as Qwen2.5-Omni), greedy, item budget, <answer>/<think> handled if emitted',
}
SR = 16000
MONO = True

REPO = 'umd-zhou-lab/AudioRubrics'
REV = 'c1ee73c9b9051da42e307c3af73530aeb6507b7d'
CKPT = _os.path.join(_cfg.MODEL_VIEWS, 'AudioRubrics', 'ckpt_thinker')
CLIP_CAP_SEC = 300.0
THINK_EXTRA = int(os.environ.get('RUBRICS_THINK_EXTRA', '768'))

SYSTEM_THINK = ('You are an expert audio understanding assistant. Listen carefully and answer questions about the '
                'audio. Always think step by step inside <think> tags, then give the final answer inside <answer> '
                'tags.')
USER_PRE = 'Listen to the audio carefully and answer the following question.\n\nQuestion: '
USER_POST = ('\n\nFirst, reason step by step inside <think> ... </think> tags.\n'
             'Then output your final answer inside <answer> ... </answer> tags.')

ANS = re.compile(r'<answer>\s*(.*?)\s*</answer>', re.S | re.I)
THINK = re.compile(r'<think>\s*(.*?)\s*</think>', re.S | re.I)


def _ckpt_dir():
    """Symlink view of the cached snapshot: the 4 thinker shards, the index filtered to thinker.* keys."""
    if os.path.exists(os.path.join(CKPT, 'model.safetensors.index.json')):
        return CKPT
    os.environ.setdefault('HF_HOME', _cfg.hf_home())
    from huggingface_hub import snapshot_download
    snap = snapshot_download(REPO, revision=REV, allow_patterns=[
        '*.json', '*.txt', 'LICENSE', 'README.md', 'thinker-model-*.safetensors'])
    os.makedirs(CKPT, exist_ok=True)
    idx = json.load(open(os.path.join(snap, 'model.safetensors.index.json')))
    wm = {k: v for k, v in idx['weight_map'].items() if k.startswith('thinker.')}
    for f in sorted(set(wm.values())) + [f for f in os.listdir(snap) if f.endswith(('.json', '.txt'))
                                         and f != 'model.safetensors.index.json']:
        dst = os.path.join(CKPT, f)
        if not os.path.lexists(dst):
            os.symlink(os.path.realpath(os.path.join(snap, f)), dst)
    tmp = os.path.join(CKPT, 'model.safetensors.index.json.tmp')
    json.dump(dict(metadata=idx.get('metadata', {}), weight_map=wm), open(tmp, 'w'), indent=1)
    os.replace(tmp, os.path.join(CKPT, 'model.safetensors.index.json'))
    return CKPT


def load(device, variant):
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration
    assert variant in VARIANTS, variant
    patched = _qwen._patch_sdpa_gqa()
    d = _ckpt_dir()
    dt = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[os.environ.get('RUBRICS_DTYPE', 'fp16')]
    proc = _qwen._processor(d)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        d, dtype=dt, attn_implementation='sdpa', device_map=device).eval()
    tok = proc.tokenizer
    eos = [tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')]
    return dict(model=model, proc=proc, tok=tok, eos=eos, dtype=dt, device=device, gqa_patched=patched)


def build_content(question, n_audio, variant):
    """User-turn parts ('text', str) / ('audio', k) for the variant."""
    segs = list(common.segments(question, n_audio))
    if variant == 'plain':
        return segs
    if common.TAG.search(question):
        segs = [('text', USER_PRE)] + segs     # clips sit inside the question, where its tags are
    else:
        k, v = segs[-1]                         # untagged: the clips come first, the question is the last part
        assert k == 'text'
        segs[-1] = ('text', USER_PRE + v)
    if segs[-1][0] == 'text':
        segs[-1] = ('text', segs[-1][1] + USER_POST)
    else:
        segs.append(('text', USER_POST))
    return segs


def extract(txt):
    """(answer, source, reasoning) from the decoded output."""
    m = ANS.findall(txt)
    th = THINK.findall(txt)
    reasoning = '\n'.join(th)
    if m:
        return m[-1].strip(), 'answer_tag', reasoning
    low = txt.lower()
    i = low.rfind('<answer>')
    if i >= 0:
        return txt[i + len('<answer>'):].strip(), 'answer_unclosed', reasoning
    j = low.rfind('</think>')
    if j >= 0:
        return txt[j + len('</think>'):].strip(), 'after_think', reasoning
    k = low.find('<think>')
    if k >= 0:
        return '', 'think_unclosed', txt[k + len('<think>'):].strip()
    return txt.strip(), 'no_tags', ''


def generate(state, item, audios, variant, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)
    model, proc, tok = state['model'], state['proc'], state['tok']

    parts = build_content(item['question'], len(audios), variant)
    content = [{'type': 'audio'} if k == 'audio' else {'type': 'text', 'text': v} for k, v in parts]
    order = [v for k, v in parts if k == 'audio']
    conv = []
    if variant == 'think':
        conv.append({'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_THINK}]})
    conv.append({'role': 'user', 'content': content})
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    inputs = proc(text=[text], audio=[audios[k] for k in order], sampling_rate=SR, return_tensors='pt', padding=True)
    inputs = inputs.to(model.device)
    if 'input_features' in inputs:
        inputs['input_features'] = inputs['input_features'].to(model.dtype)

    budget = int(item['max_new_tokens']) + (THINK_EXTRA if variant == 'think' else 0)
    gen = dict(do_sample=False, num_beams=1, repetition_penalty=1.0, max_new_tokens=budget)
    with torch.inference_mode():
        out = model.generate(**inputs, **gen, temperature=None, top_p=None, top_k=None,
                             eos_token_id=state['eos'], pad_token_id=tok.pad_token_id)
    new = out[0, inputs['input_ids'].shape[1]:]
    raw = tok.decode(new, skip_special_tokens=False)
    txt = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    ans, src, reasoning = extract(txt)
    lens = [len(a) / SR for a in audios]
    trunc = round(sum(max(0.0, l - CLIP_CAP_SEC) for l in lens), 3)
    hit_cap = bool(len(new) >= budget and int(new[-1]) not in state['eos'])
    n_think = len(tok(reasoning, add_special_tokens=False)['input_ids']) if reasoning else 0
    return dict(text=ans, raw=raw, meta=dict(
        truncated_sec=trunc, truncated=trunc > 0, n_clips_truncated=sum(l > CLIP_CAP_SEC for l in lens),
        mode='native', dtype=str(state['dtype']).replace('torch.', ''),
        attn='sdpa' + ('' if state.get('gqa_patched') else '+gqa'),
        system_prompt=SYSTEM_THINK if variant == 'think' else 'template default: You are a helpful assistant.',
        prompt_wrapper='space_app_think' if variant == 'think' else 'verbatim',
        answer_source=src, n_think_tokens=n_think, think_chars=len(reasoning),
        n_prompt_tokens=int(inputs['input_ids'].shape[1]), n_new_tokens=int(len(new)), hit_max_new_tokens=hit_cap,
        cut_in_think=bool(hit_cap and src == 'think_unclosed'),
        downmixed=any(a.get('channels') == 'keep' or any(q.get('channels') == 'keep' for q in a.get('concat', []))
                      for a in item['audio']),
        gen=dict(gen, temperature=None, top_p=None, top_k=None, seed=seed, think_extra=THINK_EXTRA if variant ==
                 'think' else 0, source='authors Space/eval scripts: greedy (temperature 0.0)')))
