"""Qwen2.5-Omni-7B adapter (lane QWEN, 2026-11-25 eval run; see eval/models/PLAN.md and MODEL_FACTS.md section 2).

- Thinker only (Qwen2_5OmniThinkerForConditionalGeneration): text output, the talker / token2wav weights are never
  downloaded or loaded. The checkpoint dir is a symlink view of HF-cache shards 1-4 (shard 5 holds only talker +
  token2wav tensors) with the index filtered to `thinker.*` keys.
- Prompt: one user turn whose content interleaves {"type":"text"} and {"type":"audio"} parts at the positions given by
  common.segments(question, n_audio) -- the native multi-audio form. No system message is passed, so the chat template
  inserts its default "You are a helpful assistant." (the Qwen persona prompt is needed only for audio output).
  add_audio_id is off: common.segments already labels untagged multi-clip items "Audio k: ".
- Audio: 16 kHz mono; the HF feature extractor caps each clip at 300 s (n_samples 4,800,000). The part of each clip
  beyond 300 s is not heard and is reported as truncated_sec.
- Decoding: the model card sets no sampling parameters (generation_config.json is empty, card examples call
  generate() with defaults), so the thinker decodes greedily, repetition_penalty 1.0, stopping at <|im_end|>.
  max_new_tokens = item['max_new_tokens'] (the thinker default is 1,024; no item needs more than its own budget).
- dtype fp16 + SDPA on the RTX 8000 (Turing has no fast bf16); QWEN_DTYPE=bf16 switches for the parity check.
- Memory fix (sm75, tip from the AF3 lane): with batch 1 and no padding, transformers' SDPA path passes
  enable_gqa=True, which torch 2.5 serves only with the O(n^2) math kernel when FlashAttention is unavailable. load()
  patches transformers.integrations.sdpa_attention.use_gqa_in_sdpa to return False in this process (KV heads are
  repeated instead), so the memory-efficient kernel is used. Same maths, no site-packages edit. QWEN_KEEP_GQA=1 skips it.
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
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'harness'))
import common  # noqa: E402

NAME = 'Qwen2.5-Omni-7B'
VARIANTS = {'main': 'thinker only, text out, native interleaved multi-audio, greedy (card defaults), 300 s/clip cap'}
SR = 16000
MONO = True

REPO = 'Qwen/Qwen2.5-Omni-7B'
REV = 'ae9e1690543ffd5c0221dc27f79834d0294cba00'
CKPT = _os.path.join(_cfg.MODEL_VIEWS, 'Qwen2.5-Omni-7B', 'ckpt_thinker')   # made on first use
CLIP_CAP_SEC = 300.0
GREEDY = os.environ.get('QWEN_GREEDY', '1') == '1'   # card default is greedy anyway; kept explicit for the parity check


def _ckpt_dir():
    """Symlink view of the cached snapshot holding only what the thinker needs."""
    if os.path.exists(os.path.join(CKPT, 'model.safetensors.index.json')):
        return CKPT
    os.environ.setdefault('HF_HOME', _cfg.hf_home())
    from huggingface_hub import snapshot_download
    snap = snapshot_download(REPO, revision=REV, allow_patterns=[
        '*.json', '*.txt', 'model-0000[1-4]-of-00005.safetensors'])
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


def _processor(d):
    """Qwen2_5OmniProcessor without torchvision (not in fsd-enrich): from_pretrained insists on loading the video
    processor, which needs torchvision (and the image processor needs PIL, absent on one of our hosts). Audio + text never
    touch either, so stubs carrying merge_size / temporal_patch_size (read unconditionally in
    replace_multimodal_special_tokens) stand in. Feature extractor, tokenizer, chat template and the
    audio-placeholder expansion are the stock ones."""
    import types
    from transformers import AutoTokenizer, Qwen2_5OmniProcessor, WhisperFeatureExtractor

    class _P(Qwen2_5OmniProcessor):
        def check_argument_for_proper_class(self, name, arg):
            if name in ('image_processor', 'video_processor'):
                return None
            return super().check_argument_for_proper_class(name, arg)

    ct = json.load(open(os.path.join(d, 'chat_template.json')))['chat_template']
    return _P(image_processor=types.SimpleNamespace(merge_size=2),
              video_processor=types.SimpleNamespace(merge_size=2, temporal_patch_size=2),
              feature_extractor=WhisperFeatureExtractor.from_pretrained(d),
              tokenizer=AutoTokenizer.from_pretrained(d), chat_template=ct)


def _patch_sdpa_gqa():
    if os.environ.get('QWEN_KEEP_GQA') == '1':
        return False
    import transformers.integrations.sdpa_attention as sa
    sa.use_gqa_in_sdpa = lambda attention_mask, key, value: False
    return True


def load(device, variant):
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration
    patched = _patch_sdpa_gqa()
    d = _ckpt_dir()
    dt = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[os.environ.get('QWEN_DTYPE', 'fp16')]
    proc = _processor(d)   # first: fails fast, before the 5-min weight load
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        d, dtype=dt, attn_implementation='sdpa', device_map=device).eval()
    tok = proc.tokenizer
    eos = [tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')]
    return dict(model=model, proc=proc, tok=tok, eos=eos, dtype=dt, device=device, gqa_patched=patched)


def generate(state, item, audios, variant, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)
    model, proc, tok = state['model'], state['proc'], state['tok']

    content = []
    for kind, v in common.segments(item['question'], len(audios)):
        content.append({'type': 'audio'} if kind == 'audio' else {'type': 'text', 'text': v})
    # audio arrays in the order the slots appear in the prompt
    order = [v for kind, v in common.segments(item['question'], len(audios)) if kind == 'audio']
    conv = [{'role': 'user', 'content': content}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    auds = [audios[k] for k in order]
    inputs = proc(text=[text], audio=auds, sampling_rate=SR, return_tensors='pt', padding=True)
    inputs = inputs.to(model.device)
    if 'input_features' in inputs:
        inputs['input_features'] = inputs['input_features'].to(model.dtype)

    gen = dict(do_sample=False, num_beams=1, repetition_penalty=1.0, max_new_tokens=int(item['max_new_tokens']))
    if not GREEDY:   # not used: the card gives no sampling settings
        gen.update(do_sample=True)
    with torch.inference_mode():
        out = model.generate(**inputs, **gen, temperature=None, top_p=None, top_k=None,
                             eos_token_id=state['eos'], pad_token_id=tok.pad_token_id)
    new = out[0, inputs['input_ids'].shape[1]:]
    raw = tok.decode(new, skip_special_tokens=False)
    txt = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    lens = [len(a) / SR for a in audios]
    trunc = round(sum(max(0.0, l - CLIP_CAP_SEC) for l in lens), 3)
    hit_cap = bool(len(new) >= gen['max_new_tokens'] and int(new[-1]) not in state['eos'])
    return dict(text=common.strip_think(txt), raw=raw, meta=dict(
        truncated_sec=trunc, truncated=trunc > 0, n_clips_truncated=sum(l > CLIP_CAP_SEC for l in lens),
        mode='native', dtype=str(state['dtype']).replace('torch.', ''),
        attn='sdpa' + ('' if state.get('gqa_patched') else '+gqa'),
        system_prompt='template default: You are a helpful assistant.',
        n_prompt_tokens=int(inputs['input_ids'].shape[1]), n_new_tokens=int(len(new)), hit_max_new_tokens=hit_cap,
        downmixed=any(a.get('channels') == 'keep' or any(q.get('channels') == 'keep' for q in a.get('concat', []))
                      for a in item['audio']),
        gen=dict(gen, temperature=None, top_p=None, top_k=None, seed=seed, source='model card defaults (greedy)')))
