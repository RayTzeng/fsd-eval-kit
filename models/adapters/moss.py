"""MOSS-Audio-8B-Instruct (OpenMOSS-Team/MOSS-Audio-8B-Instruct @ d4dc5a6d) -- lane MOSS, round 2 (2026-11-29).

Environment: its own venv (docs/MODELS.md) (py3.11, torch 2.5.1+cu124, transformers 4.57.1). The model is
not in transformers; the modeling + processor code is the GitHub repo OpenMOSS/MOSS-Audio @ 66326e6e (2026-09-06),
copied to SRC below and put on sys.path (the code imports itself as `src.*`). transformers 5.x breaks it twice
(WhisperEncoderLayer return type; generate no longer passes cache_position), hence the 4.57.1 pin.

Prompt: the processor's own ChatML (system "You are a helpful assistant.", which is what the processor inserts when the
text carries no audio span), written by hand so several clips can be interleaved. Each common.segments audio slot
becomes one `<|audio_bos|><|AUDIO|><|audio_eos|>` span; the processor expands span k with clip k (its native
multi-audio path, issue-free on the source side: each clip is mel'd and chunked separately). A single untagged clip
gets exactly the processor's default layout: span, newline, question. The question is otherwise verbatim.
Text that itself contains one of the model's special-token strings is tokenized by the processor as special; the
adapter refuses such an item (error) rather than guessing -- the eval suite has none (checked in the smoke test).

Processor: MossAudioProcessor.from_pretrained(..., enable_time_marker=True). from_pretrained defaults the flag to False
and ignores preprocessor_config.json, so it is passed explicitly (infer.py does the same); the time markers are the
digit tokens of the second count every 2 s inside each audio span.

Decoding: the official infer.py / src/hf_inference.py settings -- do_sample=True, temperature 1.0, top_p 1.0, top_k 50,
num_beams 1, use_cache -- seeded per item (torch, cuda, numpy, random) with common.item_seed. max_new_tokens from the
item. MOSS_GREEDY=1 switches to greedy (used only for the fp16-vs-fp32 check).

dtype/attention: fp16 + SDPA for the Qwen3 LLM, with the audio adapter + DeepStack mergers in fp32 (see
_fp32_projectors; MOSS_FP16_PROJ=1 turns that off), and a per-item bf16 fallback when fp16 still overflows (about 1 %
of items; see generate(); meta.bf16_fallback / meta.dtype record it) (the audio encoder is hard-set to eager by its config; its attention is
block-local over 4 s chunks). Mel features are produced in the processor's bf16 and cast to model.dtype before the
encoder (as infer.py does). The sm75 GQA fix from adapters/af3.py is applied: transformers'
integrations.sdpa_attention.use_gqa_in_sdpa is patched to return False in-process, so batch-1 calls use the
memory-efficient kernel instead of the math kernel (MOSS_KEEP_GQA=1 skips it). MOSS_DTYPE=fp16|bf16|fp32.

Length: no cap in the processor or encoder (LLM context 40,960 tokens, 12.5 audio tokens/s; maintainers recommend
<= 10 min, the suite's longest clip is 492 s), so truncated_sec is always 0.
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
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'harness'))
import common  # noqa: E402

NAME = 'MOSS-Audio-8B-Instruct'
VARIANTS = {'main': 'native interleaved multi-audio (one audio span per clip), time markers on, '
                    'card sampling (T=1.0, top_p=1.0, top_k=50)'}
SR = 16000
MONO = True

REPO = 'OpenMOSS-Team/MOSS-Audio-8B-Instruct'
REV = 'd4dc5a6d8cd79b43dcd82884c75e303b1ecd016d'
SRC = _os.environ.get('MOSS_AUDIO_SRC') or _os.path.join(_KIT, 'third_party', 'MOSS-Audio')   # github.com/OpenMOSS/MOSS-Audio @ 66326e6e
CKPT = _os.path.join(_cfg.hf_hub(), 'models--OpenMOSS-Team--MOSS-Audio-8B-Instruct', 'snapshots', REV)
SYSTEM = 'You are a helpful assistant.'
SPAN = '<|audio_bos|><|AUDIO|><|audio_eos|>'
SPECIAL = ('<|audio_bos|>', '<|AUDIO|>', '<|audio_eos|>', '<|im_start|>', '<|im_end|>', '<|endoftext|>')
DTYPES = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}
GREEDY = os.environ.get('MOSS_GREEDY') == '1'


def _patch_sdpa_gqa():
    if os.environ.get('MOSS_KEEP_GQA') == '1':
        return False
    import transformers.integrations.sdpa_attention as sa
    sa.use_gqa_in_sdpa = lambda *args, **kwargs: False
    return True


FP16_MAX = 65504.0
CLAMP_COUNT = [0]
PROJ_MAX = [0.0]
OUT_DTYPE = [torch.float16]
BF16_FALLBACK_MAX_TOKENS = int(os.environ.get('MOSS_BF16_FALLBACK_MAX_TOKENS', '3000'))


class Fp16Overflow(RuntimeError):
    pass


def _fp32_projectors(model):
    """fp16 fix, part 1 (found in the fp16-vs-fp32 check): the GatedMLP audio adapter (1280 -> 8192 -> 4096,
    SiLU(gate)*up) overflows fp16 inside its gate*up product on some clips. The adapter and the three DeepStack mergers
    (same GatedMLP shape) therefore run in fp32: weights upcast (4 x 54 M params, +0.4 GB), the fp16 encoder states
    cast up on the way in, outputs cast to the LLM's current dtype (OUT_DTYPE). For an fp16 LLM, outputs beyond the fp16
    range are clamped and counted (CLAMP_COUNT) -- generate() then falls back to bf16 for that item (part 2)."""
    def pre(_m, args):
        return tuple(a.float() if torch.is_tensor(a) and a.is_floating_point() else a for a in args)

    def post(_m, _args, out):
        PROJ_MAX[0] = max(PROJ_MAX[0], float(out.abs().max()))
        if OUT_DTYPE[0] == torch.float16:
            n = int((out.abs() > FP16_MAX).sum())
            if n:
                CLAMP_COUNT[0] += n
            out = out.clamp(-FP16_MAX, FP16_MAX)
        return out.to(OUT_DTYPE[0])

    for m in [model.audio_adapter] + list(model.deepstack_audio_merger_list):
        m.float()
        m.register_forward_pre_hook(pre)
        m.register_forward_hook(post)


def _cast_params(model, dtype):
    """Cast the encoder + LLM + lm_head PARAMETERS in place (buffers such as RoPE inv_freq stay fp32; the fp32
    projectors are left alone). fp16 -> bf16 -> fp16 is exact here because every weight came from the bf16
    checkpoint (8 significant bits; fp16 holds them exactly, subnormals included), checked in the smoke test."""
    for mod in (model.audio_encoder, model.language_model, model.lm_head):
        for prm in mod.parameters():
            if prm.dtype != dtype:
                prm.data = prm.data.to(dtype)
    OUT_DTYPE[0] = dtype


class _NonFinite:
    """LogitsProcessor: abort as soon as a step's scores hold NaN or +inf (fp16 overflow upstream). -inf is fine (top-k)."""

    def __call__(self, input_ids, scores):
        if bool(torch.isnan(scores).any() or torch.isposinf(scores).any()):
            raise Fp16Overflow('non-finite logits at step %d' % input_ids.shape[1])
        return scores


def load(device, variant):
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    from src.modeling_moss_audio import MossAudioModel
    from src.processing_moss_audio import MossAudioProcessor
    patched = _patch_sdpa_gqa()
    dname = os.environ.get('MOSS_DTYPE', 'fp16')
    proc = MossAudioProcessor.from_pretrained(CKPT, enable_time_marker=True)
    assert proc.enable_time_marker
    dmap, mm = device, None
    if os.environ.get('MOSS_DEVICE_MAP') == 'split':   # fp32 reference only: 36 GB of weights over 2 visible GPUs
        # audio side + embeddings + layers 0-15 on GPU 0 (masked_scatter and the DeepStack hooks on layers 0-2 then
        # stay on one device), layers 16-35 + final norm + lm_head on GPU 1
        dmap = {'audio_encoder': 0, 'audio_adapter': 0, 'deepstack_audio_merger_list': 0,
                'language_model.embed_tokens': 0, 'language_model.rotary_emb': 0,
                'language_model.norm': 1, 'lm_head': 1}
        for i in range(36):
            dmap['language_model.layers.%d' % i] = 0 if i < 16 else 1
    model = MossAudioModel.from_pretrained(CKPT, dtype=DTYPES[dname], attn_implementation='sdpa',
                                           device_map=dmap, max_memory=mm).eval()
    OUT_DTYPE[0] = DTYPES[dname]
    fp32_proj = dname == 'fp16' and os.environ.get('MOSS_FP16_PROJ') != '1'
    if fp32_proj:
        _fp32_projectors(model)
    tok = proc.tokenizer
    eos = tok.convert_tokens_to_ids('<|im_end|>')
    if GREEDY:
        gen = dict(do_sample=False, num_beams=1)
    else:
        gen = dict(do_sample=True, num_beams=1, temperature=1.0, top_p=1.0, top_k=50)
    print('MOSS loaded: dtype=%s attn=sdpa gqa_patched=%s fp32_projectors=%s time_marker=%s gen=%s'
          % (dname, patched, fp32_proj, proc.enable_time_marker, gen), flush=True)
    return dict(model=model, proc=proc, tok=tok, eos=eos, dname=dname, gen=gen, gqa_patched=patched,
                fp32_proj=fp32_proj)


def build_prompt(question, n_audio):
    """ChatML prompt with one audio span per clip, and the clip order the spans appear in."""
    parts = common.segments(question, n_audio)
    for t, v in parts:
        if t == 'text' and any(s in v for s in SPECIAL):
            raise ValueError('question text contains a MOSS special-token string')
    if n_audio == 1 and parts[0] == ('audio', 0) and len(parts) == 2:
        user = SPAN + '\n' + parts[1][1]          # the processor's own single-audio layout
    else:
        user = ''.join(v if t == 'text' else SPAN for t, v in parts)
    order = [v for t, v in parts if t == 'audio']
    prompt = ('<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n'
              % (SYSTEM, user))
    return prompt, order


def _run(state, inputs, mnt, seed, check):
    """One seeded generate call in the model's current dtype; with check, an fp16 overflow raises Fp16Overflow."""
    from transformers import LogitsProcessorList
    model, tok = state['model'], state['tok']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    CLAMP_COUNT[0] = 0
    PROJ_MAX[0] = 0.0
    kw = dict(inputs)
    kw['audio_data'] = inputs['audio_data'].to(OUT_DTYPE[0])
    lp = LogitsProcessorList([_NonFinite()]) if check else None
    with torch.inference_mode():
        out = model.generate(**kw, max_new_tokens=mnt, use_cache=True, eos_token_id=state['eos'],
                             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else state['eos'],
                             logits_processor=lp, **state['gen'])
    if check and CLAMP_COUNT[0]:
        raise Fp16Overflow('%d audio-projector outputs beyond the fp16 range (max %.0f)' % (CLAMP_COUNT[0], PROJ_MAX[0]))
    return out, PROJ_MAX[0], CLAMP_COUNT[0]


def generate(state, item, audios, variant, seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, proc = state['model'], state['proc']
    for a in audios:
        if a.shape[0] == 0:
            raise ValueError('empty audio clip')
    prompt, order = build_prompt(item['question'], len(audios))
    auds = [audios[k] for k in order]
    inputs = proc(text=prompt, audios=auds, return_tensors='pt').to(model.device)
    inputs['audio_input_mask'] = inputs['input_ids'] == proc.audio_token_id
    n_in = int(inputs['input_ids'].shape[1])
    n_audio_tok = int(inputs['audio_input_mask'].sum())
    mnt = int(item['max_new_tokens'])
    fallback = None
    try:
        out, proj_max, n_clamped = _run(state, inputs, mnt, seed, check=state['dname'] == 'fp16')
    except Fp16Overflow as e:
        # fp16 fix, part 2: this item overflows fp16 (about 1 % of items, all from one audio-adapter channel at the
        # last audio token). Redo it, same seed, with the encoder + LLM cast in place to bf16 (fp32 range). bf16 on
        # sm75 has no memory-efficient SDPA kernel (math kernel, O(n^2) memory: the 463 s / 6.5k-token item OOMs),
        # so only prompts up to BF16_FALLBACK_MAX_TOKENS fall back; a longer one stays an error record.
        fallback = str(e)
        if n_in > BF16_FALLBACK_MAX_TOKENS:
            raise Fp16Overflow('%s; prompt %d tokens > %d, no bf16 fallback' % (e, n_in, BF16_FALLBACK_MAX_TOKENS))
        _cast_params(model, torch.bfloat16)
        try:
            out, proj_max, n_clamped = _run(state, inputs, mnt, seed, check=False)
        finally:
            _cast_params(model, torch.float16)
            torch.cuda.empty_cache()
    new = out[0, n_in:]
    raw = proc.decode(new, skip_special_tokens=False)
    txt = proc.decode(new, skip_special_tokens=True).strip()
    finished = bool(len(new) and int(new[-1]) == state['eos'])
    return dict(text=common.strip_think(txt), raw=raw, meta=dict(
        truncated_sec=0.0, truncated=False, mode='native', dtype='bf16' if fallback else state['dname'],
        attn='sdpa' + ('' if state['gqa_patched'] else '+gqa') + ' (encoder eager)',
        system_prompt='processor default: ' + SYSTEM, time_marker=True,
        fp32_projectors=state['fp32_proj'], n_clamped_fp16=n_clamped, proj_max_abs=round(proj_max, 1),
        bf16_fallback=fallback,
        n_clips_in_prompt=len(auds), n_audio_tokens=n_audio_tok, n_prompt_tokens=n_in, n_new_tokens=int(len(new)),
        hit_max_new_tokens=bool(len(new) >= mnt and not finished),
        downmixed=any(a.get('channels') == 'keep' or any(q.get('channels') == 'keep' for q in a.get('concat') or [])
                      for a in item['audio']),
        gen=dict(state['gen'], max_new_tokens=mnt, seed=seed,
                 source='greedy (parity check)' if GREEDY else 'infer.py / hf_inference.py (official)')))
