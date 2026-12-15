"""Qwen3-Omni-30B-A3B-Instruct adapter (lane QWEN3, round 2 of the model-eval run, 2026-11-29; see eval/models/PLAN.md
"Round 2" and MODEL_FACTS.md R2.2).

- Thinker only (Qwen3OmniMoeThinkerForConditionalGeneration): text output. The talker / code2wav are never built and
  their shards (14-15) are never downloaded. The checkpoint dir is a symlink view of HF-cache shards 1-13 with the
  index filtered to `thinker.*` keys (the class strips the `thinker.` prefix).
- Prompt: one user turn whose content interleaves {"type":"text"} and {"type":"audio"} parts at the positions given by
  common.segments(question, n_audio) -- the native multi-audio form (each part becomes
  <|audio_start|><|audio_pad|xn><|audio_end|> in place). **No system message**: the README's "Setting for Evaluation"
  says no system prompt, and this chat template inserts none by default. enable_thinking is not passed (Instruct emits
  no <think>).
- Audio: 16 kHz mono, Whisper 128-mel, 12.5 tokens/s. The HF processor applies no length cap (truncation=False), so
  truncated_sec is 0 for every item; it is still computed against MAX_AUDIO_SEC (40 min, the report's claim).
- Decoding: greedy (README eval section: "Instruct models use greedy decoding"), repetition_penalty 1.0, stop at
  <|im_end|> / <|endoftext|>, max_new_tokens = item['max_new_tokens']. generation_config.json holds talker settings
  only, which do not apply.
- dtype fp16 + SDPA on the RTX 8000s. QWEN3_DTYPE=bf16|fp32 switches for the parity reference.
- Multi-GPU: the model is placed with an explicit balanced device map over all visible GPUs (run.py --gpu 0,1 sets
  CUDA_VISIBLE_DEVICES). Audio tower + embeddings on the first GPU, decoder layers split so every GPU keeps about the
  same free memory, final norm + lm_head on the last GPU. The vision tower is never used and stays on the CPU.
- lm_head runs on the last position only (generate reads only logits[:, -1]); without this a 6k-token prefill would
  materialise a 6k x 152k logits tensor (1.9 GB fp16).
- MoE experts: QWEN3_EXPERTS selects the transformers experts implementation: eager (python loop over hit experts,
  a host sync per expert), grouped_mm (on sm75 / torch 2.5 this is transformers' fallback loop with one host sync per
  layer), batched_mm (gathered-weight bmm, no host sync, but it copies the selected experts' weights for every
  token: fine for decode, hopeless for a long prefill), or hybrid (registered here: batched_mm when the call has at
  most HYBRID_MAX_TOKENS tokens, i.e. decode steps, grouped_mm otherwise). Default: hybrid. Smoke (48 items):
  hybrid and grouped_mm give identical outputs (48/48) at about the same speed (hybrid 4 % faster on a clean
  12-item A/B); eager is ~10x slower (115 s vs 10 s for a 47-token item).
- Weights: loaded from a tmpfs copy (STAGED, an optional tmpfs copy of the thinker files). From there the
  load takes ~27 s (fp16, 2 GPUs); over NFS it took >2.5 h while saltpool was busy.
- Memory fix (sm75, as in adapters/af3.py and qwen.py): transformers.integrations.sdpa_attention.use_gqa_in_sdpa is
  patched to return False in this process, so batch-1 SDPA uses the memory-efficient kernel instead of the math one.
  QWEN3_KEEP_GQA=1 skips the patch.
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

NAME = 'Qwen3-Omni-30B-A3B-Instruct'
VARIANTS = {'main': 'thinker only, text out, native interleaved multi-audio, greedy (README eval setting), '
                    'no system prompt, no audio length cap'}
SR = 16000
MONO = True

REPO = 'Qwen/Qwen3-Omni-30B-A3B-Instruct'
REV = '26291f793822fb6be9555850f06dfe95f2d7e695'
CKPT = _os.path.join(_cfg.MODEL_VIEWS, 'Qwen3-Omni-30B-A3B-Instruct', 'ckpt_thinker')
STAGED = _os.environ.get('QWEN3_STAGED', '/dev/shm/fsd_qwen3omni')   # optional tmpfs copy; used only if present
MAX_AUDIO_SEC = 2400.0
HYBRID_MAX_TOKENS = int(os.environ.get('QWEN3_HYBRID_MAX_TOKENS', '4'))
DTYPES = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}


def _ckpt_dir():
    """The checkpoint dir to load. Default: the local tmpfs copy STAGED (shards 1-13 + configs, staged with
    tools/stage_shm.sh: loading the shards over NFS took >2.5 h while saltpool was busy), with an index filtered to
    `thinker.*` keys written next to the copied full index. QWEN3_CKPT overrides it. Fallback when nothing is staged:
    a symlink view of the HF-cache snapshot (CKPT)."""
    d = os.environ.get('QWEN3_CKPT') or (STAGED if os.path.exists(os.path.join(STAGED, 'model.safetensors.index.full.json'))
                                        else None)
    if d:
        idx_p = os.path.join(d, 'model.safetensors.index.json')
        if not os.path.exists(idx_p):
            idx = json.load(open(os.path.join(d, 'model.safetensors.index.full.json')))
            wm = {k: v for k, v in idx['weight_map'].items() if k.startswith('thinker.')}
            missing = sorted(f for f in set(wm.values()) if not os.path.exists(os.path.join(d, f)))
            if missing:
                raise RuntimeError('staged checkpoint %s lacks %s' % (d, missing))
            tmp = idx_p + '.%d.tmp' % os.getpid()
            json.dump(dict(metadata=idx.get('metadata', {}), weight_map=wm), open(tmp, 'w'), indent=1)
            os.replace(tmp, idx_p)
        return d
    if os.path.exists(os.path.join(CKPT, 'model.safetensors.index.json')):
        return CKPT
    os.environ.setdefault('HF_HOME', _cfg.hf_home())
    from huggingface_hub import snapshot_download
    snap = snapshot_download(REPO, revision=REV, allow_patterns=[
        '*.json', '*.txt', '*.jinja', 'model-0000[1-9]-of-00015.safetensors', 'model-0001[0-3]-of-00015.safetensors'])
    os.makedirs(CKPT, exist_ok=True)
    idx = json.load(open(os.path.join(snap, 'model.safetensors.index.json')))
    wm = {k: v for k, v in idx['weight_map'].items() if k.startswith('thinker.')}
    for f in sorted(set(wm.values())) + [f for f in os.listdir(snap) if f.endswith(('.json', '.txt', '.jinja'))
                                         and f != 'model.safetensors.index.json']:
        dst = os.path.join(CKPT, f)
        if not os.path.lexists(dst):
            os.symlink(os.path.realpath(os.path.join(snap, f)), dst)
    tmp = os.path.join(CKPT, 'model.safetensors.index.json.tmp')
    json.dump(dict(metadata=idx.get('metadata', {}), weight_map=wm), open(tmp, 'w'), indent=1)
    os.replace(tmp, os.path.join(CKPT, 'model.safetensors.index.json'))
    return CKPT


def _processor(d):
    """Qwen3OmniMoeProcessor without torchvision (absent from fsd-enrich): stub image / video sub-processors carrying
    the merge_size / temporal_patch_size that replace_multimodal_special_tokens reads. Feature extractor, tokenizer,
    chat template and the audio-placeholder expansion are the stock ones (same trick as adapters/qwen.py)."""
    import types
    from transformers import AutoTokenizer, Qwen3OmniMoeProcessor, WhisperFeatureExtractor

    class _P(Qwen3OmniMoeProcessor):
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
    if os.environ.get('QWEN3_KEEP_GQA') == '1':
        return False
    import transformers.integrations.sdpa_attention as sa
    sa.use_gqa_in_sdpa = lambda attention_mask, key, value: False
    return True


def _register_hybrid():
    from transformers.integrations import moe

    def hybrid_experts_forward(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.size(0) <= HYBRID_MAX_TOKENS:
            return moe.batched_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
        return moe.grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)

    moe.ExpertsInterface.register('hybrid', hybrid_experts_forward)


class _LastTokenHead(torch.nn.Module):
    """lm_head on the last position only (generate reads logits[:, -1] and nothing else)."""

    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, h):
        return self.head(h[:, -1:, :])


def _device_map(cfg, dt, n_gpu, reserve_mib):
    """Balanced map: audio tower + embeddings on GPU 0, decoder layers spread so that every GPU is left with about
    the same free memory (free memory measured now, so other users' jobs are accounted for), norm + lm_head on the
    last GPU, the unused vision tower on the CPU."""
    from accelerate import init_empty_weights
    from transformers import Qwen3OmniMoeThinkerForConditionalGeneration
    with init_empty_weights():
        m = Qwen3OmniMoeThinkerForConditionalGeneration._from_config(cfg)
    eb = torch.tensor([], dtype=dt).element_size()
    mods = dict(m.named_modules())
    sz = {k: sum(p.numel() for p in mods[k].parameters()) * eb
          for k in ['audio_tower', 'model.embed_tokens', 'model.norm', 'lm_head']
          + ['model.layers.%d' % i for i in range(cfg.text_config.num_hidden_layers)]}
    nl = cfg.text_config.num_hidden_layers
    layer = [sz['model.layers.%d' % i] for i in range(nl)]
    first = sz['audio_tower'] + sz['model.embed_tokens']
    last = sz['model.norm'] + sz['lm_head']
    free = [torch.cuda.mem_get_info(g)[0] for g in range(n_gpu)]
    total = first + last + sum(layer)
    head = (sum(free) - total) / n_gpu   # equal headroom on every GPU
    if head < reserve_mib * 2 ** 20:
        raise RuntimeError('not enough free GPU memory: %.1f GiB weights, %.1f GiB free, %d MiB headroom wanted per GPU'
                           % (total / 2 ** 30, sum(free) / 2 ** 30, reserve_mib))
    # the audio tower's activations and the prompt embeddings live on GPU 0: give it extra headroom
    gpu0_extra = int(os.environ.get('QWEN3_GPU0_EXTRA_MIB', '1500')) * 2 ** 20 if n_gpu > 1 else 0
    dm = {'audio_tower': 0, 'model.embed_tokens': 0, 'model.rotary_emb': 0, 'visual': 'cpu',
          'model.norm': n_gpu - 1, 'lm_head': n_gpu - 1}
    g, load = 0, first
    for i in range(nl):
        cap = free[g] - head - (last if g == n_gpu - 1 else 0) - (gpu0_extra if g == 0 else 0)
        if g < n_gpu - 1 and load + layer[i] > cap + layer[i] / 2:
            g, load = g + 1, 0
        dm['model.layers.%d' % i] = g
        load += layer[i]
    return dm, dict(weights_gib=round(total / 2 ** 30, 2), free_gib=[round(f / 2 ** 30, 1) for f in free])


def load(device, variant):
    from transformers import AutoConfig, Qwen3OmniMoeThinkerForConditionalGeneration
    patched = _patch_sdpa_gqa()
    _register_hybrid()
    d = _ckpt_dir()
    dt = DTYPES[os.environ.get('QWEN3_DTYPE', 'fp16')]
    experts = os.environ.get('QWEN3_EXPERTS', 'hybrid')
    proc = _processor(d)   # first: fails fast, before the weight load
    cfg = AutoConfig.from_pretrained(d).thinker_config
    n_gpu = torch.cuda.device_count() if device != 'cpu' else 0
    if n_gpu:
        dm, info = _device_map(cfg, dt, n_gpu, int(os.environ.get('QWEN3_RESERVE_MIB', '3000')))
    else:
        dm, info = 'cpu', {}
    model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
        d, config=cfg, dtype=dt, attn_implementation='sdpa', experts_implementation=experts,
        device_map=dm).eval()
    model.lm_head = _LastTokenHead(model.lm_head)
    tok = proc.tokenizer
    eos = [tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')]
    first = next(model.audio_tower.parameters()).device
    print('qwen3omni: dtype %s experts %s gqa_patched %s map %s' % (
        dt, model.config._experts_implementation, patched,
        dict(info, layers_per_gpu=[sum(1 for k, v in (dm.items() if isinstance(dm, dict) else [])
                                       if k.startswith('model.layers.') and v == g) for g in range(n_gpu)])),
          flush=True)
    return dict(model=model, proc=proc, tok=tok, eos=eos, dtype=dt, device=first, gqa_patched=patched,
                experts=model.config._experts_implementation, n_gpu=n_gpu)


def generate(state, item, audios, variant, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)
    model, proc, tok = state['model'], state['proc'], state['tok']

    segs = common.segments(item['question'], len(audios))
    content = [{'type': 'audio'} if kind == 'audio' else {'type': 'text', 'text': v} for kind, v in segs]
    order = [v for kind, v in segs if kind == 'audio']   # audio arrays in the order the slots appear in the prompt
    conv = [{'role': 'user', 'content': content}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    auds = [audios[k] for k in order]
    inputs = proc(text=[text], audio=auds, sampling_rate=SR, return_tensors='pt', padding=True)
    inputs = inputs.to(state['device'])
    if 'input_features' in inputs:
        inputs['input_features'] = inputs['input_features'].to(state['dtype'])

    gen = dict(do_sample=False, num_beams=1, repetition_penalty=1.0, max_new_tokens=int(item['max_new_tokens']))
    with torch.inference_mode():
        out = model.generate(**inputs, **gen, temperature=None, top_p=None, top_k=None,
                             eos_token_id=state['eos'], pad_token_id=tok.pad_token_id)
    new = out[0, inputs['input_ids'].shape[1]:].cpu()
    raw = tok.decode(new, skip_special_tokens=False)
    txt = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    lens = [len(a) / SR for a in audios]
    trunc = round(sum(max(0.0, l - MAX_AUDIO_SEC) for l in lens), 3)
    hit_cap = bool(len(new) >= gen['max_new_tokens'] and int(new[-1]) not in state['eos'])
    return dict(text=common.strip_think(txt), raw=raw, meta=dict(
        truncated_sec=trunc, truncated=trunc > 0, n_clips_truncated=sum(l > MAX_AUDIO_SEC for l in lens),
        mode='native', dtype=str(state['dtype']).replace('torch.', ''),
        attn='sdpa' + ('' if state.get('gqa_patched') else '+gqa'), experts=state['experts'], n_gpu=state['n_gpu'],
        system_prompt='none (README eval setting)',
        n_prompt_tokens=int(inputs['input_ids'].shape[1]), n_new_tokens=int(len(new)), hit_max_new_tokens=hit_cap,
        downmixed=any(a.get('channels') == 'keep' or any(q.get('channels') == 'keep' for q in a.get('concat', []))
                      for a in item['audio']),
        gen=dict(gen, temperature=None, top_p=None, top_k=None, seed=seed, source='README eval setting (greedy)')))
