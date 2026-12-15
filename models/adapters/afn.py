"""Lane AFN: AudioFlamingo-Next Instruct (nvidia/audio-flamingo-next-hf) on transformers 5.18 (fsd-enrich).

Loads with MusicFlamingoForConditionalGeneration (the config's class; the card's AudioFlamingoNext* class does not
exist). fp16 + SDPA on Turing by default; AFN_DTYPE=bf16 switches dtype (parity check only).

Variants
- main:   every item; a multi-audio item is joined into one clip with 1 s of silence (common.concat_form), and the
          single <sound> goes first in the user turn, as the released chat template places it.
- native: multi-audio items only (run with --only-multi); each clip is its own <sound> slot, interleaved with the
          question text as common.segments lays it out. The processor's 1-text-to-1-audio check is bypassed.

Attention: SDPA, with transformers' GQA fast path disabled (KV heads repeated) so the memory-efficient kernel is used on
Turing instead of the O(n^2) math kernel; this changes memory/speed only.

Decoding follows the model card: greedy (generation_config sets no sampling), repetition_penalty=1.2.
max_new_tokens = the item's budget. AFN_GREEDY_PLAIN=1 drops the repetition penalty (not used).
The chat template's default AF-Next system prompt is kept (the template inserts it whenever none is given);
no other system prompt is added.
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

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import numpy as np

import sys
sys.path.insert(0, _os.path.join(_KIT, 'models', 'harness'))
import common  # noqa: E402

NAME = 'AudioFlamingo-Next'
MODEL_ID = 'nvidia/audio-flamingo-next-hf'
VARIANTS = {
    'main': 'all items; multi-audio clips concatenated with 1 s silence + layout note (common.concat_form)',
    'native': 'multi-audio items only; clips as separate <sound> slots interleaved with text (one-audio check bypassed)',
}
SR = 16000
MONO = True
MAX_AUDIO_LEN = 1800.0
REP_PEN = 1.2

DEFAULT_SYSTEM = None  # filled at load from the chat template render


def load(device, variant):
    os.environ.setdefault('HF_HOME', _cfg.hf_home())
    import torch
    from transformers import AutoProcessor, MusicFlamingoForConditionalGeneration
    import transformers.integrations.sdpa_attention as _sdpa
    # On torch 2.5 / sm75, SDPA with enable_gqa=True has no memory-efficient kernel and falls back to the math kernel,
    # which materialises the fp32 attention matrix (7.5 GiB at 8.5k tokens -> OOM on 330 s items). Expanding the KV
    # heads first (repeat_kv) is numerically the same attention and dispatches to the memory-efficient kernel.
    _sdpa.use_gqa_in_sdpa = lambda *a, **k: False
    dt = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[os.environ.get('AFN_DTYPE', 'fp16')]
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    assert abs(proc.max_audio_len - MAX_AUDIO_LEN) < 1e-6, proc.max_audio_len
    # Bypass the one-audio-per-text check (native variant). The base-class checks still run.
    base_validate = type(proc).__mro__[1].validate_inputs

    def validate_inputs(self, audio=None, text=None, **kw):
        return base_validate(self, audio=audio, text=text, **kw)
    type(proc).validate_inputs = validate_inputs
    model = MusicFlamingoForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=dt, attn_implementation='sdpa', device_map=device).eval()
    # The exact prefix the released template produces (system turn + user header), so the hand-built native prompt
    # matches the template byte for byte apart from where the <sound> slots sit.
    probe = proc.apply_chat_template([{'role': 'user', 'content': 'XQX'}], tokenize=False, add_generation_prompt=True)
    pre, post = probe.split('XQX')
    return dict(torch=torch, proc=proc, model=model, dtype=dt, pre=pre, post=post,
                dtname={torch.float16: 'float16', torch.bfloat16: 'bfloat16', torch.float32: 'float32'}[dt])


WIN = 30 * SR          # processor window (samples)
MIN_TAIL = 320         # a last window of <= 320 samples (2 mel frames) yields 0 audio tokens, and the model's
                       # _build_audio_timestamps then indexes past the end (CUDA device-side assert, which kills the
                       # CUDA context for every later item). Such a tail (<= 0.02 s) is dropped before processing.


def _trim(x):
    r = len(x) % WIN
    if 0 < r <= MIN_TAIL and len(x) > WIN:
        return x[:len(x) - r], r / SR
    return x, 0.0


def _parts(question, audios, variant):
    """(parts, clips, mode): parts are ('text', str) / ('audio', k) for the user turn."""
    if variant == 'native' and len(audios) > 1:
        return common.segments(question, len(audios)), list(audios), 'native'
    text, clip = common.concat_form(question, audios)
    # the released template's placement: the single <sound> before the text
    return [('audio', 0), ('text', text)], [clip], ('concat' if len(audios) > 1 else 'native')


def _inputs(state, parts, clips):
    """Processor inputs. Normally the official processor path on the rendered prompt. When the question itself contains
    the literal string '<sound>' (a format placeholder in StreamSegregation), the ids are built piecewise so that this
    text is tokenized as ordinary text instead of as an audio slot; the token boundaries are the same as the processor's
    (special tokens always split the text)."""
    proc = state['proc']
    tok = proc.tokenizer
    literal = any(t == 'text' and proc.audio_token in v for t, v in parts)
    if not literal:
        user = ''.join(v if t == 'text' else proc.audio_token for t, v in parts)
        batch = proc(text=[state['pre'] + user + state['post']], audio=clips, return_tensors='pt')
    else:
        batch = proc(text=[proc.audio_token * len(clips)], audio=clips, return_tensors='pt')
        ids0 = batch['input_ids'][0].tolist()
        runs, cur = [], 0
        for t in ids0:
            if t == proc.audio_token_id:
                cur += 1
            elif cur:
                runs.append(cur); cur = 0
        if cur:
            runs.append(cur)
        assert len(runs) == len(clips), (runs, len(clips))
        enc = lambda x, split=False: tok(x, add_special_tokens=False, split_special_tokens=split)['input_ids']
        ids = enc(state['pre'])
        for t, v in parts:
            if t == 'text':
                ids += enc(v, split=True)
            else:
                ids += [proc.audio_bos_token_id] + [proc.audio_token_id] * runs[v] + [proc.audio_eos_token_id]
        ids += enc(state['post'])
        import torch
        batch['input_ids'] = torch.tensor([ids])
        batch['attention_mask'] = torch.ones_like(batch['input_ids'])
    # CPU-side guard: every window must give >= 1 audio token and the counts must match the placeholders, otherwise
    # the model fails on the GPU with a device-side assert that poisons the process.
    m = batch['input_features_mask'].sum(-1)
    post = ((m - 1) // 2 + 1 - 2) // 2 + 1
    n_tok = int((batch['input_ids'] == proc.audio_token_id).sum())
    if int(post.min()) < 1 or int(post.sum()) != n_tok:
        raise ValueError('audio window/token mismatch: per-window %s, placeholders %d' % (post.tolist(), n_tok))
    return batch, literal


def generate(state, item, audios, variant, seed):
    torch, proc, model = state['torch'], state['proc'], state['model']
    if state.get('dead'):
        # A CUDA device-side assert poisons the context: every later item would fail. Stop the process instead of
        # writing an error storm; the chain script stops too (set -e) and the run resumes after a fix.
        sys.stderr.write('AFN: CUDA context dead after %s; exiting\n' % state['dead'])
        sys.stderr.flush()
        os._exit(86)
    parts, clips, mode = _parts(item['question'], audios, variant)
    trimmed = [_trim(c) for c in clips]
    clips = [c for c, _ in trimmed]
    tail = sum(r for _, r in trimmed)
    trunc = sum(max(0.0, len(c) / SR - MAX_AUDIO_LEN) for c in clips)
    batch, literal = _inputs(state, parts, clips)
    batch = batch.to(model.device)
    batch['input_features'] = batch['input_features'].to(state['dtype'])
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rp = 1.0 if os.environ.get('AFN_GREEDY_PLAIN') == '1' else REP_PEN
    gen = dict(do_sample=False, repetition_penalty=rp, max_new_tokens=int(item['max_new_tokens']))
    try:
        with torch.inference_mode():
            out = model.generate(**batch, **gen)
    except RuntimeError as e:
        if 'device-side assert' in str(e) or 'illegal memory access' in str(e):
            state['dead'] = item['eval_id']
        raise
    comp = out[:, batch['input_ids'].shape[1]:]
    raw = proc.batch_decode(comp, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    n_new = int((comp[0] != proc.tokenizer.pad_token_id).sum())
    meta = dict(truncated_sec=round(trunc, 3), mode=mode, dtype=state['dtname'], gen=gen,
                n_prompt_tokens=int(batch['input_ids'].shape[1]), n_new_tokens=n_new,
                hit_max_tokens=n_new >= gen['max_new_tokens'],
                system_prompt='chat-template default (AF-Next persona)')
    if tail:
        meta['tail_trim_sec'] = round(tail, 4)
    if literal:
        meta['literal_sound_text'] = True
    return dict(text=common.strip_think(raw), raw=raw, meta=meta)
