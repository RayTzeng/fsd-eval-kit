"""AudioFlamingo3 (nvidia/audio-flamingo-3-hf), no think adapter -- lane AF3 of the 2026-11-25 model run.

Variants
- main:   every item. A multi-audio item goes through common.concat_form (clips joined with 1 s of silence plus a
          note in the prompt), so the model always sees one <sound>.
- native: multi-audio items (run with --only-multi). The clips go in as separate audios in one prompt, with one
          <sound> placeholder at each common.segments audio position. The stock AudioFlamingo3Processor refuses this
          (validate_inputs demands one audio per text); MultiAudioAF3Processor below relaxes only that check and
          instead checks that the prompt holds exactly one <sound> per clip. The base ProcessorMixin then expands the
          i-th <sound> with the i-th clip's tokens, and the model's masked_scatter fills them in the same order.

Prompt: the model's own chat template (it inserts its default system turn "You are a helpful assistant."); the user
turn is the question verbatim, with <sound> where the audio goes. The template itself would always put a single <sound>
before the text, which is exactly what the main variant does; the prompt string is built by hand so the native variant
can interleave several.

Decoding: the checkpoint's generation_config.json (greedy; no sampling, no repetition penalty), max_new_tokens from the
item. Output: AF3's canned ASR framing ('The spoken content of the audio is "..."') is stripped only when the output
starts with it, with the processor's own strip routine (the card's strip_prefix=True); raw keeps the full decode.

Memory fix (sm75): with batch 1 and no padding, transformers' SDPA path passes enable_gqa=True, which torch 2.5 can
serve only with the O(n^2) math kernel when FlashAttention is unavailable (Turing); a 463 s clip (11.6k tokens) then
asks for a 14 GiB fp32 score matrix and OOMs. load() therefore patches transformers.integrations.sdpa_attention.
use_gqa_in_sdpa to return False in this process (KV heads are repeated with repeat_kv instead), so the memory-efficient
kernel is used. Same maths, no site-packages edit.

Env overrides (for the parity check only): AF3_DTYPE=bf16|fp16|fp32, AF3_ATTN=sdpa|eager.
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
import time

import numpy as np
import torch

sys.path.insert(0, _os.path.join(_KIT, 'models', 'harness'))
import common  # noqa: E402

NAME = 'AudioFlamingo3'
MODEL_ID = 'nvidia/audio-flamingo-3-hf'
VARIANTS = {
    'main': 'all items; multi-audio clips concatenated with 1 s silence + a layout note (common.concat_form)',
    'native': 'multi-audio items only; clips passed as separate audios at common.segments positions '
              '(processor 1:1 check bypassed)',
}
SR = 16000
MONO = True
MAX_AUDIO_SEC = 600.0
PREFIXES = ('The spoken content of the audio is', 'The transcription of the audio is',
            'The content of the input audio is')
DTYPES = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}


def _processor_class():
    from transformers import AudioFlamingo3Processor
    from transformers.processing_utils import ProcessorMixin

    class MultiAudioAF3Processor(AudioFlamingo3Processor):
        """AudioFlamingo3Processor without the one-audio-per-text check. One prompt may carry several <sound>
        placeholders; each must have exactly one audio."""

        def validate_inputs(self, audio=None, text=None, **kwargs):
            ProcessorMixin.validate_inputs(self, audio=audio, text=text, **kwargs)
            if text is not None and audio is not None:
                n_tok = sum(t.count(self.audio_token) for t in text)
                if n_tok != len(audio):
                    raise ValueError('prompt has %d %s placeholders but %d audios' % (n_tok, self.audio_token,
                                                                                     len(audio)))

    return MultiAudioAF3Processor


def _patch_sdpa_gqa():
    import transformers.integrations.sdpa_attention as sa
    if os.environ.get('AF3_KEEP_GQA') != '1':
        sa.use_gqa_in_sdpa = lambda attention_mask, key, value: False
        return True
    return False


def load(device, variant):
    from transformers import AudioFlamingo3ForConditionalGeneration
    patched = _patch_sdpa_gqa()
    dname = os.environ.get('AF3_DTYPE', 'fp16')
    attn = os.environ.get('AF3_ATTN', 'sdpa')
    proc = _processor_class().from_pretrained(MODEL_ID)
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=DTYPES[dname], attn_implementation=attn, device_map=device).eval()
    gc = model.generation_config
    gen = dict(do_sample=False, num_beams=1, repetition_penalty=1.0)
    print('AF3 loaded: dtype=%s attn=%s gen_config(do_sample=%s, max_new_tokens=%s)'
          % (dname, attn, gc.do_sample, gc.max_new_tokens), flush=True)
    return dict(proc=proc, model=model, device=device, dtype=DTYPES[dname], dname=dname, attn=attn, gen=gen,
                gqa_repeat_kv=patched)


def _prompt(proc, user_text):
    conv = [{'role': 'user', 'content': user_text}]
    return proc.tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)


def build(state, item, audios, variant):
    """(parts, list of audio arrays in placeholder order, mode). parts: ('text', str) / ('audio', i), i indexing the
    returned audio list."""
    if variant == 'native' and len(audios) > 1:
        parts, order = [], []
        for kind, v in common.segments(item['question'], len(audios)):
            if kind == 'text':
                parts.append(('text', v))
            else:
                parts.append(('audio', len(order)))
                order.append(audios[v])
        return parts, order, 'native'
    q, a = common.concat_form(item['question'], audios)
    return [('audio', 0), ('text', q)], [a], ('concat' if len(audios) > 1 else 'native')


def _inputs(state, parts, auds, force_piecewise=False):
    """Processor inputs. Normally the official processor on the rendered prompt. When the question text itself holds
    the literal string '<sound>' (a format placeholder in StreamSegregation__TimeLocalizedSoundDominance), the ids are
    built piecewise: chat-template prefix, each text part tokenized with split_special_tokens=True (so '<sound>' is
    ordinary text), each audio slot as the processor's own run of audio tokens, then the template suffix. Every part
    boundary sits next to a special token (<sound>, <|im_start|>, <|im_end|>), where the tokenizer splits anyway, so
    the ids equal the processor's except for the literal text (checked on non-literal items: identical)."""
    proc = state['proc']
    tok = proc.tokenizer
    literal = any(t == 'text' and proc.audio_token in v for t, v in parts)
    user = ''.join(v if t == 'text' else proc.audio_token for t, v in parts)
    if not (literal or force_piecewise):
        batch = proc(text=[_prompt(proc, user)], audio=auds, return_tensors='pt')
    else:
        batch = proc(text=['\n'.join([proc.audio_token] * len(auds))], audio=auds, return_tensors='pt')
        ids0 = batch['input_ids'][0].tolist()
        runs, cur = [], 0
        for t in ids0:
            if t == proc.audio_token_id:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        if cur:
            runs.append(cur)
        if len(runs) != len(auds):
            raise ValueError('audio token runs %s for %d clips' % (runs, len(auds)))
        pre, post = _prompt(proc, 'XQX').split('XQX')
        enc = lambda x, split=False: tok(x, add_special_tokens=False, split_special_tokens=split)['input_ids']  # noqa
        merged = []   # adjacent text parts are joined, so every piece boundary is a special token
        for t, v in parts:
            if t == 'text' and merged and merged[-1][0] == 'text':
                merged[-1] = ('text', merged[-1][1] + v)
            else:
                merged.append((t, v))
        ids = enc(pre)
        for t, v in merged:
            ids += enc(v, split=True) if t == 'text' else [proc.audio_token_id] * runs[v]
        ids += enc(post)
        batch['input_ids'] = torch.tensor([ids])
        batch['attention_mask'] = torch.ones_like(batch['input_ids'])
    # CPU-side guard: the placeholder count must equal the encoder's valid frames (sum over 30 s windows), otherwise
    # masked_scatter fails on the GPU. A last window of <= 318 samples gets 0 tokens, but the processor counts tokens
    # from the summed window lengths, so the totals still agree (checked for tails 0-800 samples); AF3 has no
    # per-window timestamp step, so such a window just adds nothing.
    m = batch['input_features_mask'].sum(-1)
    n_valid = int((((m - 1) // 2 + 1 - 2) // 2 + 1).clamp(min=0).sum())
    n_tok = int((batch['input_ids'] == proc.audio_token_id).sum())
    if n_valid != n_tok:
        raise ValueError('audio frames/placeholder mismatch: %d valid vs %d placeholders' % (n_valid, n_tok))
    return batch, literal


def generate(state, item, audios, variant, seed):
    proc, model = state['proc'], state['model']
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    parts, auds, mode = build(state, item, audios, variant)
    for a in auds:
        if a.shape[0] == 0:
            raise ValueError('empty audio clip')
    trunc = sum(max(0.0, a.shape[0] / SR - MAX_AUDIO_SEC) for a in auds)
    batch, literal = _inputs(state, parts, auds)
    batch = batch.to(model.device)
    batch['input_features'] = batch['input_features'].to(state['dtype'])
    n_in = batch['input_ids'].shape[1]
    n_audio_tok = int((batch['input_ids'] == proc.audio_token_id).sum())
    mnt = int(item['max_new_tokens'])
    with torch.inference_mode():
        out = model.generate(**batch, max_new_tokens=mnt, **state['gen'])
    new = out[0, n_in:]
    raw = proc.tokenizer.decode(new, skip_special_tokens=True)
    s = raw.strip()
    stripped = s.startswith(PREFIXES)
    text = proc._strip_assistant_prefix_and_quotes(s) if stripped else s
    text = common.strip_think(text)
    finished = bool(len(new) and int(new[-1]) in (proc.tokenizer.eos_token_id, model.generation_config.eos_token_id))
    meta = dict(
        truncated_sec=round(trunc, 3), mode=mode, dtype=state['dname'], attn=state['attn'],
        sdpa_gqa_repeat_kv=state['gqa_repeat_kv'],
        gen=dict(state['gen'], max_new_tokens=mnt), n_clips_in_prompt=len(auds), n_audio_tokens=n_audio_tok,
        n_prompt_tokens=n_in, n_new_tokens=int(len(new)), hit_max_new_tokens=(len(new) >= mnt and not finished),
        prefix_stripped=stripped,
        downmixed=any(e.get('channels') == 'keep' or any(p.get('channels') == 'keep' for p in e.get('concat') or [])
                      for e in item['audio']),
        system_prompt='model default (chat template): You are a helpful assistant.',
    )
    if literal:
        meta['literal_sound_text'] = True
    return dict(text=text, raw=raw, meta=meta)
