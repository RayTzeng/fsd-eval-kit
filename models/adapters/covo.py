"""Covo-Audio-Chat (tencent/Covo-Audio-Chat) adapter -- lane COVO, round 2 of the model run (2026-11-29; see
eval/models/PLAN.md "Round 2" and MODEL_FACTS.md R2.3). Licence: academic use only.

Model: remote code CovoAudioForCausalLM (Qwen2.5-7B LLM, vocab 168,055 = 151,671 text + 16,384 discrete audio ids,
Whisper-large-v3 encoder, 8x conv/MLP adapter), loaded with from_pretrained(trust_remote_code) in fsd-enrich
(transformers 5.18). Nothing in site-packages or the HF snapshot is edited; the two fixes below are per-instance
monkeypatches.

Prompt (built by hand, the chat-template layout):
    <|im_start|>system\\n{SYS}<|im_end|>\\n<|im_start|>user\\n{segments}<|im_end|>\\n<|im_start|>assistant\\n
  where {segments} is common.segments(question, n_audio): the question verbatim, with each audio slot replaced by
  <|begofcAUDIO|><|cAUDIO|>*n_k<|endofcAUDIO|> (an untagged single clip goes first, as in the official prompt, which
  puts the audio span first in the user turn). SYS is chosen by COVO_SYS:
    default  -> "You are a helpful assistant." (the chat template's default). CHOSEN (lanes/COVO_STATUS.md): on the
                30-item A/B it followed the format instructions; the persona prompt cut 14/30 answers off after ~5-7
                text tokens (the model emits <|im_end|> where its trained 5-text/15-audio pattern wants audio).
    persona  -> the official Chinese persona prompt of get_dialog_prompt, verbatim (kept for reference only).

Text only: a logits processor sets every id >= 151,671 (the discrete speech tokens) and the six audio-span markers
151,665-151,670 to -inf, so the decode is text; the output is also filtered to ids < len(tokenizer) before decoding.

Audio: SR = 24000 (the model's input rate; it resamples to 16 kHz itself). Per clip, as get_dialog_prompt: crop to a
10 ms multiple, zero-pad to a 480-sample multiple, n_k = calc_seq_len(frames_100Hz), split into 30 s segments; each
segment is padded to 30 s and encoded by Whisper (1500 frames -> 188 tokens after the adapter). No length cap
(truncated_sec is always 0).

Patch 1 (fp16): the shipped audio_encoder casts the log-mel to bfloat16, which mismatches fp16/fp32 Whisper weights;
the patched encoder casts to the encoder's dtype.
Patch 2 (multi-clip, COVO_MULTI=native, the default): the shipped audio_encoder concatenates the padded outputs of
all segments and the caller keeps the first sum(n_k) rows, so with 2+ clips clip 1's padding tail would fill clip 2's
slots. The patched encoder takes one segment list per clip, encodes all segments in one Whisper batch, then trims each
clip to its own n_k before concatenating, so the k-th <|cAUDIO|> span gets exactly clip k's features. For one clip
this is identical to the shipped code. COVO_MULTI=concat instead uses common.concat_form (1 s silence + layout note).

Decoding: example.py round 0 = greedy (empty generation_config) + repetition_penalty 1.05. Its extra
WindowedRepetitionPenaltyLogitsProcessor(1.05, window 8) is commented "to ensure the quality of audio generation" and
is NOT used (text-only output); recorded in meta.gen. EOS = <|im_end|> or <|endoftext|>.

Loading under transformers 5.18 (in-process only): the remote CovoAudioConfig.from_dict ignores return_unused_kwargs, so
the config object is built from config.json and passed to from_pretrained; the wrapper class is marked _supports_sdpa
(its Qwen2 and Whisper submodules do support SDPA; asserted after load); and the module's mel_filters() looks for
assets/ in HF_HOME/modules where trust_remote_code does not copy it, so it is pointed at the snapshot's file.

dtype fp16 + SDPA on the RTX 8000. As in adapters/af3.py, transformers' use_gqa_in_sdpa is patched to False in this
process so batch-1 calls get the memory-efficient kernel (same maths).
Env: COVO_DTYPE=fp16|fp32|bf16, COVO_DEVICE_MAP=auto (spread over visible GPUs, for the fp32 reference),
COVO_SYS=default|persona, COVO_MULTI=native|concat.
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
import types

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'harness'))
import common  # noqa: E402

NAME = 'Covo-Audio-Chat'
VARIANTS = {'main': 'text only (speech ids blocked), native per-clip multi-audio encoding, greedy + rep 1.05'}
SR = 24000
MONO = True

REPO = 'tencent/Covo-Audio-Chat'
REV = 'eea9ecc9e420a5c5941ecbeb6c455f102625e2f6'
SEG = 720000          # 30 s at 24 kHz
HOP = SR // 100
MULT = 480
AUDIO_ID0 = 151671    # first discrete speech-token id
MARKERS = list(range(151665, 151671))   # <|begofcAUDIO|> .. <|endofdAUDIO|>
DTYPES = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}

PERSONA = """你是"小腾"，英文名是"Covo"，由腾讯开发的AI助手。
1、请使用简洁、口语化的语言和用户聊天，你的态度积极、耐心，像一位值得信赖的朋友。
2、不要使用列表或编号，避免输出网址、表情符号和复杂的公式。
3、不评价竞争对手，不发表主观政治观点，针对色情类、政治类、恐怖类、歧视类、暴力类的用户问题，你要妥善应对潜在的安全风险，并给出幽默，情绪安抚以及安全的劝导。
请用文本和音频进行对话，交替生成5个文本token和15个音频token，音频部分使用发音人：default_female"""
SYSTEMS = {'default': 'You are a helpful assistant.', 'persona': PERSONA}
SYS_KEY = os.environ.get('COVO_SYS', 'default')
MULTI = os.environ.get('COVO_MULTI', 'native')


def _snapshot():
    os.environ.setdefault('HF_HOME', _cfg.hf_home())
    from huggingface_hub import snapshot_download
    return snapshot_download(REPO, revision=REV, ignore_patterns=['token2wav/*'])


def _patch_sdpa_gqa():
    import transformers.integrations.sdpa_attention as sa
    sa.use_gqa_in_sdpa = lambda attention_mask, key, value: False


def _make_encoder(mod):
    """The per-clip audio encoder (patches 1 and 2). wavs: list over clips of lists of <=30 s 24 kHz segments."""
    import torchaudio

    def audio_encoder(self, wavs, device):
        if wavs and torch.is_tensor(wavs[0]):      # shipped call form (one clip): a flat list of segments
            wavs = [wavs]
        res = torchaudio.transforms.Resample(24000, 16000).to(device)
        enc_dt = next(self.encoder.parameters()).dtype
        enc_dev = next(self.encoder.parameters()).device
        mels, owner = [], []
        for k, segs in enumerate(wavs):
            for w in segs:
                a = mod.pad_or_trim(res(w.to(device)))
                mels.append(mod.log_mel_spectrogram(a, n_mels=128).to(enc_dt))
                owner.append(k)
        feats = self.encoder(torch.stack(mels).to(enc_dev)).last_hidden_state
        feats = self.audio_adapter(feats.to(next(self.audio_adapter.parameters()).device))   # (S, 188, H)
        out = []
        for k, segs in enumerate(wavs):
            f = feats[[i for i, o in enumerate(owner) if o == k]].reshape(-1, feats.shape[-1])
            n = mod.calc_seq_len(sum(len(w) for w in segs) * 100 // SR)
            out.append(f[:n])
        return torch.cat(out).unsqueeze(0)
    return audio_encoder


class _BlockAudio:
    """LogitsProcessor: speech ids and audio-span markers can never be generated."""
    def __call__(self, input_ids, scores):
        scores[:, AUDIO_ID0:] = -float('inf')
        scores[:, MARKERS] = -float('inf')
        return scores


def load(device, variant):
    from transformers import LogitsProcessorList
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.models.qwen2 import Qwen2TokenizerFast
    _patch_sdpa_gqa()
    d = _snapshot()
    dt = DTYPES[os.environ.get('COVO_DTYPE', 'fp16')]
    dmap = 'auto' if os.environ.get('COVO_DEVICE_MAP') == 'auto' else device
    tok = Qwen2TokenizerFast.from_pretrained(d)     # as example.py
    cls = get_class_from_dynamic_module('modeling_covo_audio.CovoAudioForCausalLM', d)
    # the remote CovoAudioConfig.from_dict ignores return_unused_kwargs (from_pretrained's config path then fails to
    # unpack), so the config object is built from config.json and passed in
    import json
    cfg = get_class_from_dynamic_module('configuration_covo_audio.CovoAudioConfig', d).from_dict(
        json.load(open(os.path.join(d, 'config.json'))))
    cls._supports_sdpa = True    # the wrapper has no attention of its own; the Qwen2 / Whisper submodules support SDPA
    model = cls.from_pretrained(d, config=cfg, dtype=dt, attn_implementation='sdpa', device_map=dmap).eval()
    attn = (model.llm.config._attn_implementation, model.encoder.config._attn_implementation)
    assert attn == ('sdpa', 'sdpa'), attn
    mod = sys.modules[type(model).__module__]
    # the remote module looks for assets/mel_filters.npz next to its cached copy in HF_HOME/modules, where
    # trust_remote_code does not copy assets; point it at the snapshot's copy instead (same file)
    filt = np.load(os.path.join(d, 'assets', 'mel_filters.npz'), allow_pickle=False)
    filt = {n: torch.from_numpy(filt['mel_%d' % n]) for n in (80, 128)}
    mod.mel_filters = lambda device, n_mels: filt[n_mels].to(device)
    model.audio_encoder = types.MethodType(_make_encoder(mod), model)
    ids = tok.convert_tokens_to_ids(['<|begofcAUDIO|>', '<|cAUDIO|>', '<|endofcAUDIO|>', '<|im_end|>', '<|endoftext|>'])
    assert ids[1] == 151666 and len(tok) == AUDIO_ID0, (ids, len(tok))
    return dict(model=model, tok=tok, mod=mod, dtype=dt, eos=ids[3:], lp=LogitsProcessorList([_BlockAudio()]),
                in_dev=model.llm.get_input_embeddings().weight.device)


def _prep(x):
    """get_dialog_prompt's waveform handling: crop to 10 ms, pad to 480 samples, 30 s segments."""
    w = torch.from_numpy(np.ascontiguousarray(x)).float()
    w = w[: len(w) // HOP * HOP]
    pad = (len(w) + MULT - 1) // MULT * MULT - len(w)
    if pad > 0:
        w = torch.nn.functional.pad(w, (0, pad))
    if len(w) == 0:
        w = torch.zeros(MULT)
    return [w[i:i + SEG] for i in range(0, len(w), SEG)], w


def build(state, question, audios):
    """(prompt string, per-clip segment lists in prompt order, mode)."""
    mod = state['mod']
    if MULTI == 'concat' and len(audios) > 1:
        q, joined = common.concat_form(question, audios, gap=1.0, sr=SR)
        parts, audios, mode = [('audio', 0), ('text', q)], [joined], 'concat'
    else:
        parts, mode = common.segments(question, len(audios)), 'native'
    body, clips = '', []
    for kind, v in parts:
        if kind == 'text':
            body += v
        else:
            segs, w = _prep(audios[v])
            n = mod.calc_seq_len(len(w) * 100 // SR)
            body += '<|begofcAUDIO|>' + '<|cAUDIO|>' * n + '<|endofcAUDIO|>'
            clips.append(segs)
    prompt = ('<|im_start|>system\n' + SYSTEMS[SYS_KEY] + '<|im_end|>\n<|im_start|>user\n' + body
              + '<|im_end|>\n<|im_start|>assistant\n')
    return prompt, clips, mode


def generate(state, item, audios, variant, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)
    model, tok = state['model'], state['tok']
    prompt, clips, mode = build(state, item['question'], audios)
    enc = tok(prompt, return_tensors='pt').to(state['in_dev'])
    dev = state['in_dev']
    wavs = [[s.to(dev) for s in segs] for segs in clips]
    gen = dict(do_sample=False, num_beams=1, repetition_penalty=1.05, max_new_tokens=int(item['max_new_tokens']))
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
    with torch.inference_mode():
        out = model.generate(input_ids=enc.input_ids, attention_mask=enc.attention_mask, wavs=wavs,
                             logits_processor=state['lp'], eos_token_id=state['eos'], pad_token_id=state['eos'][1],
                             temperature=None, top_p=None, top_k=None, **gen)
    seq = out.sequences if hasattr(out, 'sequences') else out
    new = seq[0, enc.input_ids.shape[1]:]
    n_audio_tok = int((new >= AUDIO_ID0).sum())
    raw = tok.decode(new[new < AUDIO_ID0], skip_special_tokens=False)
    txt = tok.decode(new[new < AUDIO_ID0], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    hit_cap = bool(len(new) >= gen['max_new_tokens'] and int(new[-1]) not in state['eos'])
    return dict(text=common.strip_think(txt), raw=raw, meta=dict(
        truncated_sec=0.0, truncated=False, mode=mode, n_clips_encoded=len(clips),
        dtype=str(state['dtype']).replace('torch.', ''), attn='sdpa', system_prompt=SYS_KEY,
        n_prompt_tokens=int(enc.input_ids.shape[1]), n_new_tokens=int(len(new)), n_audio_tokens_out=n_audio_tok,
        hit_max_new_tokens=hit_cap,
        peak_gib=round(max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2 ** 30, 2)
        if torch.cuda.is_available() else None,
        downmixed=any(a.get('channels') == 'keep' or any(q.get('channels') == 'keep' for q in a.get('concat', []))
                      for a in item['audio']),
        gen=dict(gen, seed=seed, blocked_ids='>=151671 + 151665-151670', windowed_rep_penalty=None,
                 source='example.py round 0 (greedy, repetition_penalty 1.05), speech ids blocked')))
