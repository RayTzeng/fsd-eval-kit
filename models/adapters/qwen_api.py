"""Qwen-Omni API adapter: Alibaba Cloud Model Studio (DashScope), OpenAI-compatible Chat Completions
(user 2026-12-07: cost pilot of Qwen3.5-Omni-Flash via its API; "for the API models, we should be using the lowest
thinking ability").

- Model: QWEN_API_MODEL (default qwen3.5-omni-flash). Pass --model with the same id so records and reports carry it.
- Endpoint: QWEN_API_BASE_URL (default https://dashscope-intl.aliyuncs.com/compatible-mode/v1, the Singapore /
  international endpoint). Keys are region-bound: a Singapore key only works on the Singapore endpoint.
- Key: read from QWEN_API_KEY_FILE (default ~/.config/fsd/qwen_api_key, created by the user, mode 600). The key is
  never printed or written to a record or log.
- Prompt: one user turn of interleaved text and input_audio parts at the positions given by common.segments(question,
  n_audio) -- the native multi-audio form (Qwen3.5-Omni takes up to 250 base64 clips per request). Each clip is a
  base64 data URI ("data:;base64,...") of 16 kHz mono 16-bit WAV; a clip whose base64 would exceed QWEN_B64_CLIP_MAX
  (default 9.5e6 chars, the documented limit is 10 MB per base64 string) is sent as MP3 instead, and if the whole
  request's audio would exceed QWEN_B64_REQ_MAX (default 20e6 chars) the largest WAV clips are switched to MP3 until it
  fits. Text output only: modalities=["text"], so no speech output is generated or billed.
- Streaming: stream=True with stream_options.include_usage (Model Studio requires streaming for omni models that can
  speak; it is harmless for text output). The usage chunk gives prompt tokens by modality (audio / text) and output
  tokens (incl. reasoning_tokens when a thinking model thinks).
- Thinking (variant suffix after the last '_', e.g. pilot_default -> 'default'):
  * 'default': no thinking parameter. Qwen3.5-Omni does not support thinking at all, so this IS the lowest setting.
  * 'none' / 'low' / 'medium' / 'high' / 'xhigh': reasoning_effort=<level> (Qwen3.8-Omni-Flash; 'none' is its lowest).
  * 'nothink': extra_body enable_thinking=False (hybrid Qwen3-Omni-Flash).
- Decoding: Model Studio's defaults (no temperature / top_p override), seed = common.item_seed. max_tokens =
  item['max_new_tokens'] (the harness budget, as for the local lanes) unless the variant is a thinking level
  (low..xhigh), where reasoning counts toward the cap; then no cap and the budget is only recorded.
- Errors (lessons from the Gemini pilot: failed requests may count against quotas, so retry little):
  * 429 Throttling.RateQuota / rate-limit (RPM/TPM): wait QWEN_429_PAUSE s (default 30) and retry, up to QWEN_MAX_429
    times (default 5).
  * any other 429 (Throttling.AllocationQuota, insufficient_quota), 401, 403 (AllocationQuota.FreeTierOnly, Arrearage,
    AccessDenied): the run stops at once (SystemExit 3); the item gets no record and is redone on the next run.
  * 5xx / timeouts / connection errors: retried at most QWEN_MAX_5XX times (default 1) after QWEN_5XX_PAUSE s
    (default 60); then the item fails (error record, redone next run). After QWEN_5XX_STREAK items in a row fail that
    way (default 3) the run stops (SystemExit 4).
  * other 4xx (bad audio, bad parameter): the item fails at once, no retry.
  * Pacing: request starts are spaced at least QWEN_MIN_INTERVAL s apart (default 1.2 s, under the 60 RPM limit).
  Every attempt (outcome, HTTP code, error code/message, request id, tokens) is appended to QWEN_ATTEMPT_LOG (default
  <runs>/qwen_api_logs/attempts.jsonl), never the key.
- QWEN_DRY_RUN=1: build every request (encode, measure sizes) without loading the key or calling the API; the record's
  text is empty and meta.dry_run carries the request sizes.
- meta: usage (prompt / audio / text / cached / output / reasoning tokens), finish reason, model, request id, audio
  formats and base64 sizes, generation settings.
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
import base64
import io
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'harness'))
import common  # noqa: E402

MODEL = os.environ.get('QWEN_API_MODEL', 'qwen3.5-omni-flash')
NAME = MODEL
BASE_URL = os.environ.get('QWEN_API_BASE_URL', 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1')
VARIANTS = {'default': 'no thinking parameter (Qwen3.5-Omni has no thinking mode)',
            'none': 'reasoning_effort none (Qwen3.8-Omni-Flash lowest)', 'low': 'reasoning_effort low',
            'medium': 'reasoning_effort medium', 'high': 'reasoning_effort high', 'xhigh': 'reasoning_effort xhigh',
            'nothink': 'enable_thinking false (Qwen3-Omni-Flash)'}
THINK_LEVELS = ('low', 'medium', 'high', 'xhigh')
SR = 16000
MONO = True
CLIP_MAX = float(os.environ.get('QWEN_B64_CLIP_MAX', '9.5e6'))
REQ_MAX = float(os.environ.get('QWEN_B64_REQ_MAX', '20e6'))
MAX_429 = int(os.environ.get('QWEN_MAX_429', '5'))
PAUSE_429 = float(os.environ.get('QWEN_429_PAUSE', '30'))
MAX_5XX = int(os.environ.get('QWEN_MAX_5XX', '1'))
PAUSE_5XX = float(os.environ.get('QWEN_5XX_PAUSE', '60'))
STREAK_5XX = int(os.environ.get('QWEN_5XX_STREAK', '3'))
MIN_INTERVAL = float(os.environ.get('QWEN_MIN_INTERVAL', '1.2'))
ATTEMPT_LOG = os.environ.get('QWEN_ATTEMPT_LOG', _os.path.join(_cfg.RUNS_DIR, 'qwen_api_logs', 'attempts.jsonl'))
DRY = os.environ.get('QWEN_DRY_RUN') == '1'


def load(device, variant):
    state = dict(client=None, last_start=0.0, streak=0)
    if DRY:
        return state
    from openai import OpenAI
    path = os.path.expanduser(os.environ.get('QWEN_API_KEY_FILE', '~/.config/fsd/qwen_api_key'))
    with open(path) as fh:
        key = fh.read().strip()
    state['client'] = OpenAI(api_key=key, base_url=BASE_URL, timeout=600, max_retries=0)
    return state


def _enc(x, fmt):
    import soundfile as sf
    b = io.BytesIO()
    if fmt == 'wav':
        sf.write(b, x, SR, format='WAV', subtype='PCM_16')
    else:
        sf.write(b, x, SR, format='MP3', subtype='MPEG_LAYER_III')
    return b.getvalue()


def _clips(audios):
    """[(fmt, base64 str)] per clip: WAV unless too large for one base64 string or the request."""
    out = []
    for a in audios:
        b = base64.b64encode(_enc(a, 'wav')).decode('ascii')
        out.append(('wav', b) if len(b) <= CLIP_MAX else ('mp3', base64.b64encode(_enc(a, 'mp3')).decode('ascii')))
    while sum(len(b) for _, b in out) > REQ_MAX:
        wavs = [i for i, (f, _) in enumerate(out) if f == 'wav']
        if not wavs:
            break
        i = max(wavs, key=lambda j: len(out[j][1]))
        out[i] = ('mp3', base64.b64encode(_enc(audios[i], 'mp3')).decode('ascii'))
    return out


def _err(e):
    """(http status, provider error code, message) of an openai SDK exception."""
    code = getattr(e, 'status_code', None)
    ecode, msg = None, str(e)
    body = getattr(e, 'body', None)
    if isinstance(body, dict):
        b = body.get('error', body) if isinstance(body.get('error', body), dict) else body
        ecode = b.get('code') or b.get('type')
        msg = b.get('message') or msg
    return code, ecode, msg


def _log(item, variant, attempt, outcome, code, **kw):
    try:
        os.makedirs(os.path.dirname(ATTEMPT_LOG), exist_ok=True)
        with open(ATTEMPT_LOG, 'a') as fh:
            fh.write(json.dumps(dict(at=time.strftime('%Y-%m-%dT%H:%M:%S'), model=MODEL, variant=variant,
                                     eval_id=item['eval_id'], key=item['key'], attempt=attempt, outcome=outcome,
                                     code=code, **kw), ensure_ascii=False) + '\n')
    except Exception:  # noqa: BLE001
        pass


def _call(client, kw):
    """Streams one completion; returns (text, usage dict, finish reason, request id, model)."""
    text, usage, finish, rid, model = [], None, None, None, None
    stream = client.chat.completions.create(**kw)
    for ch in stream:
        rid = rid or getattr(ch, 'id', None)
        model = model or getattr(ch, 'model', None)
        if getattr(ch, 'usage', None):
            usage = ch.usage.model_dump()
        for c in (ch.choices or []):
            d = c.delta
            if d is not None and getattr(d, 'content', None):
                text.append(d.content)
            if c.finish_reason:
                finish = c.finish_reason
    return ''.join(text), usage, finish, rid, model


def _usage(u):
    if not u:
        return {}
    p = u.get('prompt_tokens_details') or {}
    c = u.get('completion_tokens_details') or {}
    return dict(prompt=u.get('prompt_tokens'), audio=p.get('audio_tokens'), text=p.get('text_tokens'),
                cached=p.get('cached_tokens'), output=u.get('completion_tokens'),
                reasoning=c.get('reasoning_tokens'), output_text=c.get('text_tokens'), total=u.get('total_tokens'),
                raw=u)


def generate(state, item, audios, variant, seed):
    clips = _clips(audios)
    content = []
    for kind, v in common.segments(item['question'], len(audios)):
        if kind == 'text':
            content.append({'type': 'text', 'text': v})
        else:
            fmt, b = clips[v]
            content.append({'type': 'input_audio', 'input_audio': {'data': 'data:;base64,' + b, 'format': fmt}})
    level = variant.split('_')[-1]
    gen = dict(seed=seed % (2 ** 31), modalities=['text'], stream=True)
    if level not in THINK_LEVELS:
        gen['max_tokens'] = item['max_new_tokens']
    extra = {}
    if level in ('none',) + THINK_LEVELS:
        gen['reasoning_effort'] = level
    elif level == 'nothink':
        extra['enable_thinking'] = False
    b64 = [len(b) for _, b in clips]
    sizes = dict(formats=[f for f, _ in clips], b64_chars=b64, b64_total=sum(b64),
                 request_bytes=len(json.dumps(content)))
    if DRY:
        return dict(text='', raw='', meta=dict(api_model=MODEL, dry_run=sizes, gen=gen, extra_body=extra,
                                                n_parts=len(content), item_budget=item['max_new_tokens']))
    kw = dict(model=MODEL, messages=[{'role': 'user', 'content': content}],
              stream_options={'include_usage': True}, **gen)
    if extra:
        kw['extra_body'] = extra
    t0, tries, n429, n5xx, last = time.time(), 0, 0, 0, None
    while True:
        tries += 1
        gap = state['last_start'] + MIN_INTERVAL - time.time()
        if gap > 0:
            time.sleep(gap)
        state['last_start'] = time.time()
        try:
            text, usage, finish, rid, rmodel = _call(state['client'], kw)
            _log(item, variant, tries, 'ok', 200, request_id=rid, prompt=(usage or {}).get('prompt_tokens'),
                 output=(usage or {}).get('completion_tokens'))
            break
        except Exception as e:  # noqa: BLE001
            code, ecode, msg = _err(e)
            last = '%s %s %s: %s' % (type(e).__name__, code, ecode, str(msg)[:1500])
            _log(item, variant, tries, 'error', code, ecode=ecode, msg=str(msg)[:2000])
            ec = str(ecode or '') + ' ' + str(msg or '')
            if code == 429 and ('RateQuota' in ec or 'rate limit' in ec.lower() or 'limit_requests' in ec) \
                    and 'AllocationQuota' not in ec and 'insufficient_quota' not in ec:
                if n429 >= MAX_429:
                    print('QWEN STOP (rate limit persists): %s' % last[:600], flush=True)
                    raise SystemExit(3)
                n429 += 1
                time.sleep(PAUSE_429 + random.random() * 5)
                continue
            if code in (401, 402, 403, 429):
                print('QWEN STOP (quota/auth/billing): %s' % last[:1200], flush=True)
                raise SystemExit(3)
            if code is None or code >= 500:   # timeouts, connection errors, 5xx
                if n5xx < MAX_5XX:
                    n5xx += 1
                    time.sleep(PAUSE_5XX + random.random() * 10)
                    continue
                state['streak'] += 1
                if state['streak'] >= STREAK_5XX:
                    print('QWEN STOP (%d items in a row failed with 5xx/network): %s' % (state['streak'], last[:300]),
                          flush=True)
                    raise SystemExit(4)
            raise
    state['streak'] = 0
    meta = dict(api_model=MODEL, response_model=rmodel, request_id=rid, finish=finish, usage=_usage(usage),
                tries=tries, retried_error=last if tries > 1 else None, audio=sizes, mode='native',
                gen=dict(gen, extra_body=extra or None), item_budget=item['max_new_tokens'],
                api_sec=round(time.time() - t0, 3), truncated_sec=0.0)
    return dict(text=common.strip_think(text).strip(), raw=text, meta=meta)
