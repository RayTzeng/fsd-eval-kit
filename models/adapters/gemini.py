"""Gemini API adapter (user 2026-12-07: pilot of Gemini-3.8-Flash and Gemini-3.5-Flash-Lite to estimate the cost of
a full run, or whether the free tier is enough).

- Model: GEMINI_MODEL (default gemini-3.8-flash; the pilot also runs gemini-3.5-flash-lite). Pass --model with the
  same id so records and reports carry it.
- Key: read from GEMINI_KEY_FILE (default ~/.config/fsd/gemini_key, created by the user, mode 600). The key is never
  printed or written to a record.
- Prompt: one user turn of interleaved text and audio parts at the positions given by common.segments(question,
  n_audio) -- the native multi-audio form, as for Qwen2.5-Omni. Each clip is sent inline as 16 kHz mono FLAC (the API
  downsamples audio to 16 kbps mono anyway, and counts 32 tokens per second). A request over 18 MB of audio goes through
  the Files API instead.
- Decoding: Google's defaults (Gemini 3 docs advise keeping temperature at 1.0), seed = common.item_seed. No
  max_output_tokens, because thinking tokens count toward it and a cap would cut answers; the item's own budget is
  only recorded. Variants set the thinking level by their last '_' part: 'default' (the model's own), 'low',
  'medium', 'high', 'minimal' (user 2026-12-07: API models run at the LOWEST level -- MINIMAL, falling back to LOW if
  the API rejects MINIMAL; the level used is meta.thinking_level).
- Errors (rewritten 2026-12-07 after the pilot: on the free tier every attempt, failed 503s included, counts against
  the daily request quota):
  * 429 with a per-minute quotaId: wait the server's retryDelay (+2 s) and retry (up to GEMINI_MAX_429 times, default 5).
  * any other 429 (per-day or an unknown quota): the run stops at once (SystemExit 3), so no further requests are spent;
    the item gets no record and is redone on the next run.
  * 5xx: retried at most GEMINI_MAX_5XX times (default 1) after GEMINI_5XX_PAUSE s (default 90); then the item fails
    (error record, redone on the next run). After GEMINI_5XX_STREAK items in a row fail that way (default 3) the run
    stops (SystemExit 4) instead of burning the quota during a demand spike.
  * Pacing: request starts are spaced at least GEMINI_MIN_INTERVAL s apart (default 4.2 s = under 15 RPM).
  Every attempt (outcome, HTTP code, quotaId / quotaValue / retryDelay of a 429, prompt tokens) is appended to
  GEMINI_ATTEMPT_LOG (default <runs>/gemini_logs/attempts.jsonl), never the key.
- meta: usage (prompt / audio / text / output / thinking tokens), finish reason, model version, response id.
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
import io
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'harness'))
import common  # noqa: E402

MODEL = os.environ.get('GEMINI_MODEL', 'gemini-3.8-flash')
NAME = MODEL
VARIANTS = {'default': "the model's default thinking level", 'low': 'thinking_level LOW',
            'minimal': 'thinking_level MINIMAL', 'medium': 'thinking_level MEDIUM', 'high': 'thinking_level HIGH'}
SR = 16000
MONO = True
INLINE_MAX = 18 * 1024 * 1024
MAX_429 = int(os.environ.get('GEMINI_MAX_429', '5'))
MAX_5XX = int(os.environ.get('GEMINI_MAX_5XX', '1'))
PAUSE_5XX = float(os.environ.get('GEMINI_5XX_PAUSE', '90'))
STREAK_5XX = int(os.environ.get('GEMINI_5XX_STREAK', '3'))
MIN_INTERVAL = float(os.environ.get('GEMINI_MIN_INTERVAL', '4.2'))
# free-tier requests per day per model, from the 429s of 2026-12-07; GEMINI_PAID=1 lifts the paid-traffic guard
FREE_RPD = {} if os.environ.get('GEMINI_PAID') == '1' else {'gemini-3.8-flash': 20, 'gemini-3.5-flash-lite': 500}
# lowest thinking level the API accepted per model (2026-12-10: 3.8 Flash rejects MINIMAL with a 400, and on the
# free tier that 400 cost a request at the start of every run; the accepted level is now remembered across runs)
LEVEL_CACHE = _os.path.join(_cfg.RUNS_DIR, 'gemini_logs', 'thinking_level_ok.json')
ATTEMPT_LOG = os.environ.get('GEMINI_ATTEMPT_LOG', _os.path.join(_cfg.RUNS_DIR, 'gemini_logs', 'attempts.jsonl'))


def load(device, variant):
    from google import genai
    path = os.path.expanduser(os.environ.get('GEMINI_KEY_FILE', '~/.config/fsd/gemini_key'))
    with open(path) as fh:
        key = fh.read().strip()
    lv = None
    try:
        lv = json.load(open(LEVEL_CACHE)).get(MODEL)
    except (OSError, ValueError):
        pass
    return dict(client=genai.Client(api_key=key), last_start=0.0, streak=0, level_ok=lv, level_cached=lv,
                ok_today=_ok_since_reset())


def _ok_since_reset():
    """Successful requests of this model logged since the last free-tier reset (midnight Pacific)."""
    import datetime
    from zoneinfo import ZoneInfo
    pt = datetime.datetime.now(ZoneInfo('America/Los_Angeles'))
    reset = pt.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(ZoneInfo('America/Chicago'))
    since = reset.strftime('%Y-%m-%dT%H:%M:%S')
    n = 0
    try:
        for l in open(ATTEMPT_LOG):
            r = json.loads(l)
            if r.get('model') == MODEL and r.get('outcome') == 'ok' and r.get('at', '') >= since:
                n += 1
    except (OSError, ValueError):
        pass
    return n


def _flac(x):
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, x, SR, format='FLAC', subtype='PCM_16')
    return b.getvalue()


def _usage(u):
    if u is None:
        return {}
    det = {}
    for d in (u.prompt_tokens_details or []):
        det[str(d.modality).split('.')[-1].lower()] = d.token_count
    return dict(prompt=u.prompt_token_count, prompt_by_modality=det, output=u.candidates_token_count,
                thinking=u.thoughts_token_count, cached=u.cached_content_token_count, total=u.total_token_count,
                traffic=str(u.traffic_type) if u.traffic_type else None)


def _quota(e):
    """quotaId / quotaValue / quotaMetric / retryDelay from a 429's details."""
    out = {}
    try:
        for d in (e.details or {}).get('error', {}).get('details', []):
            for v in d.get('violations', []) or []:
                out.update(quotaId=v.get('quotaId'), quotaValue=v.get('quotaValue'), quotaMetric=v.get('quotaMetric'))
            if 'retryDelay' in d:
                out['retryDelay'] = d['retryDelay']
    except Exception:  # noqa: BLE001
        pass
    return out


def _delay(s):
    try:
        return min(float(str(s).rstrip('s')), 300.0)
    except (TypeError, ValueError):
        return 60.0


def _log(item, variant, attempt, outcome, code, **kw):
    try:
        os.makedirs(os.path.dirname(ATTEMPT_LOG), exist_ok=True)
        with open(ATTEMPT_LOG, 'a') as fh:
            fh.write(json.dumps(dict(at=time.strftime('%Y-%m-%dT%H:%M:%S'), model=MODEL, variant=variant,
                                     eval_id=item['eval_id'], key=item['key'], attempt=attempt, outcome=outcome,
                                     code=code, **kw), ensure_ascii=False) + '\n')
    except Exception:  # noqa: BLE001
        pass


def generate(state, item, audios, variant, seed):
    from google.genai import types
    client = state['client']
    blobs = [_flac(a) for a in audios]
    via_files = sum(len(b) for b in blobs) > INLINE_MAX
    uploaded = []
    parts = []
    for kind, v in common.segments(item['question'], len(audios)):
        if kind == 'text':
            parts.append(types.Part.from_text(text=v))
        elif via_files:
            f = client.files.upload(file=io.BytesIO(blobs[v]), config=dict(mime_type='audio/flac'))
            uploaded.append(f)
            parts.append(types.Part.from_uri(file_uri=f.uri, mime_type='audio/flac'))
        else:
            parts.append(types.Part.from_bytes(data=blobs[v], mime_type='audio/flac'))
    cfg = dict(seed=seed % (2 ** 31))
    level = variant.split('_')[-1]   # 'pilot_low' -> 'low'
    # 'minimal' = the lowest level the model accepts (user 2026-12-07: API models run at the lowest thinking level):
    # MINIMAL, else LOW if the API rejects MINIMAL with a 400 about thinking; the accepted level is cached per run and
    # recorded as meta.thinking_level
    chain = (['MINIMAL', 'LOW'] if level == 'minimal' else [level.upper()] if level in ('low', 'medium', 'high')
             else [None])
    if state.get('level_ok') in chain:
        chain = chain[chain.index(state['level_ok']):]
    t0, tries, n429, n5xx, last = time.time(), 0, 0, 0, None
    try:
        while True:
            tries += 1
            gap = state['last_start'] + MIN_INTERVAL - time.time()
            if gap > 0:
                time.sleep(gap)
            state['last_start'] = time.time()
            if chain[0]:
                cfg['thinking_config'] = types.ThinkingConfig(thinking_level=chain[0])
            try:
                r = client.models.generate_content(model=MODEL, contents=[types.Content(role='user', parts=parts)],
                                                   config=types.GenerateContentConfig(**cfg))
                u = r.usage_metadata
                _log(item, variant, tries, 'ok', 200, prompt=getattr(u, 'prompt_token_count', None))
                state['ok_today'] += 1
                # paid-traffic guard (no paid usage until the user says billing is approved): stop if a response
                # carries a traffic type, or if more requests succeed today than the free tier allows
                if (getattr(u, 'traffic_type', None) or
                        (FREE_RPD.get(MODEL) and state['ok_today'] > FREE_RPD[MODEL])):
                    print('GEMINI STOP (possible paid traffic: traffic_type=%s, %d successes since the reset)'
                          % (getattr(u, 'traffic_type', None), state['ok_today']), flush=True)
                    raise SystemExit(6)
                break
            except Exception as e:  # noqa: BLE001
                code = getattr(e, 'code', None)
                last = '%s: %s' % (type(e).__name__, str(e)[:1500])
                q = _quota(e) if code == 429 else {}
                _log(item, variant, tries, 'error', code, msg=str(e)[:2000] if code == 429 else str(e)[:300], **q)
                if code == 429:
                    qid = q.get('quotaId') or ''
                    if 'PerMinute' not in qid or n429 >= MAX_429:
                        print('GEMINI STOP (quota): %s' % str(e)[:1200], flush=True)
                        raise SystemExit(3)
                    n429 += 1
                    time.sleep(_delay(q.get('retryDelay')) + 2)
                    continue
                if code == 400 and 'thinking' in str(e).lower():
                    if len(chain) > 1:      # this level is not accepted: fall back to the next one
                        chain = chain[1:]
                        continue
                    print('GEMINI STOP (thinking config rejected): %s' % str(e)[:600], flush=True)
                    raise SystemExit(5)
                if code in (500, 502, 503, 504):
                    if n5xx < MAX_5XX:
                        n5xx += 1
                        time.sleep(PAUSE_5XX + random.random() * 10)
                        continue
                    state['streak'] += 1
                    if state['streak'] >= STREAK_5XX:
                        print('GEMINI STOP (%d items in a row failed with 5xx): %s' % (state['streak'], last[:300]),
                              flush=True)
                        raise SystemExit(4)
                raise
    finally:
        for f in uploaded:
            try:
                client.files.delete(name=f.name)
            except Exception:  # noqa: BLE001
                pass
    state['streak'] = 0
    state['level_ok'] = chain[0]
    if level == 'minimal' and chain[0] != state.get('level_cached'):
        try:
            d = json.load(open(LEVEL_CACHE)) if os.path.exists(LEVEL_CACHE) else {}
            d[MODEL] = chain[0]
            json.dump(d, open(LEVEL_CACHE, 'w'))
            state['level_cached'] = chain[0]
        except (OSError, ValueError):
            pass
    cand = (r.candidates or [None])[0]
    text = r.text or ''
    meta = dict(api_model=MODEL, model_version=getattr(r, 'model_version', None), response_id=getattr(r, 'response_id', None),
                finish=str(cand.finish_reason) if cand is not None and cand.finish_reason else None,
                usage=_usage(r.usage_metadata), tries=tries, retried_error=last if tries > 1 else None,
                audio_bytes=sum(len(b) for b in blobs), via_files=via_files, item_budget=item['max_new_tokens'],
                api_sec=round(time.time() - t0, 3), thinking_level=chain[0])
    return dict(text=common.strip_think(text).strip(), raw=text, meta=meta)
