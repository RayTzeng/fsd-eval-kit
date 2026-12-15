"""Step-Audio-R1.1 (stepfun-ai/Step-Audio-R1.1 @ 8abb296c) -- lane STEPAUDIO_R1, 2026-12-07 (see MODEL_FACTS.md
"Round 3 models" -> "Step-Audio-R1.1" and lanes/STEPAUDIO_R1_20261207.md).

Stack: the official path, StepFun's vLLM fork (github.com/stepfun-ai/vllm, branch feat/step-audio-support @ 484a5a5a,
= upstream vLLM main 006aea17 (0.17.0rc1.dev202) + 2 commits of python-only changes), run in-process (vllm.LLM) on the
GPUs run.py exposes (tensor parallel over all of them). Its own venv (docs/MODELS.md). The HF
transformers remote code is not usable for generation: its forward() returns no KV cache, so every decoding step would
re-run the whole sequence (quadratic in the thousands of reasoning tokens).

Batching inside the one-item-at-a-time harness: run.py calls generate() for one item at a time. load() re-derives the
exact item list run.py will walk (same argv, manifest, shard filter, done set and order(); see _expected_todo) and
generate() keeps up to WINDOW requests in flight in the vLLM engine ahead of the item asked for (the V1 engine core
runs in its own process and keeps decoding between calls); later items finish in the background and wait in memory.
An item that was not predicted is simply submitted when it is asked for. Records, resumability and the shard layout
are run.py's own. If the engine itself dies, the process exits (SystemExit) instead of writing an error per item.

Prompt (official template, README --chat-template / stepaudior1vllm.py): no system prompt (the official MMAU / MMSU /
MMAR / BigBench examples use none), one human turn, and the assistant turn prefilled with "<think>\n":
    <|BOT|>human\n{content}<|EOT|><|BOT|>assistant\n<think>\n
{content} is common.segments(question, n_audio) with each audio slot replaced by one <audio_patch> placeholder per
25 s chunk of that clip (the official client splits every clip into 25 s chunks sent as consecutive audio items, and
the template folds "<audio_patch>\n" into "<audio_patch>"; the encoder's position table caps one item at 29.98 s).
So long audio is heard in full (truncated_sec 0), as consecutive chunks; multi-audio is native (interleaved).

Budget (user decision 2026-12-08, replacing the 12-07 "no cap"): "Cap at 8,192 tokens, only run til pass-2" --
STEPR1_THINK_BUDGET=8192 in tools/env.sh (see "Optional forced close" below; phase 1 gets 8,192 + the item's answer
budget, reasoning still open then is force-closed and the answer asked for with item['max_new_tokens']).
Decoding (user decision 2026-12-07: official settings): temperature 0.7, top_p 1.0, repetition_penalty 1.0,
stop at <|EOT|> (id 151665), max_tokens 32000 for reasoning + answer together (examples-vllm_r1.py), seeded per item
(SamplingParams.seed = common.item_seed). max_tokens is clamped so prompt + output fits max_model_len (never binding
in this suite: longest item 492 s ~ 6.2k prompt tokens, max_model_len 40960). STEPR1_GREEDY=1 switches to greedy
(parity checks only); STEPR1_MAX_TOKENS overrides 32000.
Optional forced close (OFF by default, STEPR1_THINK_BUDGET=0): with STEPR1_THINK_BUDGET=N>0, phase 1 gets
N + item['max_new_tokens'] tokens and, if the reasoning is still open, phase 2 appends CLOSE and asks for the answer
with item['max_new_tokens'] (meta.forced_close).
The scored text is the part after </think> (common.strip_think on raw, which starts with the prefilled "<think>\n");
an output whose reasoning never closes scores as empty. raw keeps the reasoning.

dtype: fp16 on the RTX 8000s (sm75 has no bf16); STEPR1_DTYPE=float32 (or bfloat16 on Ampere+) for parity references.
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
import argparse
import collections
import glob
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'harness'))
import common  # noqa: E402

NAME = 'Step-Audio-R1.1'
VARIANTS = {'main': 'vLLM (StepFun fork), think on (prefilled <think>), official sampling T=0.7, max_tokens 32000, '
                    'native interleaved multi-audio, clips split into 25 s chunks, no system prompt'}
SR = 16000
MONO = True

REPO = 'stepfun-ai/Step-Audio-R1.1'
REV = '8abb296c09123345b09de57dbc2830b6a12134b1'
CKPT = _os.path.join(_cfg.hf_hub(), 'models--stepfun-ai--Step-Audio-R1.1', 'snapshots', REV)
STAGED = _os.environ.get('STEPR1_STAGED', '/dev/shm/fsd_stepaudio_r11')   # optional tmpfs copy; used when complete (STAGED/.complete)
CHUNK_SEC = 25.0          # official client (stepaudior1vllm.py process_content_item: max_duration=25.0)
MIN_SAMPLES = 1600        # clips shorter than 0.1 s are zero-padded to 0.1 s (meta.padded_short)
EOT_ID = 151665           # <|EOT|>, the official stop_token_ids
PRE = '<|BOT|>human\n'
POST = '<|EOT|><|BOT|>assistant\n<think>\n'
THINK_OPEN, THINK_CLOSE = '<think>', '</think>'

MAX_TOKENS = int(os.environ.get('STEPR1_MAX_TOKENS', '32000'))
THINK_BUDGET = int(os.environ.get('STEPR1_THINK_BUDGET', '0'))     # 0 = no forced close (user 2026-12-07)
CLOSE = os.environ.get('STEPR1_CLOSE', '\n</think>\n\n')
GREEDY = os.environ.get('STEPR1_GREEDY') == '1'
TEMPERATURE = float(os.environ.get('STEPR1_TEMPERATURE', '0.7'))
TOP_P = float(os.environ.get('STEPR1_TOP_P', '1.0'))
REP_PEN = float(os.environ.get('STEPR1_REP_PEN', '1.0'))


def _expected_todo():
    """The items run.py will ask for, in its order: run.py's argv, manifest, shard filter, done set and order(),
    re-derived here (run.py itself is not changed). Empty when not run under run.py."""
    main = sys.modules.get('__main__')
    if not (main and hasattr(main, 'order') and os.path.basename(getattr(main, '__file__', '')) == 'run.py'):
        return []
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--model')
    ap.add_argument('--variant', default='main')
    ap.add_argument('--pass', dest='pass_no', type=int, default=1)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--keys')
    ap.add_argument('--only-multi', action='store_true')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--redo-ids')
    ap.add_argument('--out', default=_cfg.RUNS_DIR)
    a, _ = ap.parse_known_args(sys.argv[1:])
    keys = set(a.keys.split(',')) if a.keys else None
    items = [it for it in common.manifest(a.pass_no, keys)
             if int(common.md5(it['eval_id'])[:8], 16) % a.nshards == a.shard
             and (not a.only_multi or len(it['audio']) > 1)]
    redo = {it['eval_id'] for it in items if len(it['audio']) > 1 and common.TAG.search(it['question'])}
    d = '%s/%s/%s/pass%d' % (a.out, a.model, a.variant, a.pass_no)
    done = set()
    for f in glob.glob(os.path.join(d, 'preds_*.jsonl')):
        done |= common.Writer(f, redo).done()
    if a.redo_ids:
        ids = {l.strip() for l in open(a.redo_ids) if l.strip()}
        items = [it for it in items if it['eval_id'] in ids]
        done = set()
    todo = main.order([it for it in items if it['eval_id'] not in done])
    return todo[:a.limit] if a.limit else todo


def _chunks(x):
    """A clip as the official client sends it: consecutive <= 25 s pieces (no empty tail piece)."""
    n = len(x)
    step = int(CHUNK_SEC * SR)
    pieces = [x[i:i + step] for i in range(0, max(n, 1), step)] if n else [x]
    out, padded = [], False
    for p in pieces:
        if len(p) < MIN_SAMPLES:
            p = np.concatenate([p, np.zeros(MIN_SAMPLES - len(p), dtype='float32')])
            padded = True
        out.append(np.ascontiguousarray(p, dtype='float32'))
    return out, padded


def _audio_tokens(n_samples):
    """Prompt tokens one chunk adds beyond its placeholder (mm_step_audio: mel frames (n+479)//160, encoder /4,
    adaptor stride 2, plus <audio_start>/<audio_end>, minus the placeholder it replaces)."""
    t = (n_samples + 479) // 160
    enc = (t + 1) // 2 // 2
    return (enc + 2 - 3) // 2 + 1 + 1


def build(item, audios):
    """Prompt text + the audio chunk list (in placeholder order) for one item."""
    segs = common.segments(item['question'], len(audios))
    content, mm, nch, padded, extra = [], [], [], False, 0
    for kind, v in segs:
        if kind == 'text':
            content.append(v)
        else:
            ch, p = _chunks(audios[v])
            padded |= p
            content.append('<audio_patch>' * len(ch))
            mm += [(c, SR) for c in ch]
            nch.append(len(ch))
            extra += sum(_audio_tokens(len(c)) for c in ch)
    return PRE + ''.join(content) + POST, mm, dict(n_chunks=sum(nch), chunks_per_clip=nch, padded_short=padded,
                                                   audio_extra_tokens=extra)


class _Engine:
    """Keeps the vLLM engine busy with the items run.py will ask for next."""

    def __init__(self, llm, todo, window, max_len, n_prep=8):
        self.llm, self.eng = llm, llm.llm_engine
        self.queue = collections.deque(todo)
        self.window = window
        self.max_len = max_len
        self.inflight = {}          # request id -> dict(item, phase, prompt, mm, info, ...)
        self.by_eid = set()         # eval_ids submitted and not yet consumed
        self.results = {}           # eval_id -> dict or Exception
        self.prep = {}              # eval_id -> Future (audio load)
        self.pool = ThreadPoolExecutor(n_prep)
        self.n = 0
        self.tok = llm.get_tokenizer()
        self.stat = dict(t0=time.time(), last=time.time(), done=0, gen=0, cap=0)

    def _params(self, max_tokens, seed):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        kw = dict(max_tokens=int(max_tokens), stop_token_ids=[EOT_ID], skip_special_tokens=False,
                  spaces_between_special_tokens=False, output_kind=RequestOutputKind.FINAL_ONLY, seed=seed)
        if GREEDY:
            kw.update(temperature=0.0)
        else:
            kw.update(temperature=TEMPERATURE, top_p=TOP_P, repetition_penalty=REP_PEN)
        return SamplingParams(**kw)

    def _prefetch(self):
        for it in list(self.queue)[:2 * self.window]:
            if it['eval_id'] not in self.prep:
                self.prep[it['eval_id']] = self.pool.submit(common.load_audios, it, SR, MONO)

    def submit(self, item, audios=None):
        eid = item['eval_id']
        if eid in self.by_eid or eid in self.results:
            return
        self.by_eid.add(eid)
        try:
            if audios is None:
                f = self.prep.pop(eid, None)
                audios = f.result() if f else common.load_audios(item, SR, MONO)
            else:
                self.prep.pop(eid, None)
            prompt, mm, info = build(item, audios)
            info['clip_sec'] = [round(len(a) / SR, 3) for a in audios]
            n_prompt = len(self.tok.encode(prompt, add_special_tokens=False)) + info['audio_extra_tokens']
            seed = common.item_seed(eid)
            if THINK_BUDGET > 0:
                want = THINK_BUDGET + int(item['max_new_tokens'])
            else:
                want = MAX_TOKENS
            mt = max(1, min(want, self.max_len - n_prompt - 8))
            info.update(n_prompt_est=n_prompt, max_tokens=mt, max_tokens_clamped=mt < want)
            self._add(dict(item=item, phase=1, prompt=prompt, mm=mm, info=info, seed=seed, t0=time.time()), mt)
        except Exception as e:  # noqa: BLE001 - reported for this item by generate()
            self.results[eid] = e

    def _add(self, req, max_tokens):
        self.n += 1
        rid = '%s#%d#p%d' % (req['item']['eval_id'], self.n, req['phase'])
        self.eng.add_request(rid, {'prompt': req['prompt'], 'multi_modal_data': {'audio': req['mm']}},
                             self._params(max_tokens, req['seed']))
        self.inflight[rid] = req

    def fill(self):
        while self.queue and len(self.inflight) < self.window:
            self.submit(self.queue.popleft())
        self._prefetch()

    def _finish(self, rid, out):
        req = self.inflight.pop(rid)
        eid = req['item']['eval_id']
        o = out.outputs[0]
        st = self.stat
        st['gen'] += len(o.token_ids)
        st['done'] += not (req['phase'] == 1 and THINK_BUDGET > 0 and THINK_CLOSE not in o.text
                           and o.finish_reason == 'length')
        st['cap'] += o.finish_reason == 'length'
        if req['phase'] == 1:
            gen = o.text
            if THINK_BUDGET > 0 and THINK_CLOSE not in gen and o.finish_reason == 'length':
                # reasoning still open at the budget: close it and ask for the answer (phase 2)
                req2 = dict(req, phase=2, phase1=dict(text=gen, n=len(o.token_ids), finish=o.finish_reason),
                            prompt=req['prompt'] + gen + CLOSE)
                try:
                    self._add(req2, int(req['item']['max_new_tokens']))
                except Exception as e:  # noqa: BLE001
                    self.results[eid] = e
                return
            self.results[eid] = dict(raw=THINK_OPEN + '\n' + gen, n_prompt=len(out.prompt_token_ids),
                                     n_new=len(o.token_ids), finish=o.finish_reason, forced_close=False, req=req,
                                     gen_text=gen, engine_sec=time.time() - req['t0'])
        else:
            p1 = req['phase1']
            self.results[eid] = dict(raw=THINK_OPEN + '\n' + p1['text'] + CLOSE + o.text,
                                     n_prompt=len(out.prompt_token_ids), n_new=p1['n'] + len(o.token_ids),
                                     finish=o.finish_reason, forced_close=True, req=req,
                                     gen_text=p1['text'] + CLOSE + o.text, engine_sec=time.time() - req['t0'])

    def progress(self):
        st = self.stat
        if time.time() - st['last'] < float(os.environ.get('STEPR1_PROGRESS_SEC', '600')):
            return
        el = time.time() - st['t0']
        old = min(self.inflight.values(), key=lambda r: r['t0'], default=None)
        print('stepaudio_r1 engine %s: %d finished, %d tokens in %.0f s (%.0f tok/s, %.2f s/item, %d at max_tokens), '
              '%d in flight, %d finished waiting to be written; oldest in flight %s (%.0f s)'
              % (time.strftime('%H:%M:%S'), st['done'], st['gen'], el, st['gen'] / el, el / max(1, st['done']),
                 st['cap'], len(self.inflight), len(self.results), old['item']['eval_id'] if old else '-',
                 time.time() - old['t0'] if old else 0), flush=True)
        st['last'] = time.time()

    def wait(self, item, audios):
        eid = item['eval_id']
        if eid not in self.results and eid not in self.by_eid:
            self.submit(item, audios)
        while eid not in self.results:
            self.fill()
            try:
                outs = self.eng.step()
            except Exception as e:  # noqa: BLE001 - the engine is gone: stop the process, not one item
                print('stepaudio_r1: engine failure, exiting: %s: %s' % (type(e).__name__, e), flush=True)
                raise SystemExit(3)
            for out in outs:
                if out.finished:
                    self._finish(out.request_id, out)
            self.progress()
        self.by_eid.discard(eid)
        r = self.results.pop(eid)
        if isinstance(r, Exception):
            raise r
        return r


def _n_visible():
    v = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    return len([x for x in v.split(',') if x.strip()]) or 1


def _ckpt():
    if os.environ.get('STEPR1_CKPT'):
        return os.environ['STEPR1_CKPT']
    if os.path.exists(os.path.join(STAGED, '.complete')):
        return STAGED
    return CKPT


def load(device, variant):
    os.environ.setdefault('HF_HOME', _cfg.hf_home())
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    from vllm import LLM
    ckpt = _ckpt()
    tp = int(os.environ.get('STEPR1_TP', str(_n_visible())))
    dtype = os.environ.get('STEPR1_DTYPE', 'float16')
    max_len = int(os.environ.get('STEPR1_MAX_MODEL_LEN', '40960'))
    max_seqs = int(os.environ.get('STEPR1_MAX_SEQS', '32'))
    util = float(os.environ.get('STEPR1_GPU_UTIL', '0.90'))
    window = int(os.environ.get('STEPR1_WINDOW', str(max_seqs + 8)))
    kw = dict(model=ckpt, tokenizer=ckpt, trust_remote_code=True, dtype=dtype, tensor_parallel_size=tp,
              max_model_len=max_len, max_num_seqs=max_seqs, gpu_memory_utilization=util,
              limit_mm_per_prompt={'audio': int(os.environ.get('STEPR1_MAX_AUDIO_ITEMS', '64'))},
              enable_prefix_caching=True, seed=0,
              disable_log_stats=os.environ.get('STEPR1_LOG_STATS', '1') != '1')
    if os.environ.get('STEPR1_MAX_BATCHED'):
        kw['max_num_batched_tokens'] = int(os.environ['STEPR1_MAX_BATCHED'])
    if os.environ.get('STEPR1_ENFORCE_EAGER') == '1':
        kw['enforce_eager'] = True
    if os.environ.get('STEPR1_ATTN'):
        kw['attention_config'] = {'backend': os.environ['STEPR1_ATTN']}
    t0 = time.time()
    llm = LLM(**kw)
    todo = _expected_todo()
    eng = _Engine(llm, todo, window, max_len)
    import vllm
    print('stepaudio_r1: ckpt %s, vllm %s, dtype %s, tp %d, max_len %d, max_seqs %d, window %d, max_tokens %d, '
          'think budget %d, %d items predicted, loaded in %.0f s' % (ckpt, vllm.__version__, dtype, tp, max_len,
                                                                       max_seqs, window, MAX_TOKENS, THINK_BUDGET,
                                                                       len(todo), time.time() - t0), flush=True)
    return dict(llm=llm, eng=eng, dtype=dtype, tp=tp, max_len=max_len, max_seqs=max_seqs, window=window,
                vllm=vllm.__version__, ckpt=ckpt)


def generate(state, item, audios, variant, seed):
    r = state['eng'].wait(item, audios)
    raw = r['raw']
    text = common.strip_think(raw)
    gen = r['gen_text']
    closed = THINK_CLOSE in gen
    think_part = gen.split(THINK_CLOSE)[0] if closed else gen
    n_think = len(state['eng'].tok.encode(think_part, add_special_tokens=False))
    info = r['req']['info']
    gen_settings = dict(do_sample=not GREEDY, temperature=0.0 if GREEDY else TEMPERATURE,
                        top_p=None if GREEDY else TOP_P, repetition_penalty=None if GREEDY else REP_PEN,
                        stop_token_ids=[EOT_ID], max_tokens=info['max_tokens'], max_tokens_setting=MAX_TOKENS,
                        think_budget=THINK_BUDGET or None, seed=r['req']['seed'],
                        source='official examples-vllm_r1.py (T=0.7, rep 1.0, max_tokens 32000, stop <|EOT|>)')
    return dict(text=text, raw=raw, meta=dict(
        truncated_sec=0.0, truncated=False, mode='native', chunked=any(n > 1 for n in info['chunks_per_clip']),
        n_chunks=info['n_chunks'], chunks_per_clip=info['chunks_per_clip'], padded_short=info['padded_short'],
        dtype=state['dtype'], tp=state['tp'], max_model_len=state['max_len'],
        engine='vllm %s (stepfun fork feat/step-audio-support 484a5a5a)' % state['vllm'],
        think_budget=THINK_BUDGET or None, system_prompt='none', n_prompt_tokens=r['n_prompt'], n_new_tokens=r['n_new'], n_think_tokens=n_think,
        n_answer_tokens=r['n_new'] - n_think if closed else 0, think_closed=closed, forced_close=r['forced_close'],
        hit_max_new_tokens=r['finish'] == 'length', finish_reason=r['finish'],
        max_tokens_clamped=info['max_tokens_clamped'], empty_answer=not text, engine_sec=round(r['engine_sec'], 2),
        downmixed=any(a.get('channels') == 'keep' or any(q.get('channels') == 'keep' for q in a.get('concat', []))
                      for a in item['audio']),
        gen=gen_settings))
