"""Build the model-results artifact page from the scored reports.

    python3 build_results_page.py [--tag _common] [--passes 1]

Reads $FSD_REPORTS_DIR/<model>__<variant>__p<passes><tag>/report.json and items/*.jsonl (written by score_runs.py), the run
records for progress, and the eval units for questions; writes $FSD_REPORTS_DIR/results_page/data.json and index.html
(results/page_template.html with the data inlined at /*RESULTS_DATA*/).
"""
import argparse
import glob
import hashlib
import json
import math
import os
import time

import sys
M = os.path.dirname(os.path.abspath(__file__))            # kit models/: baselines, grouping, aggregation, results templates
sys.path.insert(0, os.path.dirname(M))
from fsd_eval import config  # noqa: E402
EVAL = config.EVAL_ROOT.rstrip('/')                        # release eval rows (tasks/<key>/eval.jsonl)
RUNS = config.RUNS_DIR                                     # run records, for the progress table
REPORTS = config.REPORTS_DIR                               # scored reports (score_runs.py)
OUTD = os.path.join(REPORTS, 'results_page')               # where data.json and index.html are written
MODELS = [  # display order, run dir, short label, notes
    ('Qwen2.5-Omni-7B', 'Qwen2.5-Omni', 'Qwen/Qwen2.5-Omni-7B, thinker only (text out). Native multi-audio; clips capped at 300 s. Greedy (card has no sampling settings). fp16 on RTX 8000.'),
    ('Kimi-Audio-7B-Instruct', 'Kimi-Audio', 'moonshotai/Kimi-Audio-7B-Instruct, text-only (no detokenizer). Native multi-audio (one audio message per clip). Card settings: greedy text decoding. bf16 on 2x L40.'),
    ('AudioFlamingo3', 'AF3', 'nvidia/audio-flamingo-3-hf without the thinking adapter. Multi-clip items: clips joined with 1 s silence (main); separate clips in the native variant. Shipped greedy config. fp16 on RTX 8000.'),
    ('AudioFlamingo-Next', 'AF-Next', 'nvidia/audio-flamingo-next-hf (Instruct). Multi-clip: joined with 1 s silence (main); separate clips in the native variant. Greedy, repetition penalty 1.2 (card). fp16 on RTX 8000.'),
    ('DeSTA2.5-Audio', 'DeSTA2.5', 'DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B. Clips over 30 s split into 30 s chunks. Greedy (card). fp16 LLM + fp32 connector on RTX 8000.'),
    # round 2 (2026-11-29)
    ('Qwen3-Omni-30B-A3B-Instruct', 'Qwen3-Omni', 'Qwen/Qwen3-Omni-30B-A3B-Instruct, thinker only (text out). Native multi-audio, no length cap, no system prompt. Greedy. fp16 + SDPA over 2 GPUs (RTX 8000 or L40).'),
    ('MOSS-Audio-8B-Instruct', 'MOSS-Audio', 'OpenMOSS-Team/MOSS-Audio-8B-Instruct. Native multi-audio (one audio span per clip), time markers on. Card sampling: T 1.0, top-k 50, seeded per item. fp16 LLM + fp32 projectors on RTX 8000; ~0.9% of items fall back to bf16.'),
    ('Covo-Audio-Chat', 'Covo-Audio', 'tencent/Covo-Audio-Chat, text out (speech tokens blocked). Native multi-audio via a per-clip encoder patch. System prompt "You are a helpful assistant." Greedy, repetition penalty 1.05 (example.py). fp16 on RTX 8000.'),
    # round 3 (2026-12-07)
    ('AudioRubrics', 'AudioRubrics', 'umd-zhou-lab/AudioRubrics (Qwen2.5-Omni-7B thinker after rubric-reward RL), thinker only. The authors\' reasoning prompt: think in <think>, answer in <answer>; only the answer is scored. Greedy, reasoning budget +768 tokens. fp16 on RTX 8000.'),
    ('Step-Audio-R1.1', 'Step-Audio-R1.1', 'stepfun-ai/Step-Audio-R1.1 (33B), always reasons before answering; only the text after </think> is scored. Reasoning budget 8,192 tokens, then the answer is forced (1.5% of items). Card sampling: T 0.7, seeded per item. StepFun vLLM fork, fp16 over 4 RTX 8000s; clips cut into 25 s chunks as the official client does. Passes 1+2 only (first 200 items per set), by decision.'),
]
# models scored from a different variant / report than <model>__main__p<passes><tag> (round 3)
OVERRIDE = {'AudioRubrics': ('think', 'AudioRubrics__think__p123_full_r3'),
            'Step-Audio-R1.1': ('main', 'Step-Audio-R1.1__main__p12_r3')}
# runs that stop short of the full set on purpose (not "still running")
SCOPE = {'Step-Audio-R1.1': 'passes 1+2 only (first 200 items per set in md5 order), by decision (2026-12-08)'}
EXPECTED = {(1, 'main'): 32300, (2, 'main'): 30925, (1, 'native'): 7110, (2, 'native'): 6947,
            (3, 'main'): 219169, (3, 'native'): 51954}
NATIVE = {'AudioFlamingo3', 'AudioFlamingo-Next'}


def md5(s):
    return hashlib.md5(s.encode()).hexdigest()


def clip(s, n):
    if s is None:
        return None
    s = str(s)
    return s if len(s) <= n else s[:n] + ' …'


def num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return None if math.isnan(v) or math.isinf(v) else round(float(v), 5)


def progress():
    out = []
    for m, label, _ in MODELS:
        row = dict(model=m, label=label, passes=[])
        for (P, v), exp in sorted(EXPECTED.items()):
            if v == 'native' and m not in NATIVE:
                continue
            ids, err = set(), set()
            for f in glob.glob('%s/%s/%s/pass%d/preds_*.jsonl' % (RUNS, m, OVERRIDE[m][0] if m in OVERRIDE and v == 'main' else v, P)):
                for l in open(f, encoding='utf-8'):
                    try:
                        r = json.loads(l)
                    except ValueError:
                        continue
                    (err if r.get('error') else ids).add(r['eval_id'])
            row['passes'].append(dict(pass_no=P, variant=v, done=len(ids), errors=len(err - ids), expected=exp))
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='')
    ap.add_argument('--passes', default='1')
    ap.add_argument('--model-metrics', action='store_true', help='reports include COMET/G-Eval/FENSE')
    ap.add_argument('--note', action='append', default=[], help='extra caveat line (repeatable)')
    a = ap.parse_args()
    ptag = 'p' + a.passes.replace(',', '')
    reports = {}
    for m, label, _ in MODELS:
        if m in OVERRIDE:
            f = '%s/%s/report.json' % (REPORTS, OVERRIDE[m][1])
            if os.path.exists(f):
                reports[(m, 'main')] = (json.load(open(f)), os.path.dirname(f))
            continue
        for v in ('main', 'native'):
            # the exact tag, or a model scored in a separate run (e.g. AF3 after its last shard: <tag>_af3);
            # take the candidate report that covers the most sets
            cands = [x for x in ['%s/%s__%s__%s%s/report.json' % (REPORTS, m, v, ptag, a.tag)] +
                     glob.glob('%s/%s__%s__%s%s_*/report.json' % (REPORTS, m, v, ptag, a.tag)) if os.path.exists(x)]
            f = max(cands, key=lambda x: len(json.load(open(x))['tasks'])) if cands else ''
            if f:
                reports[(m, v)] = (json.load(open(f)), os.path.dirname(f))
    sets = {}
    for (m, v), (rep, d) in reports.items():
        for t in rep['tasks']:
            s = sets.setdefault(t['key'], dict(key=t['key'], dataset=t['dataset'], task=t['task'],
                                               taxonomy_task=t['taxonomy_task'], family=t['family'],
                                               headline=t['headline']['name'],
                                               hib=bool(t['headline'].get('higher_is_better', True)), res={}))
            # punctuation/case-sensitive headlines (pc_wer, pc_cer, pc_cpwer, ...) also carry their plain twin (user 2026-11-30)
            hn = t['headline']['name']
            if hn.startswith('pc_') and hn[3:] in t['metrics']:
                s['plain'] = hn[3:]
            s['res'][m + ('' if v == 'main' else '|native')] = dict(
                n=t['n'], fail=num(t['failure_rate']), hl=num(t['metrics'].get(hn)),
                hl2=num(t['metrics'].get(hn[3:])) if hn.startswith('pc_') else None,
                metrics={k: num(x) for k, x in t['metrics'].items() if num(x) is not None})
    # examples: up to 3 items per set answered by every main model, md5 order
    items_cache = {}
    for key, s in sets.items():
        per = {}
        for m, _, _ in MODELS:
            if (m, 'main') not in reports:
                continue
            f = '%s/items/%s.jsonl' % (reports[(m, 'main')][1], key)
            if os.path.exists(f):
                per[m] = {r['eval_id']: r for r in map(json.loads, open(f, encoding='utf-8'))}
        if not per:
            continue
        # items answered by the most models first (round-2 runs are partial), then md5 order
        cnt = {}
        for x in per.values():
            for i in x:
                cnt[i] = cnt.get(i, 0) + 1
        pick = sorted(cnt, key=lambda i: (-cnt[i], md5(i)))[:3]
        if key not in items_cache:
            items_cache[key] = {}
            for l in open('%s/tasks/%s/eval.jsonl' % (EVAL, key), encoding='utf-8'):
                it = json.loads(l)
                items_cache[key][it['eval_id']] = it
        ex = []
        for i in pick:
            it = items_cache[key][i]
            gold = it['gold'] if isinstance(it['gold'], str) else json.dumps(it['gold'], ensure_ascii=False)
            ex.append(dict(id=i, q=clip(it['question'], 900), gold=clip(gold, 600),
                           n_audio=len(it['audio']),
                           sec=round(sum(x.get('loaded_duration') or 0 for x in it['audio']), 1),
                           out={m: dict(p=clip(per[m][i].get('prediction'), 600), st=per[m][i].get('status'),
                                        d=clip(per[m][i].get('detail'), 160)) for m in per if i in per[m]}))
        s['examples'] = ex
    # share of items with 2+ clips per set (user 2026-12-01: filter for multi-audio tasks); multi = share >= 0.5
    for key, s_ in sets.items():
        if key not in items_cache:
            items_cache[key] = {json.loads(l)['eval_id']: json.loads(l)
                                for l in open('%s/tasks/%s/eval.jsonl' % (EVAL, key), encoding='utf-8')}
        its = list(items_cache[key].values())
        s_['multi_frac'] = round(sum(len(it['audio']) > 1 for it in its) / max(1, len(its)), 3)
    # naive baselines per set (user 2026-12-01), from baselines/baselines.json (compute_baselines.py et al.)
    bf = M + '/baselines/baselines.json'
    if os.path.exists(bf):
        for key, bl in json.load(open(bf)).items():
            if key in sets and bl.get('headline') == sets[key]['headline']:
                ex = bl.get('extra') or {}
                sets[key]['base'] = dict(v=num(bl.get('value')), v2=num(bl.get('plain_value')), method=bl.get('method'),
                                         desc=bl.get('desc'), maj=num(ex.get('majority_class')))
    # audio domain and processing level per set (user 2026-12-02; grouping/labels_merged.json, rules in PLAN.md)
    gf = M + '/grouping/labels_merged.json'
    if os.path.exists(gf):
        G = json.load(open(gf))
        for key, s_ in sets.items():
            g = G.get(key)
            if g:
                s_['dom'] = g['domains']
                s_['lv'] = g['levels']
    # subdomains within each domain (user 2026-12-02, grouping/subdomains_final.json; per-subdomain level overrides)
    sf_ = M + '/grouping/subdomains_final.json'
    if os.path.exists(sf_):
        SD = json.load(open(sf_))
        for key, s_ in sets.items():
            g = SD.get(key)
            if g:
                s_['sub'] = g['subdomains']
                if g.get('levels_by_subdomain'):
                    s_['lvsub'] = g['levels_by_subdomain']
    # no-audio reference runs (user 2026-12-03/04): text-only Gemma-3-12B, 30 s silent audio; passes 1+2 on the 234
    # closed/numeric sets. 'same' = the normal-audio model scored on exactly the same items (for the audio contribution).
    REFS = [('gemma_text', 'Gemma-3-12B (text only)', 'Gemma-3-12B-it', 'text_forced', None),
            ('qwen_silent', 'Qwen2.5-Omni (30 s silence)', 'Qwen2.5-Omni-7B', 'silent30', 'Qwen2.5-Omni-7B'),
            ('kimi_silent', 'Kimi-Audio (30 s silence)', 'Kimi-Audio-7B-Instruct', 'silent30', 'Kimi-Audio-7B-Instruct')]
    refs = {}
    for rid, lab, mdl, var, normal in REFS:
        # full no-audio runs (user 2026-12-07: pass 3 on the closed/numeric sets + pass 1 on the open-ended ones) when
        # scored, else the earlier passes 1+2 / pass 1 reports
        pt = next((p for p in ('p123_noaudio_full', 'p12_noaudio') if os.path.exists('%s/%s__%s__%s/report.json' % (REPORTS, mdl, var, p))), 'p1_noaudio')
        rf = '%s/%s__%s__%s/report.json' % (REPORTS, mdl, var, pt)
        if not os.path.exists(rf):
            continue
        if pt == 'p1_noaudio':
            lab += ' \u00b7 first 100 per set so far'
        same = {}
        nf_ = '%s/%s__main__%s/report.json' % (REPORTS, normal, pt) if normal else ''
        if normal and os.path.exists(nf_):
            same = {t['key']: num(t['metrics'].get(t['headline']['name'])) for t in json.load(open(nf_))['tasks']}
        vals = {}
        for t in json.load(open(rf))['tasks']:
            if t['key'] in sets and t['headline']['name'] == sets[t['key']]['headline']:
                vals[t['key']] = dict(hl=num(t['metrics'].get(t['headline']['name'])), n=t['n'], fail=num(t['failure_rate']),
                                      normal=same.get(t['key']))
        refs[rid] = dict(label=lab, model=mdl, variant=var, normal_model=normal, sets=vals)
        # the reference run's answers on the example items (the examples are picked in md5 order, so the first 100
        # items per set that every reference run covers normally include them)
        idir = os.path.dirname(rf) + '/items'
        for key, s_ in sets.items():
            if not s_.get('examples') or not os.path.exists('%s/%s.jsonl' % (idir, key)):
                continue
            want = {x['id'] for x in s_['examples']}
            got = {}
            for l in open('%s/%s.jsonl' % (idir, key), encoding='utf-8'):
                r = json.loads(l)
                if r['eval_id'] in want:
                    got[r['eval_id']] = r
            for x in s_['examples']:
                r = got.get(x['id'])
                if r:
                    x.setdefault('ref_out', {})[rid] = dict(p=clip(r.get('prediction'), 600), st=r.get('status'), d=clip(r.get('detail'), 160))
    # sets where every main model has the same headline (e.g. all at the metric floor): no signal, excluded from ranks
    # and aggregate views, shown greyed (user 2026-12-04, VocalSet MelodyExtractionFull)
    for key, s_ in sets.items():
        hv = [r['hl'] for mid, r in s_['res'].items() if '|' not in mid and r['hl'] is not None]
        if len(hv) >= 2 and max(hv) - min(hv) < 1e-9:
            s_['floor'] = True
    summ = {}
    sf = '%s/summary%s.json' % (REPORTS, a.tag)
    if os.path.exists(sf):
        summ = json.load(open(sf))
    # published scores on public benchmarks (MMAU, MMAU-Pro, MMSU, MMAR, MuChoMusic), collected by hand from papers,
    # model cards and leaderboards (user 2026-12-01); external/external_part_*.json
    ext = {}
    for f in sorted(glob.glob(M + '/external/external_part_*.json')):
        for m, v in json.load(open(f)).items():
            ext.setdefault(m, {}).update(v)
    # published no-audio reference rows (text-only Gemma-3-12B, 30 s silent audio; user 2026-12-03), not ranked
    nf = M + '/external/noaudio_part.json'
    ext_ref = json.load(open(nf)) if os.path.exists(nf) else {}
    data = dict(built=time.strftime('%Y-%m-%d %H:%M %Z'), passes=a.passes, model_metrics=a.model_metrics, common=bool(summ.get('common')),
                n_common=summ.get('n_common'), n_approved=len(summ.get('approved', [])),
                n_stale=len(summ.get('stale', [])), models=[dict(id=m, label=l, notes=n, scope=SCOPE.get(m)) for m, l, n in MODELS],
                notes_extra=a.note, external=ext, external_ref=ext_ref, refs=refs, progress=progress(), sets=sorted(sets.values(), key=lambda s: (s['family'], s['key'])))
    os.makedirs(OUTD, exist_ok=True)
    js = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
    js = js.replace('\ufffd', '\\ufffd')   # model outputs with U+FFFD: keep them as JSON escapes
    open(OUTD + '/data.json', 'w', encoding='utf-8').write(js)
    tpl = open(M + '/results/page_template.html', encoding='utf-8').read()
    # per-model report tab (user 2026-12-08): results/model_report_part.html (model_report/make_part.py) with the
    # per-item summaries from model_report/report_data.json (model_report/build_model_report.py)
    pf, mf = M + '/results/model_report_part.html', M + '/model_report/report_data.json'
    if os.path.exists(pf) and os.path.exists(mf):
        mjs = open(mf, encoding='utf-8').read().replace('\ufffd', '\\ufffd').replace('</', '<\\/')
        tpl = tpl.replace('<!--MODEL_REPORT-->', open(pf, encoding='utf-8').read().replace('/*MR_DATA*/null', mjs))
    else:
        tpl = tpl.replace('    <button type="button" role="tab" id="tab-report" aria-selected="false">Model report</button>\n', '')
    html = tpl.replace('/*RESULTS_DATA*/null', js.replace('</', '<\\/'))
    # alternative aggregate views (aggregation/aggregation.js, user 2026-12-02), pasted in as is
    af = M + '/aggregation/aggregation.js'
    html = html.replace('/*AGG_JS*/', open(af, encoding='utf-8').read().replace('</', '<\\/') if os.path.exists(af) else 'var FSAgg = {VIEWS: []};')
    open(OUTD + '/index.html', 'w', encoding='utf-8').write(html)
    print('sets %d, page %.1f KB' % (len(sets), len(html) / 1024))


if __name__ == '__main__':
    main()
