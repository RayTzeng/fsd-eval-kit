"""Helpers every lane's tasks/<key>/build_eval.py uses: load the test rows, select samples by the suite's
size rule, write eval.jsonl + task_eval.json, and self-check the result.

Size rule (user, 2026-11-19): 1000 QA samples, or 10 h of loaded audio, or the test set runs out,
whichever comes first; at least 100 samples per task. One question per clip first; only when the clips run
out before 100 samples are further rows on the same clips added (top-up) until 100 or the rows run out.
"""
import gzip
import hashlib
import json
import os
from collections import OrderedDict

from . import config, core

# Kit: paths come from fsd_eval/config.py (environment variables with defaults). ROOT is where the QA test rows live
# (release _rows/: QA/<Dataset>/<Task>/test.jsonl.gz, only needed to REBUILD a set, which the release says not to do);
# EVAL holds tasks/<key>/{eval.jsonl,task_eval.json}.
ROOT = os.path.join(config.RELEASE, '_rows') + '/'
EVAL = config.eval_dir()
MAX_N, MAX_H, MIN_N = 1000, 10.0, 100
MIN_TEMPLATES = 50


def units():
    f = EVAL + 'units.json' if os.path.exists(EVAL + 'units.json') else config.UNITS
    return {u['key']: u for u in json.load(open(f))}


def unit(key):
    return units()[key]


def load_test_rows(key):
    """All rows of the task's test QA file, each with '_idx' (0-based line number) added."""
    u = unit(key)
    rows = []
    for f in u['test_files']:
        with gzip.open(ROOT + f, 'rt') as fh:
            for i, l in enumerate(fh):
                r = json.loads(l)
                r['_idx'] = i
                rows.append(r)
    return rows


def audio_of(row):
    """The audio a model must load for this row: metadata.audio_load (list of {path, start_time, end_time,
    loaded_duration}; concat/silence entries kept as they are)."""
    al = (row.get('metadata') or {}).get('audio_load')
    if not al:
        raise ValueError('row %s has no metadata.audio_load' % row.get('_idx'))
    return al


def clip_key(row):
    """One key per distinct audio input. Plain entries key on (path, start, end); joined entries
    ({'concat': [...]} with silences) have no top-level path and key on their full content."""
    return json.dumps([(a.get('path'), a.get('start_time'), a.get('end_time')) if a.get('path') is not None
                       else json.dumps(a, sort_keys=True) for a in audio_of(row)])


def loaded_seconds(row):
    return sum(float(a.get('loaded_duration') or 0) for a in audio_of(row))


def pieces(row):
    """The distinct pieces of audio a row loads, as {piece_key: seconds}. A piece is one audio_load entry:
    (path, start, end) for plain entries, the full entry for joined (concat) entries."""
    out = {}
    for a in audio_of(row):
        k = json.dumps((a.get('path'), a.get('start_time'), a.get('end_time'))) if a.get('path') is not None \
            else json.dumps(a, sort_keys=True)
        out[k] = float(a.get('loaded_duration') or 0)
    return out


class AudioBudget:
    """Hours of audio in a set, counting each distinct piece once (user, 2026-11-21: a song or crop used by several
    questions counts once toward the 10 h)."""

    def __init__(self):
        self.seen, self.secs = set(), 0.0

    def cost(self, rows):
        new = {}
        for r in rows:
            for k, d in pieces(r).items():
                if k not in self.seen:
                    new[k] = d
        return sum(new.values()), new

    def add(self, new):
        self.seen.update(new)
        self.secs += sum(new.values())


def h(*parts):
    return hashlib.md5('|'.join(map(str, parts)).encode()).hexdigest()


def select(key, rows, eligible=None):
    """Pick the source rows for a task. `eligible(row) -> bool` lets a lane keep only rows whose metadata
    supports its eval form (say why in task_eval.json notes). Deterministic: order = md5(key|clip).
    Audio hours count each distinct piece of audio once (AudioBudget). A clip that would pass 10 h is skipped and later
    clips are still tried (2026-11-23), so clips whose audio is already loaded still fit."""
    pool = [r for r in rows if eligible is None or eligible(r)]
    clips = OrderedDict()
    for r in pool:
        clips.setdefault(clip_key(r), []).append(r)
    order = sorted(clips, key=lambda c: h(key, c))
    chosen, used, bud, reason = [], set(), AudioBudget(), None
    for c in order:
        rs = sorted(clips[c], key=lambda r: h(key, 'row', r['_idx']))
        r = rs[0]
        d, new = bud.cost([r])
        if len(chosen) >= MAX_N:
            reason = 'cap_1000'
            break
        if len(chosen) >= MIN_N and bud.secs + d > MAX_H * 3600:
            # does not fit: skip it and keep trying later clips (clips whose audio is already loaded cost nothing)
            reason = 'cap_10h'
            continue
        chosen.append(r)
        used.add(r['_idx'])
        bud.add(new)
    if reason is None and len(chosen) >= MAX_N:
        reason = 'cap_1000'
    if reason is None:
        reason = 'test_exhausted'
        if len(chosen) < MIN_N:
            rest = sorted((r for r in pool if r['_idx'] not in used), key=lambda r: h(key, 'topup', r['_idx']))
            for r in rest[:MIN_N - len(chosen)]:
                chosen.append(r)
                bud.add(bud.cost([r])[1])
            reason = 'test_exhausted+topup' if rest else 'test_exhausted'
    stats = dict(n_items=len(chosen), n_clips=len({clip_key(r) for r in chosen}), hours=round(bud.secs / 3600, 3),
                 stop_reason=reason, eligible_rows=len(pool), eligible_clips=len(clips),
                 test_rows=len(rows))
    return chosen, stats


def select_dense(key, rows, eligible=None, qkey=None, caps=(None,), group=None, force=True):
    """More questions per clip (user, 2026-11-21 and 2026-11-23).

    Every set under 1000 items takes ALL the distinct questions its clips have (no per-clip cap; user 11-23), up to
    1000 items or 10 h of distinct audio. Sets that already reach 1000 with one question per clip are unchanged.
    - `qkey(row)` says what a question asks (its target, not its wording). Rows of one group with the same qkey are one
      question: re-asks of the same target are never added. Without qkey, select() is returned unchanged.
    - `group(row)` is the clip the questions belong to (default clip_key); excerpt tasks group by the song.
    - When select() runs out of clips under 10 h, every selected clip keeps its question and the other distinct
      questions on those clips are added round by round (one more per clip per round, clips in md5 order) until 1000;
      no clip is dropped, so the set keeps all its recordings.
    - When select() stops at the 10 h cap (user 11-21), groups are ranked by distinct questions per second of audio
      and filled with all their distinct questions (caps=(None,) means no cap) until 1000 items or 10 h.
    Audio counts each distinct piece once (AudioBudget).
    """
    base, stats = select(key, rows, eligible)
    if qkey is None or len(base) >= MAX_N:
        return base, stats
    group = group or clip_key
    pool = [r for r in rows if eligible is None or eligible(r)]
    groups = OrderedDict()
    for r in sorted(pool, key=lambda r: h(key, 'row', r['_idx'])):
        seen = groups.setdefault(group(r), OrderedDict())
        q = qkey(r)
        if q not in seen:
            seen[q] = r
    if max(len(v) for v in groups.values()) <= 1:
        stats['dense'] = 'no clip has more than one distinct question; one per clip kept'
        return base, stats
    extra_stats = dict(eligible_rows=len(pool), eligible_clips=len(groups), test_rows=len(rows), one_per_clip_items=len(base),
                       distinct_questions_per_clip=round(sum(len(v) for v in groups.values()) / len(groups), 2))

    if stats['stop_reason'] != 'cap_10h':
        # clips ran out under 10 h: keep every base item, add the clips' other distinct questions round-robin
        chosen = list(base)
        have = {(group(r), qkey(r)) for r in base}
        bud = AudioBudget()
        bud.add(bud.cost(base)[1])
        gorder = sorted({group(r) for r in base}, key=lambda g: h(key, 'rr', g))
        queues = {g: [r for q, r in groups[g].items() if (g, q) not in have] for g in gorder}
        rnd = 0
        while len(chosen) < MAX_N and any(queues.values()):
            for g in gorder:
                if len(chosen) >= MAX_N:
                    break
                if queues[g]:
                    r = queues[g].pop(0)
                    d, new = bud.cost([r])
                    if bud.secs + d > MAX_H * 3600:
                        continue
                    chosen.append(r)
                    bud.add(new)
            rnd += 1
        if len(chosen) == len(base):
            stats['dense'] = 'no extra distinct question on the selected clips'
            return base, stats
        st = dict(n_items=len(chosen), n_clips=len({clip_key(r) for r in chosen}), hours=round(bud.secs / 3600, 3),
                  stop_reason='cap_1000_alldistinct' if len(chosen) >= MAX_N else 'test_exhausted_alldistinct',
                  per_clip_cap=None, **extra_stats)
        return chosen, st

    def fill(cap):
        def take(g):
            rs = list(groups[g].values())
            return rs if cap is None else rs[:cap]

        def density(g):
            rs = take(g)
            return len(rs) / max(AudioBudget().cost(rs)[0], 1e-3)
        order = sorted(groups, key=lambda g: (-density(g), h(key, 'dense', g)))
        out, bud, ng = [], AudioBudget(), 0
        for g in order:
            if len(out) >= MAX_N:
                break
            rs = take(g)[:MAX_N - len(out)]
            d, new = bud.cost(rs)
            if bud.secs + d > MAX_H * 3600:
                continue
            out += rs
            bud.add(new)
            ng += 1
        return out, bud.secs, ng

    for cap in caps:
        out, secs, ng = fill(cap)
        if len(out) >= MAX_N:
            break
    if len(out) <= len(base):
        stats['dense'] = 'dense fill gave no more items (%d vs %d); one per clip kept' % (len(out), len(base))
        return base, stats
    st = dict(n_items=len(out), n_clips=len({clip_key(r) for r in out}), n_groups=ng, hours=round(secs / 3600, 3),
              stop_reason='cap_1000_dense' if len(out) >= MAX_N else 'cap_10h_dense', per_clip_cap=cap, **extra_stats)
    return out, st


def make_item(key, n, question, audio, gold, score, template_id, source_idx, **extra):
    it = OrderedDict(eval_id='%s__%05d' % (key, n), key=key, question=question, audio=audio, gold=gold,
                     score=score, template_id=template_id, source=dict(test_row=source_idx))
    it.update(extra)
    return it


def gold_self_check(item):
    """The gold answer must score as correct (or as a perfect 'scored' item) under its own form."""
    r = core.score_item(item, item['gold'])
    ok = r['status'] == 'correct' or (r['status'] == 'scored' and (r['value'] in (None, 0, 0.0)))
    return ok, r


def write_task(key, items, task_eval, templates=None):
    """Write tasks/<key>/eval.jsonl and task_eval.json; refuse on schema or self-check problems.
    task_eval must hold at least: forms, metrics (list of {aggregator, params, headline}), headline,
    metric_text, why_metric, size (from select()), notes. templates = list of template dicts written to
    eval_templates.jsonl (each needs template_id and question_template)."""
    d = EVAL + 'tasks/' + key + '/'
    os.makedirs(d, exist_ok=True)
    ids, problems = set(), []
    for it in items:
        if it['eval_id'] in ids:
            problems.append('duplicate eval_id ' + it['eval_id'])
        ids.add(it['eval_id'])
        if not it['question'].strip():
            problems.append(it['eval_id'] + ': empty question')
        ok, r = gold_self_check(it)
        if not ok:
            problems.append('%s: gold does not score correct (%s: %s)' % (it['eval_id'], r['status'], r['detail']))
    warnings = option_audit(items)
    n_t = len({it['template_id'] for it in items})
    n_q = len({it['question'] for it in items})
    if problems:
        raise SystemExit('refusing to write %s:\n  ' % key + '\n  '.join(problems[:30]))
    u = unit(key)
    te = OrderedDict(key=key, dataset=u['dataset'], task=u['task'], taxonomy_task=u['taxonomy_task'],
                     family=u['family'], lane=u.get('lane'), status='draft', eval_split='test')
    te.update(task_eval)
    te['templates_used'] = n_t
    te['distinct_questions'] = n_q
    te['templates_total'] = len(templates) if templates is not None else te.get('templates_total')
    te['warnings'] = list(te.get('warnings') or []) + warnings
    if (te['templates_total'] or 0) < MIN_TEMPLATES:
        te['warnings'].append('fewer than %d templates' % MIN_TEMPLATES)
    for w in te['warnings']:
        print('  WARNING', w)
    with open(d + 'eval.jsonl', 'w', encoding='utf-8') as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + '\n')
    if templates is not None:
        with open(d + 'eval_templates.jsonl', 'w', encoding='utf-8') as fh:
            for t in templates:
                fh.write(json.dumps(t, ensure_ascii=False) + '\n')
    json.dump(te, open(d + 'task_eval.json', 'w'), indent=1, ensure_ascii=False)
    print('%s: %d items, %d clips, %.2f h (%s), %d templates used / %s written, %d distinct questions' % (
        key, len(items), te['size']['n_clips'], te['size']['hours'], te['size']['stop_reason'], n_t,
        te['templates_total'], n_q))
    return te


def option_audit(items, min_shown=20):
    """House rule 8 on MCQ items: no option text may be correct >90% (or 0%) of the times it is shown
    (texts shown fewer than min_shown times are skipped); gold letters should be spread over positions.
    yes/no items: the yes share should stay within 0.35-0.65. Returns warning strings."""
    from collections import Counter
    shown, right, pos, nopt = Counter(), Counter(), Counter(), Counter()
    yes = n_yn = 0
    for it in items:
        sp = it['score']
        if sp['form'] in ('mcq_single', 'mcq_multi'):
            gl = [sp['gold_letter']] if sp['form'] == 'mcq_single' else sp['gold_letters']
            for i, o in enumerate(sp['options']):
                L = 'ABCDEFGHIJ'[i]
                shown[o] += 1
                right[o] += L in gl
            for L in gl:
                pos[L] += 1
            nopt[len(sp['options'])] += 1
        elif sp['form'] == 'yesno':
            n_yn += 1
            yes += sp['gold_yesno'] == 'yes'
    w = []
    for o, n in shown.items():
        if n >= min_shown and (right[o] / n > 0.9 or right[o] == 0):
            w.append('option balance: %r correct %d/%d times shown' % (o, right[o], n))
    if pos:
        # expected share of each gold position if letters were uniform within each item's option count
        tot = sum(pos.values())
        exp = Counter()
        for k, c in nopt.items():
            for i in range(k):
                exp['ABCDEFGHIJ'[i]] += c / k
        nexp = sum(exp.values()) or 1
        for L, c in pos.items():
            if c / tot - exp[L] / nexp > 0.10:
                w.append('gold letter %s in %.0f%% of MCQ items (%.0f%% expected)' % (L, 100 * c / tot, 100 * exp[L] / nexp))
    if n_yn >= 20 and not 0.35 <= yes / n_yn <= 0.65:
        w.append('yes share %.2f over %d yes/no items' % (yes / n_yn, n_yn))
    return w


def load_items(key):
    with open(EVAL + 'tasks/' + key + '/eval.jsonl', encoding='utf-8') as fh:
        return [json.loads(l) for l in fh]


def load_task_eval(key):
    return json.load(open(EVAL + 'tasks/' + key + '/task_eval.json'))
