"""L5 music aggregators, wrapping mir_eval 0.8.2 (lane L5, 2026-11-19).

`l5_mirex_key`  (items in form l5_key)
    mirex_weighted   mean of mir_eval.key.weighted_score(gold, parsed) over all items; a failure scores 0.
    key_accuracy     share of items with the exact key and mode (failures wrong).
    share_exact / share_fifth / share_relative / share_parallel / share_other / share_fail
                     the MIREX error breakdown (shares of all items).
    The per-item value the form computes in pure Python is checked against mir_eval (raises on mismatch).

`l5_event_f`  (items in form l5_event_times)
    f_measure        mean over items of mir_eval.beat.f_measure(ref, est, window) (failures 0). mir_eval's
                     beat trimming (dropping the first 5 s) is NOT applied: the clips are 6-20 s excerpts.
    <kind>_f_measure the same mean restricted to items whose score.kind is <kind> (e.g. beat, downbeat).
    with continuity=True also cmlt / amlt (mir_eval.beat.continuity, default tolerances) over the items of
                     kind 'beat' (failures 0; items with fewer than 2 reference or estimated beats score 0).
"""
from collections import defaultdict

from ..metrics import metric


@metric('l5_mirex_key')
def l5_mirex_key(items, results, **_):
    import mir_eval
    n = max(len(items), 1)
    tot, cnt = 0.0, defaultdict(int)
    for it, r in zip(items, results):
        if r['status'] == 'fail' or r['parsed'] is None:
            cnt['fail'] += 1
            continue
        s = mir_eval.key.weighted_score(it['score']['gold_key'], r['parsed'])
        if abs(s - (r['value'] or 0.0)) > 1e-9:
            raise AssertionError('%s: form MIREX %s != mir_eval %s' % (it['eval_id'], r['value'], s))
        tot += s
        cnt[{1.0: 'exact', 0.5: 'fifth', 0.3: 'relative', 0.2: 'parallel'}.get(s, 'other')] += 1
    out = {'mirex_weighted': tot / n, 'key_accuracy': cnt['exact'] / n}
    for k in ('exact', 'fifth', 'relative', 'parallel', 'other', 'fail'):
        out['share_' + k] = cnt[k] / n
    return out


@metric('l5_event_f')
def l5_event_f(items, results, continuity=False, **_):
    import warnings
    import numpy as np
    import mir_eval
    by_kind = defaultdict(list)
    allf, cmlt, amlt = [], [], []
    for it, r in zip(items, results):
        sp = it['score']
        ref = np.array(sorted(float(x) for x in sp['ref']))
        if r['status'] == 'fail' or not r['parsed']:
            f = 0.0
            est = None
        else:
            est = np.array(sorted(float(x) for x in r['parsed']))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                f = float(mir_eval.beat.f_measure(ref, est, f_measure_threshold=float(sp.get('window', 0.07))))
            if abs(f - (r['value'] or 0.0)) > 1e-9:
                raise AssertionError('%s: form F %s != mir_eval %s' % (it['eval_id'], r['value'], f))
        allf.append(f)
        by_kind[sp.get('kind', 'event')].append(f)
        if continuity and sp.get('kind') == 'beat':
            if est is None or len(est) < 2 or len(ref) < 2:
                cmlt.append(0.0)
                amlt.append(0.0)
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    _, ct, _, at = mir_eval.beat.continuity(ref, est)
                cmlt.append(float(ct))
                amlt.append(float(at))
    out = {'f_measure': sum(allf) / max(len(allf), 1)}
    for k, v in sorted(by_kind.items()):
        out[k + '_f_measure'] = sum(v) / len(v)
        out['n_' + k] = len(v)
    if continuity:
        out['cmlt'] = sum(cmlt) / max(len(cmlt), 1)
        out['amlt'] = sum(amlt) / max(len(amlt), 1)
    return out


# ---------------------------------------------------------------- note sequences (l5_note_seq)

@metric('l5_note_ner')
def l5_note_ner(items, results, **_):
    """note_error_rate  corpus note error rate = sum(Levenshtein edits over MIDI numbers) / sum(reference notes),
                        the WER computation applied to note tokens; a failure counts as an empty output
                        (every reference note deleted).
    pc_error_rate       the same on pitch classes (octave errors forgiven), the note analogue of mir_eval RCA.
    sequence_accuracy   share of items whose note sequence is exactly right (failures wrong)."""
    E = PE = N = ok = 0
    for it, r in zip(items, results):
        n = len(it['score']['ref_midi'])
        N += n
        if r['status'] == 'fail':
            E += n
            PE += n
        else:
            E += r['errors']
            PE += r['pc_errors']
            ok += r['errors'] == 0
    return {'note_error_rate': E / max(N, 1), 'pc_error_rate': PE / max(N, 1),
            'sequence_accuracy': ok / max(len(items), 1)}


# ---------------------------------------------------------------- timed notes (l5_timed_notes)

def _notes_arr(rows):
    import numpy as np
    iv = np.array([[float(a), float(b) if b is not None else float(a) + 0.1] for a, b, _ in rows]).reshape(-1, 2)
    iv[:, 1] = np.maximum(iv[:, 1], iv[:, 0] + 1e-3)
    return iv


@metric('l5_note_f')
def l5_note_f(items, results, also_tols=(), **_):
    """note_f          mean over items of mir_eval.transcription.precision_recall_f1_overlap(..., offset_ratio=None)
                       F-measure: onset within onset_tol and pitch within 50 cents (failures 0).
    note_f_offset      the same with the default offset criterion (offset within 20% of the note or 50 ms).
    note_precision / note_recall   means of the onset-only P and R.
    note_f_<ms>ms      onset-only F at each extra tolerance in also_tols (seconds), e.g. note_f_100ms.
    The onset tolerance is each item's score.onset_tol (default 0.05). Checks the form's per-item F."""
    import warnings
    import numpy as np
    import mir_eval
    from ..forms.l5_music import _NOTE
    fs, fo, ps, rs = [], [], [], []
    ext = {t: [] for t in also_tols}
    for it, r in zip(items, results):
        ref = it['score']['ref']
        onset_tol = float(it['score'].get('onset_tol', 0.05))
        if r['status'] == 'fail' or not r['parsed']:
            fs.append(0.0), fo.append(0.0), ps.append(0.0), rs.append(0.0)
            for t in ext:
                ext[t].append(0.0)
            continue
        est = [(a, b, n) for a, b, n in r['parsed']]
        ri = _notes_arr([(a, b, None) for a, b, _ in ref])
        rp = np.array([440.0 * 2 ** ((int(m) - 69) / 12.0) for _, _, m in ref])
        ei = _notes_arr(est)
        ep = []
        for _, _, n in est:
            m = _NOTE.match(n)
            from ..forms.l5_music import note_midi
            ep.append(440.0 * 2 ** ((note_midi(m.group(1), m.group(2), m.group(3)) - 69) / 12.0))
        ep = np.array(ep)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            p, rr, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=onset_tol,
                                                                            offset_ratio=None)
            _, _, f2, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=onset_tol)
            for t in ext:
                ext[t].append(float(mir_eval.transcription.precision_recall_f1_overlap(
                    ri, rp, ei, ep, onset_tolerance=t, offset_ratio=None)[2]))
        if abs(f - (r['value'] or 0.0)) > 1e-9:
            raise AssertionError('%s: form note F %s != mir_eval %s' % (it['eval_id'], r['value'], f))
        fs.append(float(f)), fo.append(float(f2)), ps.append(float(p)), rs.append(float(rr))
    n = max(len(items), 1)
    out = {'note_f': sum(fs) / n, 'note_f_offset': sum(fo) / n, 'note_precision': sum(ps) / n,
           'note_recall': sum(rs) / n}
    for t, v in ext.items():
        out['note_f_%dms' % round(t * 1000)] = sum(v) / n
    return out


# ---------------------------------------------------------------- chords (l5_chords)

@metric('l5_wcsr')
def l5_wcsr(items, results, **_):
    """Weighted chord symbol recall (MIREX ACE), duration-weighted over the whole eval set (sum of correctly
    labelled time / sum of scored time), with mir_eval.chord comparisons on the merged intervals:
    wcsr_majmin (headline), wcsr_root, wcsr_sevenths, wcsr_mirex. Reference stretches labelled 'X' (unclear or
    unverified) are not scored. A failure scores 0 over the item's scored time. Checks the form's per-item value."""
    import warnings
    import numpy as np
    import mir_eval
    from ..forms.l5_music import est_partition
    tot = {k: [0.0, 0.0] for k in ('majmin', 'root', 'sevenths', 'mirex')}
    for it, r in zip(items, results):
        sp = it['score']
        ref = [(float(a), float(b), l) for a, b, l in sp['ref']]
        t0, t1 = float(sp['span'][0]), float(sp['span'][1])
        est = [(t0, t1, 'X')] if r['status'] == 'fail' or not r['parsed'] else est_partition(
            [(a, b, l) for a, b, l in r['parsed']], t0, t1)
        ri = np.array([[a, b] for a, b, _ in ref])
        ei = np.array([[a, b] for a, b, _ in est])
        iv, rl, el = mir_eval.util.merge_labeled_intervals(ri, [l for _, _, l in ref], ei, [l for _, _, l in est])
        d = mir_eval.util.intervals_to_durations(iv)
        for k in tot:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                c = getattr(mir_eval.chord, k)(rl, el)
            valid = c >= 0
            vd = float(d[valid].sum())
            cd = float((c[valid] * d[valid]).sum())
            if k == 'majmin' and r['status'] != 'fail':
                if abs(vd - r['valid_dur']) > 1e-6 or abs(cd - r['correct_dur']) > 1e-6:
                    raise AssertionError('%s: form majmin %s/%s != mir_eval %s/%s' % (
                        it['eval_id'], r['correct_dur'], r['valid_dur'], cd, vd))
            tot[k][0] += cd
            tot[k][1] += vd
    return {'wcsr_' + k: (v[0] / v[1] if v[1] else 0.0) for k, v in tot.items()}


# ---------------------------------------------------------------- structure (l5_sections)

@metric('l5_segment')
def l5_segment(items, results, **_):
    """Means over items of mir_eval.segment.detection(trim=True) F-measure at 0.5 s (hr05_f, headline) and 3 s
    (hr3_f), plus mir_eval.segment.pairwise frame-clustering F (pairwise_f, over items whose reference has section labels; estimates are
    adjusted to the reference span). Failures score 0. Checks the form's per-item value at its own window."""
    import warnings
    import numpy as np
    import mir_eval
    h5, h3, pw = [], [], []
    for it, r in zip(items, results):
        sp = it['score']
        rb = sorted(set(float(x) for x in sp['ref_bounds']))
        ri = np.array([[a, b] for a, b in zip(rb, rb[1:])])
        rl = sp.get('ref_labels')
        if r['status'] == 'fail' or not r['parsed']:
            h5.append(0.0), h3.append(0.0)
            if rl:
                pw.append(0.0)
            continue
        ch = r['parsed']
        eb = sorted(set([a for a, _, _ in ch] + [b for _, b, _ in ch if b is not None]))
        if len(eb) < 2:
            eb = eb + [eb[-1] + 1e-3]
        ei = np.array([[a, b] for a, b in zip(eb, eb[1:])])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            f5 = mir_eval.segment.detection(ri, ei, window=0.5, trim=True)[2]
            f3 = mir_eval.segment.detection(ri, ei, window=3.0, trim=True)[2]
            w = float(sp.get('window', 0.5))
            fw = f5 if w == 0.5 else mir_eval.segment.detection(ri, ei, window=w, trim=True)[2]
            if abs(fw - (r['value'] or 0.0)) > 1e-9:
                raise AssertionError('%s: form boundary F %s != mir_eval %s' % (it['eval_id'], r['value'], fw))
            # labels: the label of the chunk that starts at each estimated interval's start
            lab_at = {}
            for a, b, l in ch:
                lab_at.setdefault(a, (l or '').lower().strip())
            el = [lab_at.get(a, '') or 'unlabelled' for a, _ in ei]
            if rl:
                # pairwise needs both annotations to start at 0: pad the reference with a leading 'silence' section
                # (mir_eval.util.adjust_intervals) and fit the estimate to the same span
                ri2, rl2 = mir_eval.util.adjust_intervals(ri, list(rl), 0.0, ri[-1, 1], 'silence', 'silence')
                ai, al = mir_eval.util.adjust_intervals(ei, el, 0.0, ri[-1, 1], 'none', 'none')
                pw.append(float(mir_eval.segment.pairwise(ri2, rl2, ai, al)[2]))
        h5.append(float(f5)), h3.append(float(f3))
    n = max(len(items), 1)
    return {'hr05_f': sum(h5) / n, 'hr3_f': sum(h3) / n, 'pairwise_f': sum(pw) / max(len(pw), 1),
            'n_pairwise': len(pw)}


# ---------------------------------------------------------------- tempo (number form)

@metric('l5_tempo')
def l5_tempo(items, results, tol=0.04, **_):
    """MIREX / Gouyon et al. (2006) tempo accuracies on number-form items (gold_value = BPM):
    acc1 = |est - ref| <= tol * ref; acc2 = the same against ref x {1, 2, 3, 1/2, 1/3} (octave errors allowed).
    Failures count as wrong for both. Also mae_bpm over parsed items."""
    a1 = a2 = 0
    errs = []
    for it, r in zip(items, results):
        if r['status'] == 'fail' or r['parsed'] is None:
            continue
        g, p = float(it['score']['gold_value']), float(r['parsed'])
        errs.append(abs(g - p))
        a1 += abs(p - g) <= tol * g + 1e-9
        a2 += any(abs(p - g * k) <= tol * g * k + 1e-9 for k in (1, 2, 3, 0.5, 1 / 3.0))
    n = max(len(items), 1)
    return {'acc1': a1 / n, 'acc2': a2 / n, 'mae_bpm': sum(errs) / len(errs) if errs else float('nan')}


# ---------------------------------------------------------------- single pitch (l5_note)

@metric('l5_pitch')
def l5_pitch(items, results, **_):
    """pitch_accuracy (exact MIDI note), pitch_class_accuracy (octave errors forgiven, as mir_eval melody RCA does for
    frames), within_1_semitone, and octave_error_share (right pitch class, wrong octave). Failures count as wrong."""
    n = max(len(items), 1)
    ex = pc = w1 = oc = 0
    for r in results:
        if r['status'] == 'fail':
            continue
        ex += r['status'] == 'correct'
        pc += bool(r['pc_ok'])
        w1 += abs(r['semitones_off']) <= 1
        oc += bool(r['pc_ok']) and r['semitones_off'] != 0
    return {'pitch_accuracy': ex / n, 'pitch_class_accuracy': pc / n, 'within_1_semitone': w1 / n,
            'octave_error_share': oc / n}


@metric('l5_label_breakdown')
def l5_label_breakdown(items, results, macro=True, balanced=False, **_):
    """Single-label units with a statements share (round 2): accuracy on the single-answer items (`accuracy_single`)
    and on the "which statements are true" items (`accuracy_statements`, exact set; `example_f1_statements` beside it),
    with their counts; `macro_f1` / `balanced_accuracy` (the built-in definitions) over the single-answer items only,
    because a statements item has no single gold class. Failures count as wrong (F1 0)."""
    from ..metrics import METRICS
    si = [(it, r) for it, r in zip(items, results) if it['score']['form'] == 'mcq_single']
    st = [(it, r) for it, r in zip(items, results) if it['score']['form'] == 'mcq_multi']
    ok = lambda r: r['status'] == 'correct'  # noqa: E731
    out = {'accuracy_single': sum(ok(r) for _, r in si) / max(len(si), 1), 'n_single': len(si),
           'accuracy_statements': sum(ok(r) for _, r in st) / max(len(st), 1), 'n_statements': len(st),
           'example_f1_statements': sum((r['value'] or 0.0) if r['status'] != 'fail' else 0.0 for _, r in st) / max(len(st), 1)}
    if si:
        a, b = [x for x, _ in si], [y for _, y in si]
        if macro:
            out.update(METRICS['macro_f1'](a, b))
        if balanced:
            out.update(METRICS['balanced_accuracy'](a, b))
    return out


@metric('l5_multi_breakdown')
def l5_multi_breakdown(items, results, **_):
    """Multi-answer fix (2026-11-24, MULTIFIX.md): accuracy-headline units that pool single-answer items (mcq_single,
    yesno) with multi-answer items (mcq_multi: select-all or "which statements are true", correct only on the exact set).
    accuracy_single   accuracy over the items that are not mcq_multi (failures wrong);
    accuracy_multi    exact-set accuracy over the mcq_multi items (failures wrong);
    example_f1_multi  mean per-item F1 of the chosen option set over the mcq_multi items (failures 0);
    n_single, n_multi item counts."""
    si = [r for it, r in zip(items, results) if it['score']['form'] != 'mcq_multi']
    mu = [r for it, r in zip(items, results) if it['score']['form'] == 'mcq_multi']
    ok = lambda r: r['status'] == 'correct'  # noqa: E731
    return {'accuracy_single': sum(map(ok, si)) / max(len(si), 1), 'n_single': len(si),
            'accuracy_multi': sum(map(ok, mu)) / max(len(mu), 1), 'n_multi': len(mu),
            'example_f1_multi': sum((r['value'] or 0.0) if r['status'] != 'fail' else 0.0 for r in mu) / max(len(mu), 1)}


@metric('l5_within')
def l5_within(items, results, tols=(1.0, 2.0), **_):
    """Issues round 2 (2026-11-25), number-form time items: within_<t>s = share of ALL items whose parsed value is within
    t seconds of score.gold_value (|err| <= t + 1e-9, the core number form's rule); failures count as wrong.
    The item's own tolerance is the headline (built-in regression within_tol); these are the looser views."""
    n = max(len(items), 1)
    out = {}
    for t in tols:
        ok = sum(1 for it, r in zip(items, results) if r['status'] != 'fail' and r['parsed'] is not None
                 and abs(float(r['parsed']) - float(it['score']['gold_value'])) <= t + 1e-9)
        out['within_%gs' % t] = ok / n
    return out
