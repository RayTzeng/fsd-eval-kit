"""Lane L4 aggregator for single-interval items (form l4_interval).

l4_interval_stats(tols=[0.1, 0.25])
  over items whose gold is an interval and whose answer is an interval (parsed):
    onset_mae, offset_mae (seconds), n_both_intervals
  over all items (failures count as wrong):
    within_<t>   share of items correct at tolerance t (both ends within t s; a no-sound gold needs a "none" answer)
  sound vs no-sound detection over all items (failure = no decision, counted wrong):
    detection_accuracy
"""
from ..metrics import metric


@metric('l4_interval_stats')
def l4_interval_stats(items, results, tols=(0.1, 0.25), **_):
    e_on, e_off = [], []
    within = {t: 0 for t in tols}
    det = 0
    for it, r in zip(items, results):
        g = it['score'].get('gold_span')
        if r['status'] == 'fail':
            continue
        p = r['parsed']
        det += (g is None) == (not p)
        if g is None:
            if not p:
                for t in tols:
                    within[t] += 1
            continue
        if not p:
            continue
        a, b = abs(p[0] - g[0]), abs(p[1] - g[1])
        e_on.append(a)
        e_off.append(b)
        for t in tols:
            within[t] += a <= t + 1e-9 and b <= t + 1e-9
    n = max(len(items), 1)
    out = {'within_%g' % t: within[t] / n for t in tols}
    out['detection_accuracy'] = det / n
    out['n_both_intervals'] = len(e_on)
    out['onset_mae'] = sum(e_on) / len(e_on) if e_on else float('nan')
    out['offset_mae'] = sum(e_off) / len(e_off) if e_off else float('nan')
    return out


@metric('l4_frame_vad')
def l4_frame_vad(items, results, frame=0.01, **_):
    """Issues round 2 (2026-11-25): the VAD / activity-detection literature standard on hard decisions, frame level.
    Every item's clip (length = its loaded audio) is cut into `frame` s frames (10 ms); reference frames are active
    inside score.gold_span (none on a silent clip), estimated frames inside the answered interval (none for a "none"
    answer or a failure, so a failure on a sound clip misses every active frame). Frame activity comes from sed_eval's
    own event roll (sed_eval.util.event_list_to_event_roll + match_event_roll_lengths at time_resolution = frame, as
    SegmentBasedMetrics builds it); the counts are pooled over the set (vectorised; identical to SegmentBasedMetrics'
    Ntp / Ntn / Nfp / Nfn for one class):
      frame_f1, frame_precision, frame_recall   F / P / R of active frames
      miss_rate          missed active frames / reference active frames (FN / (TP + FN))
      false_alarm_rate   false active frames / reference inactive frames (FP / (FP + TN))
      detection_error_rate   (FN + FP) / reference active frames, the NIST DER of a one-speaker system without
                         speaker confusion (= sed_eval's segment error rate for one class)
      n_frames, n_ref_active"""
    import math
    import dcase_util
    from sed_eval import util
    tp = tn = fp = fn = 0
    for it, r in zip(items, results):
        f = it['eval_id']
        dur = sum(float(a['loaded_duration']) for a in it['audio'])
        g = it['score'].get('gold_span')
        ref = [dict(filename=f, event_label='sound', onset=float(g[0]), offset=float(g[1]))] if g else []
        p = r.get('parsed') if r['status'] != 'fail' else None
        est = [dict(filename=f, event_label='sound', onset=float(p[0]), offset=min(float(p[1]), dur))] if p else []
        n = int(math.ceil(dur / float(frame)))
        rr = util.event_list_to_event_roll(source_event_list=dcase_util.containers.MetaDataContainer(ref),
                                           event_label_list=['sound'], time_resolution=frame)
        er = util.event_list_to_event_roll(source_event_list=dcase_util.containers.MetaDataContainer(est),
                                           event_label_list=['sound'], time_resolution=frame)
        rr, er = util.match_event_roll_lengths(rr, er, n)
        a, b = rr[:, 0] > 0, er[:, 0] > 0
        tp += int((a & b).sum())
        tn += int((~a & ~b).sum())
        fp += int((~a & b).sum())
        fn += int((a & ~b).sum())
    n_ref, n_sys = tp + fn, tp + fp
    return {'frame_f1': 2 * tp / (n_ref + n_sys) if n_ref + n_sys else 0.0,
            'frame_precision': tp / n_sys if n_sys else 0.0, 'frame_recall': tp / n_ref if n_ref else 0.0,
            'miss_rate': fn / n_ref if n_ref else 0.0, 'false_alarm_rate': fp / (fp + tn) if fp + tn else 0.0,
            'detection_error_rate': (fn + fp) / n_ref if n_ref else 0.0, 'n_frames': tp + tn + fp + fn,
            'n_ref_active': n_ref}
