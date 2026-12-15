"""Intersection-based F1 (PSDS criteria) at the one operating point a text answer gives (issues 2026-11-24, item 4).

psds_f1(dtc=0.7, gtc=0.7, cttc=0.3)
  psds_eval 0.5.3 (Bilen et al., ICASSP 2020) with the DCASE 2021+ scenario-1 thresholds DTC 0.7, GTC 0.7, CTTC 0.3.
  Every item is one file (its eval_id, duration = score.duration); ground truth = score.gold_events; detections = the
  parsed spans of the l4_events form (a failure contributes no detection). Class list = every label a question asked
  about. psds_eval refuses overlapping events of one class in one file, so a model's overlapping same-label spans are
  merged into their union first (gold spans never overlap).
  Counts come from psds_eval's own intersection criteria (PSDSEval._evaluate_detections, the routine behind
  compute_macro_f_score): TP = ground-truth events detected under DTC + GTC; FP = detections that are not true positives
  (psds_eval counts them against its WORLD class, cross-triggers included); FN = ground-truth events - TP.
  Returns
    psds_f1        micro (pooled TP / FP / FN over classes) intersection-based F1
    psds_f1_macro  mean per-class F1 over classes with at least one ground-truth event (a class with ground truth and
                   no hit scores 0; psds_eval's compute_macro_f_score would drop it as NaN, which inflates the mean)
    psds_p, psds_r micro precision and recall
  Per-class F1 ({label: {f1, tp, fp, fn}} for the classes with ground truth) is NOT in the returned metrics (it has
  hundreds of labels on AudioSet-Strong and would swamp report.md; ruling 2026-11-24): when FSD_EVAL_OUT is set
  (run_eval sets it to --out) it is written to <out>/items/<key>.psds_per_class.json.
  True PSDS (the area under the PSD-ROC) needs detections at many score thresholds; a text answer is a single operating
  point; psds1 below scores that single point.

psds1(dtc=0.7, gtc=0.7, cttc=0.3, alpha_ct=0.0, alpha_st=1.0, max_efpr=100.0, source='events')
  (issues round 2, 2026-11-25: the headline of AudioSet-Strong SED, Slakh2100 MusicEventDetection and VocalSet
  MelodyExtractionFull.) PSDS scenario 1 (DCASE 2021-2024 task 4: DTC 0.7, GTC 0.7, CTTC 0.3, alpha_ct 0, alpha_st 1,
  max_efpr 100 per hour) from psds_eval 0.5.3's own PSDSEval.add_operating_point + PSDSEval.psds, with the ONE operating
  point a text answer gives (plus psds_eval's zero point). Each class's PSD-ROC is then a step: TPR 0 below the class's
  FP rate, the class's TPR from there to max_efpr; eTPR = mean - alpha_st * std over classes; PSDS = area / max_efpr.
  NOT comparable to threshold-swept PSDS values of score-outputting systems (a single point is the lower envelope).
  source 'events': ground truth = score.gold_events [label, on, off], detections = the parsed [label, on, off] spans
  (form l4_events). source 'notes': ground truth = score.ref [on, off, midi] labelled by note name (C4, F#3; form
  l5_music.midi_name), detections = the parsed [on, off, note name] (form l5_timed_notes); file duration =
  score.duration, else the item's loaded audio length.
  Classes = the labels with at least one ground-truth event in the eval set: psds_eval needs a ground truth count per
  class (a class with none has no TPR), and with alpha_ct = 0 detections of other labels do not enter PSDS (they are
  kept in psds_f1 / event F1). Same-label overlapping spans of an answer are merged first (as in psds_f1). A failure or
  an empty answer adds no detection. FP rates are per hour of the whole eval set (psds_eval's default).
  Returns psds1, psds1_alpha_st0 (the same area without the across-class instability penalty, a diagnostic: with few
  events per class the per-class TPRs are near 0/1, so their std is large and PSDS1 = max(0, mean - std) can be 0
  even at a mean TPR near 0.5), psds1_tpr_mean (mean TPR over classes at the operating point), psds1_efpr_mean (mean
  FP per hour over classes), psds1_n_classes.
"""
import json
import os

from ..metrics import metric


def _merge(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 0.0


def _gt_det(items, results, source):
    from ..forms.l5_music import midi_name
    gt, det, meta = [], [], []
    for it, r in zip(items, results):
        f = it['eval_id']
        sp = it['score']
        dur = sp.get('duration')
        if dur is None:
            dur = sum(float(a['loaded_duration']) for a in it['audio'])
        meta.append(dict(filename=f, duration=float(dur)))
        if source == 'notes':
            g = [(midi_name(int(m)), float(a), float(b)) for a, b, m in sp['ref']]
        else:
            g = [(l, float(a), float(b)) for l, a, b in sp['gold_events']]
        for l, a, b in g:
            gt.append(dict(filename=f, onset=a, offset=b, event_label=l))
        if r['status'] != 'fail' and r.get('parsed'):
            by = {}
            ps = [(n, a, b) for a, b, n in r['parsed']] if source == 'notes' else r['parsed']
            for l, a, b in ps:
                if b is not None and float(b) > float(a):
                    by.setdefault(l, []).append((float(a), float(b)))
            for l in sorted(by):
                for a, b in _merge(by[l]):
                    det.append(dict(filename=f, onset=a, offset=b, event_label=l))
    return gt, det, meta


def _fast_psds_eval():
    """PSDSEval whose psd_roc_curves skips the per-class-pair TPR-vs-cross-trigger-rate curves: they are O(classes^2)
    step_curve calls (hours on 400+ AudioSet classes) that psds() does not use (it reads only the TPR-vs-eFPR curves,
    and eFPR already folds in alpha_ct). The TPR-vs-FPR and TPR-vs-eFPR curves are computed exactly as in psds_eval."""
    import numpy as np
    from psds_eval import PSDSEval
    from psds_eval.psds import PSDROC

    class _P(PSDSEval):
        def psd_roc_curves(self, alpha_ct, linear_interp=False):
            pcr = self._effective_fp_rate(alpha_ct)
            n_classes = len(self.class_names) - 1
            fpr_points = np.unique(np.sort(pcr.fp_rate.flatten()))
            efpr_points = np.unique(np.sort(pcr.effective_fp_rate.flatten()))
            tpr_v_fpr = np.full((n_classes, fpr_points.size), np.nan)
            tpr_v_efpr = np.full((n_classes, efpr_points.size), np.nan)
            _curve = self.perform_interp if linear_interp else self.step_curve
            for c in range(n_classes):
                tpr_v_fpr[c] = _curve(fpr_points, pcr.fp_rate[c], pcr.tp_ratio[c])
                tpr_v_efpr[c] = _curve(efpr_points, pcr.effective_fp_rate[c], pcr.tp_ratio[c])
            f = PSDROC(yp=tpr_v_fpr, xp=fpr_points, mean=np.nanmean(tpr_v_fpr, axis=0),
                       std=np.nanstd(tpr_v_fpr, axis=0))
            e = PSDROC(yp=tpr_v_efpr, xp=efpr_points, mean=np.nanmean(tpr_v_efpr, axis=0),
                       std=np.nanstd(tpr_v_efpr, axis=0))
            return f, None, e
    return _P


@metric('psds1')
def psds1(items, results, dtc=0.7, gtc=0.7, cttc=0.3, alpha_ct=0.0, alpha_st=1.0, max_efpr=100.0, source='events',
          **_):
    import warnings
    import numpy as np
    import pandas as pd
    PSDSEval = _fast_psds_eval()
    gt, det, meta = _gt_det(items, results, source)
    cols = ['filename', 'onset', 'offset', 'event_label']
    labels = sorted({g['event_label'] for g in gt if g['offset'] > g['onset']})
    det = [d for d in det if d['event_label'] in set(labels)]
    out = {'psds1': 0.0, 'psds1_alpha_st0': 0.0, 'psds1_tpr_mean': 0.0, 'psds1_efpr_mean': 0.0, 'psds1_n_classes': len(labels)}
    if not labels or not det:
        return out
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ev = PSDSEval(dtc_threshold=dtc, gtc_threshold=gtc, cttc_threshold=cttc, class_names=labels,
                      ground_truth=pd.DataFrame(gt, columns=cols),
                      metadata=pd.DataFrame(meta, columns=['filename', 'duration']))
        ev.add_operating_point(pd.DataFrame(det, columns=cols))
        ps = ev.psds(alpha_ct=alpha_ct, alpha_st=alpha_st, max_efpr=max_efpr)
        ps0 = ev.psds(alpha_ct=alpha_ct, alpha_st=0.0, max_efpr=max_efpr)
    op = ev.operating_points.iloc[0]
    out['psds1'] = float(ps.value)
    out['psds1_alpha_st0'] = float(ps0.value)
    out['psds1_tpr_mean'] = float(np.nanmean(op['tpr']))
    out['psds1_efpr_mean'] = float(np.nanmean(op['fpr']))
    return out


@metric('psds_f1')
def psds_f1(items, results, dtc=0.7, gtc=0.7, cttc=0.3, **_):
    import pandas as pd
    from psds_eval import PSDSEval
    from psds_eval.psds import WORLD
    labels = sorted({l for it in items for l in it['score']['labels']})
    gt, det, meta = [], [], []
    for it, r in zip(items, results):
        f = it['eval_id']
        meta.append(dict(filename=f, duration=float(it['score']['duration'])))
        for l, a, b in it['score']['gold_events']:
            gt.append(dict(filename=f, onset=float(a), offset=float(b), event_label=l))
        if r['status'] != 'fail' and r.get('parsed'):
            by = {}
            for l, a, b in r['parsed']:
                if float(b) > float(a):  # zero-length spans carry no time (psds_eval drops them too)
                    by.setdefault(l, []).append((float(a), float(b)))
            for l in sorted(by):
                for a, b in _merge(by[l]):
                    det.append(dict(filename=f, onset=a, offset=b, event_label=l))
    cols = ['filename', 'onset', 'offset', 'event_label']
    # a detection whose label is outside the set's vocabulary (model outputs such as "choir" or "first reference")
    # cannot be matched to any class: it is a false positive for the micro scores, not attributed to a class
    # (2026-11-25, model runs; psds_eval raises KeyError on unknown labels)
    # psds_eval also needs ground-truth time for every class it scores (cross-trigger rates divide by it), so on a
    # subset run (e.g. 100 items) a vocabulary class with no reference event is left out of class_names and its
    # detections count as unattributed false positives too
    gt_labels = {g['event_label'] for g in gt if g['offset'] > g['onset']}
    labels = [l for l in labels if l in gt_labels] or labels
    vocab = set(labels)
    n_oov = sum(d['event_label'] not in vocab for d in det)
    det = [d for d in det if d['event_label'] in vocab]
    gt_t = pd.DataFrame(gt, columns=cols)
    det_t = pd.DataFrame(det, columns=cols)
    ev = PSDSEval(dtc_threshold=dtc, gtc_threshold=gtc, cttc_threshold=cttc, class_names=labels,
                  ground_truth=gt_t, metadata=pd.DataFrame(meta, columns=['filename', 'duration']))
    n_gt = ev._get_dataset_counts()
    names = sorted(set(ev.class_names).difference([WORLD]))
    tp, fp = {c: 0 for c in names}, {c: 0 for c in names}
    if len(det_t):
        counts, _, _, _ = ev._evaluate_detections(ev._init_det_table(det_t))
        for i, c in enumerate(names):
            tp[c] = int(counts[i, i])
            fp[c] = int(counts[i, -1])
    fn = {c: int(n_gt.get(c, 0)) - tp[c] for c in names}
    with_gt = [c for c in names if n_gt.get(c, 0) > 0]
    per = {c: _f1(tp[c], fp[c], fn[c]) for c in with_gt}
    TP, FP, FN = sum(tp.values()), sum(fp.values()) + n_oov, sum(fn.values())
    out_dir = os.environ.get('FSD_EVAL_OUT')
    if out_dir and items:
        os.makedirs(os.path.join(out_dir, 'items'), exist_ok=True)
        with open(os.path.join(out_dir, 'items', '%s.psds_per_class.json' % items[0]['key']), 'w', encoding='utf-8') as fh:
            json.dump(dict(dtc=dtc, gtc=gtc, cttc=cttc, per_class={c: dict(f1=per[c], tp=tp[c], fp=fp[c], fn=fn[c])
                                                                    for c in with_gt}),
                      fh, indent=1, ensure_ascii=False)
    return {'psds_f1': _f1(TP, FP, FN), 'psds_f1_macro': sum(per.values()) / len(per) if per else 0.0,
            'psds_p': TP / (TP + FP) if TP + FP else 0.0, 'psds_r': TP / (TP + FN) if TP + FN else 0.0,
            'psds_oov_detections': n_oov}
