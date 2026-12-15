"""Lane L4 aggregator for timestamped event output (form l4_events): sed_eval event- and segment-based metrics.

l4_sed(t_collar=0.2, percentage_of_length=0.2, time_resolution=1.0)
  Every item is one 'file' (its eval_id). Reference = score.gold_events; estimate = the parsed spans (a failed
  item contributes an empty estimate, so all its reference events count as missed). The event label list is the
  union of the labels the questions asked about.
  - event-based (sed_eval.sound_event.EventBasedMetrics, optimal matching, onset collar t_collar, offset collar
    max(t_collar, percentage_of_length * reference length)):
      event_f1 (overall / micro F1; NaN from an all-empty output is reported as 0), event_er (error rate), event_f1_macro (class-wise mean F1 over labels that
      have at least one reference event)
  - segment-based (SegmentBasedMetrics, time_resolution s segments, evaluated over score.duration):
      segment_f1 (micro), segment_er, segment_f1_macro (as above)
"""
import math

from ..metrics import metric


def _events(items, results):
    ref, est = [], []
    for it, r in zip(items, results):
        f = it['eval_id']
        ref.append([dict(filename=f, event_label=l, onset=float(a), offset=float(b))
                    for l, a, b in it['score']['gold_events']])
        if r['status'] == 'fail' or not r.get('parsed'):
            est.append([])
        else:
            est.append([dict(filename=f, event_label=l, onset=float(a), offset=float(b)) for l, a, b in r['parsed']])
    return ref, est


def _macro(class_wise, labels_with_ref):
    vals = [class_wise[l]['f_measure']['f_measure'] for l in labels_with_ref]
    vals = [0.0 if (v is None or (isinstance(v, float) and math.isnan(v))) else v for v in vals]
    return sum(vals) / len(vals) if vals else 0.0


@metric('l4_sed')
def l4_sed(items, results, t_collar=0.2, percentage_of_length=0.2, time_resolution=1.0, **_):
    import dcase_util
    import sed_eval
    labels = sorted({l for it in items for l in it['score']['labels']})
    with_ref = sorted({l for it in items for l, _, _ in it['score']['gold_events']})
    ev = sed_eval.sound_event.EventBasedMetrics(event_label_list=labels, t_collar=t_collar,
                                                percentage_of_length=percentage_of_length)
    sg = sed_eval.sound_event.SegmentBasedMetrics(event_label_list=labels, time_resolution=time_resolution)
    ref, est = _events(items, results)
    for it, rf, es in zip(items, ref, est):
        R = dcase_util.containers.MetaDataContainer(rf)
        E = dcase_util.containers.MetaDataContainer(es)
        ev.evaluate(reference_event_list=R, estimated_event_list=E)
        sg.evaluate(reference_event_list=R, estimated_event_list=E,
                    evaluated_length_seconds=float(it['score']['duration']))
    eo, so = ev.results_overall_metrics(), sg.results_overall_metrics()
    ec, sc = ev.results_class_wise_metrics(), sg.results_class_wise_metrics()
    return {'event_f1': _num(eo['f_measure']['f_measure']), 'event_er': eo['error_rate']['error_rate'],
            'event_f1_macro': _macro(ec, with_ref),
            'segment_f1': _num(so['f_measure']['f_measure']), 'segment_er': so['error_rate']['error_rate'],
            'segment_f1_macro': _macro(sc, with_ref)}


def _num(v):
    """sed_eval gives NaN F1 when nothing was output (precision 0/0); with reference events present that is 0."""
    return 0.0 if v is None or (isinstance(v, float) and math.isnan(v)) else v
