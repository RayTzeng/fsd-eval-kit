"""Lane L2, GLOBE SpeakerAttributeUnderstandingAndASR: per-slot accuracy of the chosen MCQ option.

`saua_slot_accuracy`: a breakdown of the headline accuracy (2026-11-25, age added to the task). Each MCQ item
carries item['slots'] = one dict per option (letter order) giving the option's value for each slot it states
(gender, age, accent, and transcript where the option has one), and item['gold_slots'] = the gold values. For every
slot, slot_acc_<slot> = share of MCQ items stating that slot whose chosen option has the gold value there; a failure
(no parsable letter) counts as wrong. Also reported: n_slot_<slot> (items stating the slot) and
acc_items_with_age / acc_items_without_age = item accuracy (all forms, headline rule) on items that do / do not ask
age (item['asks_age']). Yes/no items take part only in the last two.
"""
from ..metrics import metric

_L = 'ABCDEFGHIJ'


@metric('saua_slot_accuracy')
def saua_slot_accuracy(items, results, **_):
    n, k = {}, {}
    ia = [0, 0]
    na = [0, 0]
    for it, r in zip(items, results):
        ok = r['status'] == 'correct'
        tgt = ia if it.get('asks_age') else na
        tgt[0] += ok
        tgt[1] += 1
        slots = it.get('slots')
        if not slots:
            continue
        gold = it['gold_slots']
        chosen = None
        if r['status'] != 'fail' and isinstance(r.get('parsed'), str) and r['parsed'] in _L:
            i = _L.index(r['parsed'])
            if i < len(slots):
                chosen = slots[i]
        for s, gv in gold.items():
            n[s] = n.get(s, 0) + 1
            k[s] = k.get(s, 0) + int(chosen is not None and chosen.get(s) == gv)
    out = {}
    for s in sorted(n):
        out['slot_acc_' + s] = k[s] / n[s]
        out['n_slot_' + s] = n[s]
    if ia[1]:
        out['acc_items_with_age'] = ia[0] / ia[1]
    if na[1]:
        out['acc_items_without_age'] = na[0] / na[1]
    return out


@metric('saua_composite')
def saua_composite(items, results, **_):
    """Headline of the free-form rebuild (2026-11-25, user: "score by the mean/aggregation of accuracy and WER?"):
    saua_score = 0.5 * attribute_accuracy + 0.5 * max(0, 1 - pc_wer), where
      attribute_accuracy = pooled over every categorical field asked (profile fields + route items whose gold is an
                           attribute); a failure or a missing / unparsable field counts as wrong;
      pc_wer = corpus PC-WER (core.pc_tokens) over every transcript asked (profile transcripts + route items whose gold
               is the transcript); a failure or a wrong branch is an empty hypothesis.
    Beside it: wer (english-normalised corpus WER), slot_acc_<gender|age|accent>, item_all_attr_acc (items with at
    least one categorical field, all of them right), route_branch_acc (route items whose output took the gold branch),
    and per family fam_<family>_{n, attr_acc, pc_wer}."""
    from ..core import pc_tokens, tokens, normalise_text

    def tlen(t):
        return len(pc_tokens(t)), len(tokens(normalise_text(t, 'english'), 'word'))

    acc = [0, 0]; slot = {}; allok = [0, 0]; br = [0, 0]; pe = [0, 0]; we = [0, 0]; fam = {}
    for it, r in zip(items, results):
        sp = it['score']
        f = fam.setdefault(it.get('family', '?'), dict(n=0, a=[0, 0], p=[0, 0]))
        f['n'] += 1
        failed = r['status'] == 'fail'
        if sp.get('kind') == 'profile':
            asked = [x for x in sp['fields'] if x != 'transcript']
            ref = sp['gold_fields'].get('transcript') if 'transcript' in sp['fields'] else None
        else:
            asked = [sp['slot']] if sp['branch'] == 'attr' else []
            ref = sp['ref'] if sp['branch'] == 'transcript' else None
            br[1] += 1
            br[0] += 0 if failed else int(r.get('branch_ok', 0))
        got = {} if failed else (r.get('slots') or {})
        for x in asked:
            ok = int(got.get(x, 0))
            acc[0] += ok; acc[1] += 1
            s = slot.setdefault(x, [0, 0]); s[0] += ok; s[1] += 1
            f['a'][0] += ok; f['a'][1] += 1
        if asked:
            allok[1] += 1
            allok[0] += int(all(got.get(x, 0) for x in asked))
        if ref is not None:
            if failed or 'errors_pc' not in r:
                lp, lw = tlen(ref)
                ep, ew = lp, lw
            else:
                ep, lp, ew, lw = r['errors_pc'], r['ref_len_pc'], r['errors'], r['ref_len']
            pe[0] += ep; pe[1] += lp; we[0] += ew; we[1] += lw
            f['p'][0] += ep; f['p'][1] += lp
    out = {}
    aa = acc[0] / acc[1] if acc[1] else 0.0
    pw = pe[0] / pe[1] if pe[1] else 0.0
    out['saua_score'] = 0.5 * aa + 0.5 * max(0.0, 1.0 - pw)
    out['attribute_accuracy'] = aa
    out['pc_wer'] = pw
    out['wer'] = we[0] / we[1] if we[1] else 0.0
    for x in sorted(slot):
        out['slot_acc_' + x] = slot[x][0] / slot[x][1]
        out['n_slot_' + x] = slot[x][1]
    out['item_all_attr_acc'] = allok[0] / allok[1] if allok[1] else 0.0
    out['route_branch_acc'] = br[0] / br[1] if br[1] else 0.0
    out['n_attr_fields'] = acc[1]
    out['n_transcripts_ref_tokens_pc'] = pe[1]
    for k in sorted(fam):
        v = fam[k]
        out['fam_%s_n' % k] = v['n']
        if v['a'][1]:
            out['fam_%s_attr_acc' % k] = v['a'][0] / v['a'][1]
        if v['p'][1]:
            out['fam_%s_pc_wer' % k] = v['p'][0] / v['p'][1]
    return out
