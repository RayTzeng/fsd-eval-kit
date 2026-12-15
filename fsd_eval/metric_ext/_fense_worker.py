"""Run FENSE in the fsd-eval-aac venv (called by metric_ext/fense.py; never imported by fsd-enrich).

    python -m fsd_eval.metric_ext._fense_worker in.json out.json sbert_name sbert_revision echecker threads [sections]
in.json = {"cands": [...], "mult_refs": [[...], ...]}
out.json = per-item lists {"sbert_sim", "fer", "fense", "sbert_sim_std", "fer_std", "fense_std", "err_prob"}, plus, with
the optional 7th argument "sections", {"fense_sectioned", "sbert_sim_sectioned", "section_coverage", "fer_sectioned"}
(the corpus value of each is their mean, as in aac-metrics / the original FENSE code). Always CPU: the scores are
deterministic for the pinned checkpoints.

Two variants are computed from the same two models (2026-11-25, issues round 2 follow-up):
  *_std  standard FENSE, exactly aac_metrics.functional.fense: SBERT reads the first 128 word pieces of a text
         (the model's max_seq_length) and the error checker the first 64 (including [CLS] / [SEP]).
  full   (the headline) full-length FENSE:
         - SBERT max_seq_length raised to 512 (the BERT position limit). A text over 510 word pieces (512 with
           [CLS] / [SEP]) is cut at sentence boundaries into chunks of at most 510 pieces (a sentence longer than
           that is cut at word boundaries); each chunk is embedded (L2-normalised), the chunk embeddings are
           averaged and re-normalised.
         - Error checker: a text whose preprocessed form (lower-cased, punctuation removed, as in FENSE) fits in
           62 word pieces (64 with [CLS] / [SEP]) is checked whole, as in standard FENSE. A longer text is split
           into sentences (after . ! ? followed by whitespace, and at line breaks); a sentence still over 62
           pieces is cut at word boundaries into windows of at most 62. Its error probability is the max over
           the pieces, so the penalty applies if any sentence is flagged (> 0.9).
         Both are identical to standard FENSE for texts under 128 (SBERT) / 64 (checker) word pieces.
  sectioned  (with "sections"; the JamendoQA MusicCaptioning headline) section-wise FENSE: the output and each
         reference are split into sections by the rules in fense_sections.py (headers, else a keyword lexicon, else
         the previous sentence's section; headers stripped). For each reference section, score = full-length SBERT
         cosine between the output's text for that section and the reference's, x 0.1 if the full-length error
         checker flags the output's section text (> 0.9); a reference section the output has no text for scores 0.
         Item value = mean over the reference's sections (then over references). sbert_sim_sectioned = the same
         without the penalty; section_coverage = share of reference sections the output has text for;
         fer_sectioned = share of the covered sections that are flagged (1 when none is covered). Output sections
         the reference lacks are ignored.
"""
import json
import re
import sys

from . import fense_sections as FS

SBERT_MAX = 512
ECHECK_MAX = 64
ERR_THR = 0.9
PENALTY = 0.9
_SENT = re.compile(r'(?<=[.!?…])\s+|\s*\n+\s*')


sentences = FS.sentences  # same splitter as the sectioning (after . ! ? and at line breaks)


def _windows(words, n_pieces, limit):
    """Greedy word-boundary windows whose word-piece counts sum to <= limit (a single word over the limit is
    its own window; the tokenizer then truncates it)."""
    out, cur, cur_n = [], [], 0
    for w, k in zip(words, n_pieces):
        if cur and cur_n + k > limit:
            out.append(cur)
            cur, cur_n = [], 0
        cur.append(w)
        cur_n += k
    if cur:
        out.append(cur)
    return out


def _count(tok, texts):
    if not texts:
        return []
    return [len(x) for x in tok(texts, add_special_tokens=False)['input_ids']]


def sbert_chunks(tok, text, limit):
    """-> list of strings, each at most `limit` word pieces; [text] when it fits."""
    if _count(tok, [text])[0] <= limit:
        return [text]
    sents = sentences(text)
    pieces = []
    for s, n in zip(sents, _count(tok, sents)):
        if n <= limit:
            pieces.append((s, n))
        else:
            ws = s.split()
            for win in _windows(ws, _count(tok, ws), limit):
                t = ' '.join(win)
                pieces.append((t, _count(tok, [t])[0]))
    return [' '.join(g) for g in _windows([p[0] for p in pieces], [p[1] for p in pieces], limit)]


def _prep(x):
    # FENSE's error-checker preprocessing (aac_metrics.functional.fer.__text_preprocess)
    return re.sub(r'[^\w\s]', '', x).lower()


def echeck_chunks(tok, text, limit):
    """-> list of raw strings to check; [text] when its preprocessed form fits."""
    if _count(tok, [_prep(text)])[0] <= limit:
        return [text]
    out = []
    for s in sentences(text):
        p = _prep(s)
        if not p.strip():
            continue  # a bullet or punctuation-only line: nothing for the checker to read
        ws = p.split()
        ns = _count(tok, ws)
        if sum(ns) <= limit and _count(tok, [p])[0] <= limit:
            out.append(s)
        else:
            out.extend(' '.join(w) for w in _windows(ws, ns, limit))
    return out or [text]


def main():
    inp, out, sbert_name, sbert_rev, echecker, threads = sys.argv[1:7]
    mode = sys.argv[7] if len(sys.argv) > 7 else 'plain'
    import numpy as np
    import torch
    torch.set_num_threads(int(threads))
    from sentence_transformers import SentenceTransformer
    from aac_metrics.functional.fense import fense
    from aac_metrics.functional.fer import _load_echecker_and_tokenizer
    sbert = SentenceTransformer(sbert_name, device='cpu', revision=sbert_rev)
    d = json.load(open(inp, encoding='utf-8'))
    cands, mrefs = d['cands'], d['mult_refs']

    # standard FENSE (SBERT max_seq_length as shipped = 128; checker max_len 64)
    assert sbert.max_seq_length == 128, sbert.max_seq_length
    _, std = fense(cands, mrefs, return_all_scores=True, sbert_model=sbert, echecker=echecker,
                   device='cpu', batch_size=32, error_threshold=ERR_THR, penalty=PENALTY)
    res = {k + '_std': [float(x) for x in std[k].tolist()] for k in ('sbert_sim', 'fer', 'fense')}

    # full-length FENSE
    sbert.max_seq_length = SBERT_MAX
    stok = sbert.tokenizer
    flat = [r for rs in mrefs for r in rs]
    texts = cands + flat

    def embed(ts):
        chunks, owner = [], []
        for i, t in enumerate(ts):
            for c in sbert_chunks(stok, t, SBERT_MAX - 2):
                chunks.append(c)
                owner.append(i)
        with torch.no_grad():
            e = sbert.encode(chunks, convert_to_tensor=True, normalize_embeddings=True, batch_size=32,
                             show_progress_bar=False)
        owner = torch.as_tensor(owner)
        out_e = torch.zeros(len(ts), e.shape[1])
        out_e.index_add_(0, owner, e.cpu())
        return torch.nn.functional.normalize(out_e, dim=1), len(chunks)

    def error_probs(ts):
        chunks, owner = [], []
        for i, t in enumerate(ts):
            for c in echeck_chunks(etok, t, ECHECK_MAX - 2):
                chunks.append(_prep(c))
                owner.append(i)
        probs = []
        with torch.no_grad():
            for b in range(0, len(chunks), 32):
                batch = etok(chunks[b:b + 32], truncation=True, padding='max_length', max_length=ECHECK_MAX)
                batch = {k: torch.as_tensor(batch[k], dtype=torch.long) for k in ('input_ids', 'attention_mask', 'token_type_ids')}
                probs.extend(ech(**batch).sigmoid()[:, 5].tolist())  # head 5 = "error" (aac_metrics fer._ERROR_NAMES)
        err = [0.0] * len(ts)
        for o, p in zip(owner, probs):
            err[o] = max(err[o], p)
        return err, len(chunks)

    emb, n_sb_chunks = embed(texts)
    ce, re_ = emb[:len(cands)], emb[len(cands):]
    sims, pos = [], 0
    for i, rs in enumerate(mrefs):
        sims.append(float((ce[i] @ re_[pos:pos + len(rs)].T).mean().item()))
        pos += len(rs)

    ech, etok = _load_echecker_and_tokenizer(echecker=echecker, device='cpu')
    err, n_ech_chunks = error_probs(cands)
    fer = [1.0 if p > ERR_THR else 0.0 for p in err]
    res['sbert_sim'] = sims
    res['fer'] = fer
    res['fense'] = [s * (1 - PENALTY * f) for s, f in zip(sims, fer)]
    res['err_prob'] = [float(p) for p in err]
    res['_chunks'] = dict(sbert=n_sb_chunks, sbert_texts=len(texts), echeck=n_ech_chunks, echeck_texts=len(cands))

    if mode == 'sections':
        hsec = [FS.section_texts(c) for c in cands]
        rsec = [[FS.section_texts(r) for r in rs] for rs in mrefs]
        uniq = sorted({t for d_ in hsec for t in d_.values()} | {t for rs in rsec for d_ in rs for t in d_.values()})
        idx = {t: i for i, t in enumerate(uniq)}
        semb, _ = embed(uniq) if uniq else (None, 0)
        htexts = sorted({t for d_ in hsec for t in d_.values()})
        hflag = dict(zip(htexts, [p > ERR_THR for p in error_probs(htexts)[0]])) if htexts else {}
        out_s = {k: [] for k in ('fense_sectioned', 'sbert_sim_sectioned', 'section_coverage', 'fer_sectioned')}
        for hs, rss in zip(hsec, rsec):
            per = []
            for rs in rss:
                sc, sm, cov, fl = [], [], 0, 0
                for sec, rt in rs.items():
                    ht = hs.get(sec)
                    if ht is None:
                        sc.append(0.0); sm.append(0.0)
                        continue
                    sim = float(semb[idx[ht]] @ semb[idx[rt]])
                    f = hflag[ht]
                    cov += 1; fl += f
                    sm.append(sim); sc.append(sim * (1 - PENALTY * f))
                k = max(len(rs), 1)
                per.append((sum(sc) / k, sum(sm) / k, cov / k, (fl / cov) if cov else 1.0))
            for j, key in enumerate(out_s):
                out_s[key].append(sum(p[j] for p in per) / len(per))
        res.update(out_s)
    json.dump(res, open(out, 'w', encoding='utf-8'))


if __name__ == '__main__':
    main()
