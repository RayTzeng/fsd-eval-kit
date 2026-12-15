"""Generic inference loop for one model lane.

    python models/harness/run.py --adapter models/adapters/qwen.py --model Qwen2.5-Omni-7B --variant main --pass 1 \
                  --gpu 4 [--shard 0 --nshards 1] [--keys K1,K2] [--limit N] [--out $FSD_RUNS_DIR]

An adapter module defines:
    NAME, VARIANTS (dict variant -> description)
    load(device, variant) -> model state
    generate(state, item, audios, variant, seed) -> dict(text=..., raw=..., meta={...})   # audios: list of 16 kHz mono arrays
Optional: SR (sample rate, default 16000), MONO (default True).

Writes <out>/<model>/<variant>/pass<P>/preds_<shard>.jsonl, one record per item (common.record), resumable: on restart,
items already answered without error are skipped, except tagged multi-audio items answered before SEG_VERSION 2, which
are redone (readers keep the LAST record per eval_id). Items run shortest audio first within a unit round-robin, so every
unit gets coverage early.
"""
import argparse
import importlib.util
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def load_adapter(path):
    spec = importlib.util.spec_from_file_location('adapter', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def order(items):
    """Round-robin over units (each unit's items in md5 order), so a partial run still covers every unit."""
    by = {}
    for it in items:
        by.setdefault(it['key'], []).append(it)
    out, i = [], 0
    while any(by.values()):
        for k in sorted(by):
            if by[k]:
                out.append(by[k].pop(0))
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--variant', default='main')
    ap.add_argument('--pass', dest='pass_no', type=int, default=1)
    ap.add_argument('--gpu', required=True, help='GPU index on this host, a comma list for multi-GPU models '
                                                  '(e.g. "0,1"), or "cpu"')
    ap.add_argument('--share-min-free', type=int, default=0,
                    help='round 2 (user-approved sharing): instead of requiring idle GPUs, require at least this '
                         'many MiB free on each GPU')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--keys')
    ap.add_argument('--only-multi', action='store_true', help='only items with 2+ audio slots (variant runs)')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--redo-ids', help='file of eval_ids to answer again even if done (e.g. items whose question '
                                       'was fixed); the new record supersedes (readers keep the LAST record)')
    ap.add_argument('--out', default=common.config.RUNS_DIR, help='runs folder (default $FSD_RUNS_DIR or <kit>/runs)')
    ap.add_argument('--no-gpu-check', action='store_true', help='skip the idle check (only for a GPU this lane already holds)')
    a = ap.parse_args()

    ad = load_adapter(a.adapter)
    if a.gpu != 'cpu' and not a.no_gpu_check:
        for g in a.gpu.split(','):
            if a.share_min_free:
                if common.gpu_free_mib(g) < a.share_min_free:
                    sys.exit('GPU %s has under %d MiB free; refusing to start.' % (g, a.share_min_free))
            elif not common.gpu_idle(g):
                sys.exit('GPU %s is not idle; refusing to start (never share a busy GPU).' % g)
    keys = set(a.keys.split(',')) if a.keys else None
    items = [it for it in common.manifest(a.pass_no, keys)
             if int(common.md5(it['eval_id'])[:8], 16) % a.nshards == a.shard
             and (not a.only_multi or len(it['audio']) > 1)]
    redo = {it['eval_id'] for it in items if len(it['audio']) > 1 and common.TAG.search(it['question'])}
    w = common.Writer('%s/%s/%s/pass%d/preds_%d.jsonl' % (a.out, a.model, a.variant, a.pass_no, a.shard), redo)
    # done = answered in ANY shard file of this pass dir, so the shard count can change between restarts (e.g. a lane
    # gains a GPU mid-pass) without redoing items another shard already answered
    import glob
    done = set()
    for f in glob.glob(os.path.join(os.path.dirname(w.path), 'preds_*.jsonl')):
        done |= common.Writer(f, redo).done()
    if a.redo_ids:
        redo_ids = {l.strip() for l in open(a.redo_ids) if l.strip()}
        items = [it for it in items if it['eval_id'] in redo_ids]
        done = set()
    todo = order([it for it in items if it['eval_id'] not in done])
    if a.limit:
        todo = todo[:a.limit]
    print('%s/%s pass %d shard %d/%d: %d items, %d done, %d to run' % (a.model, a.variant, a.pass_no, a.shard,
          a.nshards, len(items), len(done), len(todo)), flush=True)
    device = 'cpu' if a.gpu == 'cpu' else 'cuda:0'
    if a.gpu != 'cpu':
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(a.gpu))
    state = ad.load(device, a.variant)
    sr, mono = getattr(ad, 'SR', common.SR), getattr(ad, 'MONO', True)
    t_start, n = time.time(), 0
    for it in todo:
        t0 = time.time()
        try:
            auds = common.load_audios(it, sr=sr, mono=mono)
            out = ad.generate(state, it, auds, a.variant, common.item_seed(it['eval_id']))
            rec = common.record(it, a.model, a.variant, out['text'], raw=out.get('raw'), t=round(time.time() - t0, 3),
                                **(out.get('meta') or {}))
        except Exception as e:  # noqa: BLE001 - one bad item must not stop the lane; it is retried on restart
            rec = common.record(it, a.model, a.variant, None, error='%s: %s' % (type(e).__name__, e),
                                t=round(time.time() - t0, 3), trace=traceback.format_exc()[-2000:])
            if 'out of memory' in str(e).lower():
                import torch
                torch.cuda.empty_cache()
        w.write(rec)
        n += 1
        if n % 50 == 0:
            el = time.time() - t_start
            print('%d/%d  %.2f s/item  eta %.1f h' % (n, len(todo), el / n, el / n * (len(todo) - n) / 3600), flush=True)
    print('finished %d items in %.1f h' % (n, (time.time() - t_start) / 3600), flush=True)


if __name__ == '__main__':
    main()
