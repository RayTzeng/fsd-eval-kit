"""Reference loader and checker for metadata.audio_load (see summary/AUDIO_LOAD_SPEC.md).

Usage:
  python audio_load.py check FILE.jsonl.gz [FILE ...] [--sample N]
"""
import gzip
import json
import random
import sys

import numpy as np
import soundfile as sf

TOL = 1e-3
_dur_cache = {}


def _src(path):
    """Audio-packing resolver hook (2026-12-08). An absolute path (leading '/') is returned unchanged, so legacy rows behave
    exactly as before. A relative path is a release audio key, resolved by audio_store: FSD_AUDIO_ROOT (extracted folder)
    or FSD_AUDIO_PACKS (read in place from the tar shards). Returns a path or a fresh seekable file object."""
    if not isinstance(path, str) or path.startswith('/'):
        return path
    import audio_store
    return audio_store.open(path)


def file_duration(path):
    d = _dur_cache.get(path)
    if d is None:
        info = sf.info(_src(path))
        d = _dur_cache[path] = info.frames / info.samplerate
    return d


def _pieces(entry):
    return entry["concat"] if "concat" in entry else [entry]


def _read(path, start, end, sr, keep=False):
    info = sf.info(_src(path))
    a = int(round(start * info.samplerate))
    b = int(round(end * info.samplerate))
    x, fsr = sf.read(_src(path), start=a, stop=b, dtype="float32", always_2d=True)
    x = x.T if keep else x.mean(axis=1)  # keep -> (channels, samples)
    if fsr != sr:
        import librosa
        x = librosa.resample(x, orig_sr=fsr, target_sr=sr, axis=-1)
    return x


def load(entry, sr=16000):
    pieces = _pieces(entry)
    keep = any(p.get("channels") == "keep" for p in pieces) or entry.get("channels") == "keep"
    out = []
    for p in pieces:
        if "silence" not in p:
            out.append(_read(p["path"], p["start_time"], p["end_time"], sr, keep))
    nch = out[0].shape[0] if (keep and out) else None
    res = []
    for p in pieces:
        if "silence" in p:
            n = int(round(p["silence"] * sr))
            res.append(np.zeros((nch, n) if keep else n, dtype=np.float32))
        else:
            x = out.pop(0)
            g = p.get("gain_db")
            if g:
                x = x * np.float32(10 ** (float(g) / 20))
            res.append(x)
    if not res:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(res, axis=-1)


def check_entry(entry):
    errs = []
    total = 0.0
    for p in _pieces(entry):
        if "silence" in p:
            if not (isinstance(p["silence"], (int, float)) and p["silence"] >= 0):
                errs.append(f"bad silence {p}")
            else:
                total += p["silence"]
            continue
        for k in ("path", "start_time", "end_time"):
            if k not in p or p[k] is None:
                errs.append(f"missing {k}")
        if errs:
            return errs
        try:
            fd = file_duration(p["path"])
        except Exception as e:  # missing or unreadable file
            return [f"unreadable {p['path']}: {e}"]
        s, e = p["start_time"], p["end_time"]
        if not (0 - TOL <= s < e <= fd + TOL):
            errs.append(f"bounds {s}-{e} vs file {fd:.3f} ({p['path']})")
        total += e - s
    ld = entry.get("loaded_duration")
    if ld is None or abs(ld - total) > TOL * max(1, len(_pieces(entry))):
        errs.append(f"loaded_duration {ld} != {total:.3f}")
    return errs


def check_file(fn, sample=0):
    op = gzip.open if fn.endswith(".gz") else open
    n = bad = 0
    shown = 0
    rows = []
    with op(fn, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            n += 1
            al = (r.get("metadata") or {}).get("audio_load")
            errs = ["missing audio_load"] if not al else [m for e in al for m in check_entry(e)]
            if errs:
                bad += 1
                if shown < 5:
                    print(f"  row {n}: {errs[:3]}")
                    shown += 1
            elif sample:
                rows.append(al)
    for al in random.Random(0).sample(rows, min(sample, len(rows))):
        for e in al:
            x = load(e)
            nd = x.shape[-1]
            if abs(nd / 16000 - e["loaded_duration"]) > 0.01:
                bad += 1
                print(f"  decode length {nd/16000:.3f} != {e['loaded_duration']}")
    print(f"{fn}: rows {n}, bad {bad}, files {len(_dur_cache)}")
    return bad


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] != "check":
        sys.exit(__doc__)
    sample = 0
    if "--sample" in args:
        i = args.index("--sample")
        sample = int(args[i + 1])
        del args[i:i + 2]
    sys.exit(1 if sum(check_file(f, sample) for f in args[1:]) else 0)
