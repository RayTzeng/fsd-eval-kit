"""Audio store: resolve FullSpectrum release audio keys to readable audio (shipped with the packed release).

A key is a relative path such as `raw/AMI/wav_segments/sdm/x.flac` (no leading '/'). Two ways to make keys readable:

  (a) extracted mode: untar every shard into ONE folder and set FSD_AUDIO_ROOT to it; a key is then the file
      FSD_AUDIO_ROOT/<key>.
  (b) in-place mode: set FSD_AUDIO_PACKS to the release folder (the one holding <Pack>/<Pack>__test.index.jsonl.gz and the
      shards). A key is read straight out of its tar shard through the index (byte offset + size), with no extraction.

If both are set, extracted mode is tried first. Absolute paths are never handled here (callers keep their legacy behaviour).

API
  open(key)        -> a str path (extracted) or a fresh seekable read-only file object over the tar member (in-place);
                      both are accepted by soundfile.info / soundfile.read (crops seek inside the member).
  local_path(key)  -> a real file path (extracted file, or a temporary copy of the member for tools such as ffmpeg).
  read_bytes(key)  -> the member bytes.
  entry(key)       -> the index row (in-place mode).
Thread-safe: members are read with os.pread on one shared descriptor per shard.
"""
import glob
import gzip
import io
import json
import os
import tempfile
import threading

_LOCK = threading.Lock()
_STATE = {}


class _Window(io.RawIOBase):
    """Read-only seekable view of bytes [offset, offset+size) of a file descriptor."""

    def __init__(self, fd, offset, size, name=''):
        super().__init__()
        self._fd, self._off, self._size, self._pos, self.name = fd, offset, size, 0, name

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, pos, whence=0):
        if whence == 0:
            self._pos = pos
        elif whence == 1:
            self._pos += pos
        else:
            self._pos = self._size + pos
        if self._pos < 0:
            raise ValueError('negative seek position')
        return self._pos

    def readinto(self, b):
        n = max(0, min(len(b), self._size - self._pos))
        if n == 0:
            return 0
        data = os.pread(self._fd, n, self._off + self._pos)
        m = len(data)
        b[:m] = data
        self._pos += m
        return m

    def read(self, n=-1):
        if n is None or n < 0:
            n = self._size - self._pos
        n = max(0, min(n, self._size - self._pos))
        if n == 0:
            return b''
        data = os.pread(self._fd, n, self._off + self._pos)
        self._pos += len(data)
        return data


def _packs_root():
    return os.environ.get('FSD_AUDIO_PACKS') or None


def _extract_root():
    return os.environ.get('FSD_AUDIO_ROOT') or None


def _index():
    root = _packs_root()
    st = _STATE.get('index')
    if st is not None and st[0] == root:
        return st[1]
    with _LOCK:
        st = _STATE.get('index')
        if st is not None and st[0] == root:
            return st[1]
        idx = {}
        if root:
            for f in sorted(glob.glob(os.path.join(root, '*', '*.index.jsonl.gz'))):
                d = os.path.dirname(f)
                with gzip.open(f, 'rt', encoding='utf-8') as fh:
                    for line in fh:
                        r = json.loads(line)
                        idx[r['key']] = (os.path.join(d, r['shard']), r['offset'], r['size'], r)
        _STATE['index'] = (root, idx)
        return idx


def _fd(shard):
    fds = _STATE.setdefault('fds', {})
    fd = fds.get(shard)
    if fd is None:
        with _LOCK:
            fd = fds.get(shard)
            if fd is None:
                fd = fds[shard] = os.open(shard, os.O_RDONLY)
    return fd


def is_key(path):
    return isinstance(path, str) and not path.startswith('/')


def entry(key):
    e = _index().get(key)
    return e[3] if e else None


def open(key):  # noqa: A001 - module-level API name
    er = _extract_root()
    if er:
        p = os.path.join(er, key)
        if os.path.exists(p):
            return p
    e = _index().get(key)
    if e is None:
        raise FileNotFoundError('audio key not found (FSD_AUDIO_ROOT=%r, FSD_AUDIO_PACKS=%r): %s' % (er, _packs_root(), key))
    shard, off, size, _ = e
    return io.BufferedReader(_Window(_fd(shard), off, size, name=key), buffer_size=1 << 16)


def read_bytes(key):
    src = open(key)
    if isinstance(src, str):
        with io.open(src, 'rb') as f:
            return f.read()
    return src.read()


def local_path(key, tmpdir=None):
    """A real file for tools that need a path (ffmpeg). In in-place mode the member is copied to a temporary file that the
    caller should delete when done."""
    src = open(key)
    if isinstance(src, str):
        return src
    suffix = os.path.splitext(key)[1]
    fd, tmp = tempfile.mkstemp(suffix=suffix, dir=tmpdir)
    with os.fdopen(fd, 'wb') as out:
        while True:
            b = src.read(1 << 20)
            if not b:
                break
            out.write(b)
    return tmp
