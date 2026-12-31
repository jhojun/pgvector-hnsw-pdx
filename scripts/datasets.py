"""Checksummed public inputs. No study database or proprietary input required."""
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tarfile
import numpy as np

CACHE = Path(os.environ["PDX_CACHE"])
SMALL = ("sift", "glove", "fashion", "news", "mnist")
DATASETS = {
    "sift": ("sift-128-euclidean", "dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984"),
    "glove": ("glove-100-angular", "544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4"),
    "fashion": ("fashion-mnist-784-euclidean", "7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07"),
    "news": ("nytimes-256-angular", "6ad5d2cde6d6a6f21528d541901304ebfd40885d6ce6afae37bccbe278254a93"),
    "mnist": ("mnist-784-euclidean", "35ff29594d96d1c51691bdef900f6adc10e33bac099ac1f37330ed5fcf652336"),
}


def verify(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for piece in iter(lambda: src.read(2**20), b""):
            h.update(piece)
    if h.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA256 for {path}")


def fetch(url, dest, digest):
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https",
                        "-fsSL", "--retry", "3", url, "-o", str(tmp)], check=True)
        verify(tmp, digest)
        tmp.replace(dest)
    else:
        verify(dest, digest)


def bigann():
    url = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/"
    hashes = {Path(p).name: h for h, p in (x.split() for x in
              Path(__file__).with_name("bigann.sha256").read_text().splitlines())}
    base = CACHE / "base10m.u8bin"
    if not base.exists():
        # Download only the first 10M rows of the public 1B file.
        n = 1280000008
        tmp = CACHE / "base10m.part"
        slab = CACHE / "slab.part"
        head = CACHE / "slab.headers"
        with tmp.open("wb") as dst:
            for start in range(0, n, 32000000):
                end = min(n, start+32000000)-1
                subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https",
                    "-fsSL", "--retry", "3", "-r", f"{start}-{end}", "--max-filesize",
                    str(end-start+1), "-D", str(head), url+"bigann/base.1B.u8bin",
                    "-o", str(slab)], check=True)
                if (slab.stat().st_size != end-start+1 or
                        f"bytes {start}-{end}/128000000008" not in head.read_text().lower()):
                    raise ValueError("Server did not return the expected byte range")
                raw = slab.read_bytes()
                if start == 0:
                    assert struct.unpack("<ii", raw[:8]) == (1000000000,128)
                    raw = struct.pack("<ii",10000000,128) + raw[8:]
                dst.write(raw)
        verify(tmp, hashes[base.name])
        tmp.replace(base)
        slab.unlink()
        head.unlink()
    else:
        verify(base, hashes[base.name])
    query, truth = CACHE / "query.u8bin", CACHE / "gt.bin"
    fetch(url+"bigann/query.public.10K.u8bin", query, hashes[query.name])
    if not truth.exists():
        archive = CACHE / "gt.tgz"
        fetch(url+"GT_10M_v2.tgz", archive, hashes[archive.name])
        with tarfile.open(archive) as tar:
            match, = [m for m in tar if m.isfile() and 'bigann' in m.name.lower() and m.size==8000008]
            tmp = CACHE / "gt.part"
            tmp.write_bytes(tar.extractfile(match).read())
            verify(tmp, hashes[truth.name])
            tmp.replace(truth)
    verify(truth, hashes[truth.name])
    x = np.memmap(base, mode='r', dtype='u1', offset=8, shape=(10000000,128))
    q = np.fromfile(query, 'u1', offset=8).reshape(10000,128).astype('f4')
    gt = np.fromfile(truth, '<i4', offset=8, count=1000000).reshape(10000,100)[:,:10]
    return x, q, gt


def load(k):
    if k == 'big':
        return bigann()
    if k == 'demo':
        rng = np.random.default_rng(20261226)
        x = rng.integers(0, 256, (4096,128), dtype='u1')
        q = rng.integers(0, 256, (3200,128), dtype='u1').astype('f4')
        return x, q, None
    import h5py
    name, digest = DATASETS[k]
    path = CACHE / (name + '.hdf5')
    fetch("https://ann-benchmarks.com/"+path.name, path, digest)
    with h5py.File(path) as f:
        order = np.arange(10000)
        if k in ('sift', 'glove', 'fashion'):
            seed = 20261219 if k=='sift' else 20261222
            order = np.random.default_rng(seed).permutation(10000)
        x = f['train'][:].astype('f4')
        q = f['test'][:][order].astype('f4')
        gt = f['neighbors'][:][order,:10].astype('i4')
    if k in ('glove','news'):
        for arr in (x,q):
            norm = np.linalg.norm(arr, axis=1)
            arr /= np.where(norm>0,norm,1)[:,None]
    assert len(q)==10000 and q.shape[1]==x.shape[1]
    assert np.isfinite(x).all() and np.isfinite(q).all()
    return x,q,gt
