"""Golden fixtures for `rvc_core::faiss`: small synthetic RVC-style indexes built
with the real faiss, plus faiss's own search / reconstruct results.

Run with the RVC kit runtime (it has faiss and numpy), never modifies it:
    <kit>\\runtime\\python.exe -B tools/py/golden_faiss.py [out_dir]

Indexes are built the way RVC-Ultra's `train/train_index.py` does it:
`faiss.index_factory(dim, "IVF%d,Flat")`, train, add in batches of 8192,
`nprobe` set on the IVF, `faiss.write_index`. Everything is random data, no
voice data is involved. Per index `NAME` it writes
    NAME.index                the faiss file
    NAME.q.f32 / .D.f32 / .I.i64     96 queries (>= 20, faiss' BLAS path) and faiss' results
    NAME.qs.f32 / .Ds.f32 / .Is.i64  7 queries (< 20, faiss' sequential path)
    NAME.recon.f32            reconstruct_n(0, ntotal)   (not for IDMap)
and `manifest.txt` (name k) plus `weights.f32`, the NumPy weights of
`Pipeline.vc` computed from one result set.
"""
import os
import sys

import numpy as np
import faiss

K = 8
NQ_BIG = 96
SMALL_ROWS = [0, 1, 40, 41, 70, 71, 95]


def rvc_n_ivf(n):
    # train_index.py: n_ivf = max(1, min(int(16 * sqrt(n)), n // 39))
    return max(1, min(int(16 * np.sqrt(n)), n // 39))


def clustered(rng, n, dim, centers=12):
    c = rng.standard_normal((centers, dim)).astype(np.float32)
    lab = rng.integers(0, centers, n)
    return (c[lab] + 0.6 * rng.standard_normal((n, dim))).astype(np.float32)


def make_queries(rng, x, dim):
    """A third exact copies of stored vectors (distance 0), a third jittered
    copies, a third fresh draws from the same distribution."""
    third = NQ_BIG // 3
    exact = x[rng.choice(len(x), third, replace=len(x) < third)]
    jit = x[rng.choice(len(x), third, replace=len(x) < third)] + 0.3 * rng.standard_normal((third, dim)).astype(np.float32)
    fresh = clustered(rng, NQ_BIG - 2 * third, dim)
    q = np.concatenate([exact, jit, fresh]).astype(np.float32)
    # interleave so the small subset also mixes all three kinds
    order = np.arange(NQ_BIG).reshape(3, -1).T.reshape(-1)
    return np.ascontiguousarray(q[order])


def rvc_train(x, dim, nprobe, n_ivf=None):
    n_ivf = n_ivf or rvc_n_ivf(len(x))
    index = faiss.index_factory(dim, "IVF%d,Flat" % n_ivf)
    ivf = faiss.extract_index_ivf(index)
    ivf.nprobe = nprobe
    index.train(x)
    for s in range(0, len(x), 8192):
        index.add(x[s : s + 8192])
    return index


def dump(out, name, index, q, recon=True, k=K):
    path = os.path.join(out, name + ".index")
    faiss.write_index(index, path)
    index = faiss.read_index(path)  # what RVC does
    D, I = index.search(q, k)
    qs = np.ascontiguousarray(q[SMALL_ROWS])
    Ds, Is = index.search(qs, k)
    q.astype("<f4").tofile(os.path.join(out, name + ".q.f32"))
    D.astype("<f4").tofile(os.path.join(out, name + ".D.f32"))
    I.astype("<i8").tofile(os.path.join(out, name + ".I.i64"))
    qs.astype("<f4").tofile(os.path.join(out, name + ".qs.f32"))
    Ds.astype("<f4").tofile(os.path.join(out, name + ".Ds.f32"))
    Is.astype("<i8").tofile(os.path.join(out, name + ".Is.i64"))
    if recon:
        index.reconstruct_n(0, index.ntotal).astype("<f4").tofile(os.path.join(out, name + ".recon.f32"))
    print(name, type(index).__name__, "d", index.d, "ntotal", index.ntotal, "bytes", os.path.getsize(path),
          "minI", I.min(), "tiesD", int((np.diff(D, axis=1) == 0).sum()))
    return D


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "crates", "rvc-core", "tests", "fixtures", "faiss")
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    names = []
    rng = np.random.default_rng(20261211)

    # v2 voice: 768-dim, nprobe 1 (what RVC writes)
    x = clustered(rng, 300, 768)
    D = dump(out, "ivf_v2_768", rvc_train(x, 768, 1), make_queries(rng, x, 768))
    names.append("ivf_v2_768")
    # the Pipeline.vc weights from these scores: np.square(1 / score), row-normalised
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = np.square(1 / D)
        weight /= weight.sum(axis=1, keepdims=True)
    weight.astype("<f4").tofile(os.path.join(out, "weights.f32"))
    D.astype("<f4").tofile(os.path.join(out, "weights_scores.f32"))

    # v1 voice: 256-dim
    x = clustered(rng, 600, 256)
    dump(out, "ivf_v1_256", rvc_train(x, 256, 1), make_queries(rng, x, 256))
    names.append("ivf_v1_256")

    # nprobe > 1
    x = clustered(rng, 1200, 32)
    dump(out, "ivf_nprobe4_32", rvc_train(x, 32, 4), make_queries(rng, x, 32))
    names.append("ivf_nprobe4_32")

    # nprobe larger than nlist (faiss clamps), several empty lists after a short add
    x = clustered(rng, 400, 16)
    idx = faiss.index_factory(16, "IVF32,Flat")
    idx.train(x)
    idx.add(x[:9])  # <= nlist/2 non-empty lists: faiss writes the sparse ("sprs") list layout
    faiss.extract_index_ivf(idx).nprobe = 3
    dump(out, "ivf_sparse_16", idx, make_queries(rng, x[:9], 16))
    names.append("ivf_sparse_16")
    idx = faiss.index_factory(16, "IVF4,Flat")
    idx.train(x)
    idx.add(x[:60])
    faiss.extract_index_ivf(idx).nprobe = 10
    dump(out, "ivf_nprobe_gt_nlist_16", idx, make_queries(rng, x[:60], 16))
    names.append("ivf_nprobe_gt_nlist_16")

    # exact duplicates: tie-breaking
    base = clustered(rng, 100, 24)
    x = np.concatenate([base] * 5).astype(np.float32)  # groups of 5 equal vectors straddle k = 8
    dump(out, "ivf_ties_24", rvc_train(x, 24, 2, n_ivf=8), make_queries(rng, x, 24))
    names.append("ivf_ties_24")
    flat = faiss.IndexFlatL2(24)
    flat.add(x)
    dump(out, "flat_ties_24", flat, make_queries(rng, x, 24))
    names.append("flat_ties_24")

    # plain flat
    x = clustered(rng, 500, 64)
    flat = faiss.IndexFlatL2(64)
    flat.add(x)
    dump(out, "flat_64", flat, make_queries(rng, x, 64))
    names.append("flat_64")

    # wrapped: IndexIDMap with arbitrary int64 ids over Flat and over IVFFlat
    x = clustered(rng, 300, 32)
    ids = rng.permutation(10**6)[:300].astype("int64") + 5_000_000_000
    m = faiss.IndexIDMap(faiss.IndexFlatL2(32))
    m.add_with_ids(x, ids)
    dump(out, "idmap_flat_32", m, make_queries(rng, x, 32), recon=False)
    names.append("idmap_flat_32")
    sub = faiss.index_factory(32, "IVF7,Flat")
    sub.train(x)
    sub.nprobe = 2
    m = faiss.IndexIDMap(sub)
    m.add_with_ids(x, ids)
    dump(out, "idmap_ivf_32", m, make_queries(rng, x, 32), recon=False)
    names.append("idmap_ivf_32")

    # things that must be rejected with a clear error
    x = clustered(rng, 200, 32)
    pt = faiss.index_factory(32, "PCA16,Flat")
    pt.train(x)
    pt.add(x)
    faiss.write_index(pt, os.path.join(out, "unsupported_pretransform.index"))
    ip = faiss.IndexFlatIP(32)
    ip.add(x)
    faiss.write_index(ip, os.path.join(out, "unsupported_ip.index"))
    hn = faiss.IndexHNSWFlat(32, 8)
    hn.add(x)
    faiss.write_index(hn, os.path.join(out, "unsupported_hnsw.index"))

    with open(os.path.join(out, "manifest.txt"), "w") as f:
        for n in names:
            f.write("%s %d\n" % (n, K))
    print("faiss", faiss.__version__, "numpy", np.__version__, "->", out)
    tot = sum(os.path.getsize(os.path.join(out, n)) for n in os.listdir(out))
    print("total bytes", tot)


if __name__ == "__main__":
    main()
