//! Retrieval: reading a voice's faiss `.index` file and searching it in pure
//! Rust, plus the weights that turn the neighbours into a mix (`Pipeline.vc` in
//! `infer/vc/pipeline.py`):
//!
//! ```python
//! index = faiss.read_index(file_index)                       # FaissIndex::read
//! index_vectors = index.reconstruct_n(0, index.ntotal)       # FaissIndex::reconstruct_all
//! score, ix = index.search(npy, k=8)                         # FaissIndex::search
//! weight = np.square(1 / score)                              # inverse_square_weights
//! weight /= weight.sum(axis=1, keepdims=True)
//! npy = np.sum(index_vectors[ix] * np.expand_dims(weight, axis=2), axis=1)   # crate::index::weighted_mix
//! feats = npy * index_rate + (1 - index_rate) * feats
//! ```
//!
//! # Supported files
//!
//! What RVC's `train_index.py` writes: `IndexIVFFlat` (`"IwFl"`) with an
//! `IndexFlatL2` coarse quantizer, metric L2, dimension 768 (v2) or 256 (v1),
//! `nprobe` stored in the file (RVC sets 1). Also a plain `IndexFlatL2`
//! (`"IxF2"`, also `"IxFl"`) and either of them inside `IndexIDMap`/`IndexIDMap2`
//! (`"IxMp"`/`"IxM2"`: labels are mapped through the id table, like faiss does).
//! Anything else (`IndexPreTransform`, HNSW, PQ, inner product, on-disk lists...)
//! is rejected with an error naming what was found.
//!
//! # File layout (little-endian; `faiss/impl/index_read.cpp`, `index_write.cpp`)
//!
//! ```text
//! index        := fourcc header body
//! header       := d:i32  ntotal:i64  (1<<20):i64  (1<<20):i64  is_trained:u8  metric:i32  [metric_arg:f32 if metric > 1]
//! "IxF2" body  := n:u64  f32[n]                      (n = ntotal * d floats)
//! "IwFl" body  := nlist:u64  nprobe:u64  quantizer:index  direct_map  invlists
//! direct_map   := type:u8  array:(n:u64, i64[n])  [hashtable:(n:u64, i64[n]) if type == 2]
//! invlists     := "ilar"  nlist:u64  code_size:u64  ("full" sizes:(n:u64, u64[nlist]) | "sprs" pairs:(n:u64, (list,size):u64[n/2]))
//!                 then, for every list with size > 0 in list order:  codes:u8[size * code_size]  ids:i64[size]
//! "IxMp" body  := sub:index  id_map:(n:u64, i64[n])
//! ```
//! `code_size` of an IVFFlat is `4 * d` (the vectors are stored as raw f32).
//!
//! # Search semantics (what is copied from faiss)
//!
//! `search` returns squared-L2 distances (`f32`) and ids (`i64`), row by row,
//! ascending by distance. Rows with fewer than `k` candidates (a small list with
//! `nprobe` 1 is common in RVC) are padded with id `-1` and distance
//! `f32::MAX` (faiss' `CMax::neutral()`, 3.4028235e38; **not** infinity).
//!
//! * IVFFlat: the `min(nprobe, nlist)` nearest centroids (an exhaustive flat L2
//!   search of the quantizer), then an exhaustive scan of those lists in
//!   probe order, list order. Distances inside lists are the direct
//!   `sum((q-v)^2)`.
//! * The coarse search uses faiss' two numerical paths: with at least 20 queries
//!   (`distance_compute_blas_threshold`) `|q|^2 + |c|^2 - 2 q.c` clamped at 0,
//!   with fewer, the direct difference form. Same for a plain flat index.
//! * Top-k selection is a port of faiss' binary max-heap (`heap_replace_top`,
//!   `heap_pop`, `heap_reorder` with `CMax`), whose order is `(distance, id)`
//!   lexicographic (`CMax::cmp2`): a candidate enters if it is smaller than the
//!   current k-th best by that order. So the result is the `k` smallest by
//!   `(distance, id)`, and exact ties come out ascending by id. (Verified
//!   against faiss 1.14.3 on duplicated vectors; the older faiss that compared
//!   distances only kept whichever tie it scanned first, which for lists filled
//!   by `add` is the same thing.)
//! * Sums use 8 f32 lanes combined like faiss' AVX2 `fvec_L2sqr`, without FMA.
//!   faiss may use other lane widths or FMA on other CPUs, so distances agree to
//!   a few ulps, not always bit for bit; ids differ only where two distances
//!   are that close.
//!
//! Queries are split over `std::thread`s; results do not depend on the thread count.

use std::{fs, io::{BufReader, Read}, path::Path};

use anyhow::{Context, Result, bail, ensure};

/// Distance metric of an index. Only L2 is supported (RVC indexes are L2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    L2,
}

/// An index loaded from a faiss file. See the module docs for what is supported.
#[derive(Clone, Debug)]
pub struct FaissIndex {
    dim: usize,
    ntotal: usize,
    body: Body,
    /// `IndexIDMap` label table: the label of sub-index id `i` is `id_map[i]`.
    id_map: Option<Vec<i64>>,
}

#[derive(Clone, Debug)]
enum Body {
    Flat(Vec<f32>),
    Ivf(Ivf),
}

#[derive(Clone, Debug)]
struct Ivf {
    nlist: usize,
    nprobe: usize,
    centroids: Vec<f32>,
    centroid_norms: Vec<f32>,
    /// List `i` owns `ids[offsets[i]..offsets[i + 1]]` and the matching rows of `vectors`.
    offsets: Vec<usize>,
    ids: Vec<i64>,
    vectors: Vec<f32>,
}

impl FaissIndex {
    /// `faiss.read_index(path)`.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = fs::File::open(path).with_context(|| format!("reading faiss index {}", path.display()))?;
        let len = usize::try_from(file.metadata()?.len())?;
        let mut input = BufReader::with_capacity(512 * 1024, file);
        read_index(&mut Reader::new(&mut input, len)).with_context(|| format!("parsing faiss index {}", path.display()))
    }

    /// Parse the contents of a faiss index file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut input = bytes;
        read_index(&mut Reader::new(&mut input, bytes.len()))
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of stored vectors (`index.ntotal`).
    pub fn ntotal(&self) -> usize {
        self.ntotal
    }

    pub fn metric(&self) -> Metric {
        Metric::L2
    }

    /// Number of inverted lists, `None` for a flat index.
    pub fn nlist(&self) -> Option<usize> {
        self.ivf().map(|ivf| ivf.nlist)
    }

    /// Lists probed per query (as stored in the file), `None` for a flat index.
    pub fn nprobe(&self) -> Option<usize> {
        self.ivf().map(|ivf| ivf.nprobe)
    }

    /// `faiss.extract_index_ivf(index).nprobe = nprobe`; ignored for a flat index.
    pub fn set_nprobe(&mut self, nprobe: usize) {
        if let Body::Ivf(ivf) = &mut self.body {
            ivf.nprobe = nprobe;
        }
    }

    /// Row-major `nlist x dim` coarse centroids, `None` for a flat index.
    pub fn centroids(&self) -> Option<&[f32]> {
        self.ivf().map(|ivf| ivf.centroids.as_slice())
    }

    /// Ids stored in list `list` (`None` for a flat index or an out-of-range list).
    pub fn list_ids(&self, list: usize) -> Option<&[i64]> {
        let ivf = self.ivf().filter(|ivf| list < ivf.nlist)?;
        Some(&ivf.ids[ivf.offsets[list]..ivf.offsets[list + 1]])
    }

    /// Row-major vectors of list `list`, in the order of [`Self::list_ids`].
    pub fn list_vectors(&self, list: usize) -> Option<&[f32]> {
        let ivf = self.ivf().filter(|ivf| list < ivf.nlist)?;
        Some(&ivf.vectors[ivf.offsets[list] * self.dim..ivf.offsets[list + 1] * self.dim])
    }

    fn ivf(&self) -> Option<&Ivf> {
        match &self.body {
            Body::Ivf(ivf) => Some(ivf),
            Body::Flat(_) => None,
        }
    }

    /// `index.reconstruct_n(0, index.ntotal)`: the stored vectors, row-major,
    /// row `i` being the vector with id `i`. For an IVF index the ids must be
    /// exactly `0..ntotal` (they are when the index was built with `add`);
    /// anything else is an error where faiss would return uninitialised rows.
    /// Inside an `IndexIDMap` this is the sub-index's order, ignoring labels.
    pub fn reconstruct_all(&self) -> Result<Vec<f32>> {
        let rows = self.row_positions()?;
        let vectors = self.stored_vectors();
        if rows.is_empty() {
            return Ok(vectors.to_vec());
        }
        let mut out = Vec::with_capacity(vectors.len());
        for row in rows {
            out.extend_from_slice(&vectors[row * self.dim..(row + 1) * self.dim]);
        }
        Ok(out)
    }

    /// Offsets into stored_vectors in reconstruct_n order, empty for a flat index.
    /// An IVF file must have exactly one occurrence of every logical id.
    pub fn row_positions(&self) -> Result<Vec<usize>> {
        let Some(ivf) = self.ivf() else { return Ok(Vec::new()) };
        let mut rows = vec![usize::MAX; self.ntotal];
        for (pos, &id) in ivf.ids.iter().enumerate() {
            let slot = usize::try_from(id).ok().and_then(|i| rows.get_mut(i))
                .with_context(|| format!("id {id} outside 0..{}: reconstruct_n is not defined", self.ntotal))?;
            ensure!(*slot == usize::MAX, "id {id} appears twice: reconstruct_n is not defined");
            *slot = pos;
        }
        Ok(rows)
    }

    /// The same memory used by search, in physical (list) order.
    pub fn stored_vectors(&self) -> &[f32] {
        match &self.body {
            Body::Flat(v) => v,
            Body::Ivf(ivf) => &ivf.vectors,
        }
    }

    /// `index.search(queries, k)` for row-major `nq x dim` queries. Returns
    /// `(distances, ids)`, both `nq * k` long. See the module docs for the
    /// padding (`f32::MAX`, `-1`) and tie-breaking.
    pub fn search(&self, queries: &[f32], k: usize) -> Result<(Vec<f32>, Vec<i64>)> {
        ensure!(k > 0, "k must be positive");
        ensure!(
            queries.len() % self.dim == 0,
            "query buffer of {} values is not a multiple of the index dimension {}",
            queries.len(),
            self.dim
        );
        let nq = queries.len() / self.dim;
        let mut dists = vec![NEUTRAL; nq * k];
        let mut ids = vec![-1i64; nq * k];
        if nq == 0 {
            return Ok((dists, ids));
        }
        // faiss picks its distance kernel from the size of the whole batch.
        let use_norms = nq >= BLAS_THRESHOLD;
        let flat_norms = match &self.body {
            Body::Flat(xb) if use_norms => norms(xb, self.dim),
            _ => Vec::new(),
        };
        let threads = crate::par::threads().min(nq.div_ceil(MIN_QUERIES_PER_THREAD));
        let chunk = nq.div_ceil(threads.max(1));
        let run = |q: &[f32], d: &mut [f32], i: &mut [i64]| match &self.body {
            Body::Flat(xb) => {
                let db_norms = use_norms.then_some(flat_norms.as_slice());
                scan_flat(xb, db_norms, self.dim, q, k, d, i);
                reorder_rows(d, i, k);
            }
            Body::Ivf(ivf) => search_ivf(ivf, self.dim, use_norms, q, k, d, i),
        };
        if threads <= 1 {
            run(queries, &mut dists, &mut ids);
        } else {
            let run = &run;
            let parts = queries.chunks(chunk * self.dim).zip(dists.chunks_mut(chunk * k)).zip(ids.chunks_mut(chunk * k));
            crate::par::run_all(parts.map(|((q, d), i)| Box::new(move || run(q, d, i)) as Box<dyn FnOnce() + Send + '_>).collect());
        }
        if let Some(map) = &self.id_map {
            for id in &mut ids {
                if *id >= 0 {
                    *id = usize::try_from(*id).ok().and_then(|i| map.get(i)).copied().unwrap_or(-1);
                }
            }
        }
        Ok((dists, ids))
    }
}

/// `weight = np.square(1 / score); weight /= weight.sum(axis=1, keepdims=True)`
/// on `nq x k` float32 scores, with NumPy's float32 arithmetic and its pairwise
/// row sum (so the result is bit-identical to RVC's). Returns `None` if `k` is
/// zero or `scores` is not a whole number of rows.
///
/// Edge cases follow NumPy, they are not repaired: a score of 0 (the query is
/// a stored vector) gives `1/0 = inf`, `inf^2 = inf`, a row sum of `inf` and so
/// `inf/inf = NaN` for that entry and `0` for the others; a padding score of
/// `f32::MAX` gives `1/s^2` underflowing to `0`; a row of all `f32::MAX`
/// scores sums to `0` and yields `0/0 = NaN`. [`crate::index::weighted_mix`]
/// then lets the NaN through, as RVC-Ultra's NumPy fallback does.
pub fn inverse_square_weights(scores: &[f32], k: usize) -> Option<Vec<f32>> {
    if k == 0 || scores.len() % k != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(scores.len());
    for row in scores.chunks_exact(k) {
        let start = out.len();
        out.extend(row.iter().map(|&s| {
            let r = 1.0f32 / s;
            r * r
        }));
        // the reduction starts from the identity 0 and adds the pairwise sum of the row
        let sum = 0.0f32 + numpy_pairwise_sum(&out[start..]);
        for w in &mut out[start..] {
            *w /= sum;
        }
    }
    Some(out)
}

/// `numpy.add.reduce` over a contiguous float32 row: `FLOAT_pairwise_sum`
/// of `numpy/core/src/umath/loops_utils.h.src`.
fn numpy_pairwise_sum(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        a.iter().fold(0.0, |acc, &x| acc + x)
    } else if n <= 128 {
        let mut r = [0.0f32; 8];
        r.copy_from_slice(&a[..8]);
        let body = n - n % 8;
        for chunk in a[8..body].chunks_exact(8) {
            for (acc, &x) in r.iter_mut().zip(chunk) {
                *acc += x;
            }
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &x in &a[body..] {
            res += x;
        }
        res
    } else {
        let mut half = n / 2;
        half -= half % 8;
        numpy_pairwise_sum(&a[..half]) + numpy_pairwise_sum(&a[half..])
    }
}

// ---------------------------------------------------------------------------
// Search internals.

/// faiss' `distance_compute_blas_threshold`.
const BLAS_THRESHOLD: usize = 20;
const MIN_QUERIES_PER_THREAD: usize = 8;
/// `CMax<float, int64_t>::neutral()`: the value of an empty heap slot.
const NEUTRAL: f32 = f32::MAX;
/// Database bytes scanned per pass over a thread's queries (keeps them in cache).
const BLOCK_BYTES: usize = 256 * 1024;

/// `sum((a-b)^2)` with 8 lanes combined like faiss' AVX2 `fvec_L2sqr`.
fn l2sqr(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ac, bc) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ar, br) = (ac.remainder(), bc.remainder());
    for (x, y) in ac.zip(bc) {
        for i in 0..8 {
            let t = x[i] - y[i];
            acc[i] += t * t;
        }
    }
    let mut sum = hsum(acc);
    for (x, y) in ar.iter().zip(br) {
        let t = x - y;
        sum += t * t;
    }
    sum
}

/// `sum(a*b)`, same lane layout.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ac, bc) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ar, br) = (ac.remainder(), bc.remainder());
    for (x, y) in ac.zip(bc) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut sum = hsum(acc);
    for (x, y) in ar.iter().zip(br) {
        sum += x * y;
    }
    sum
}

fn hsum(acc: [f32; 8]) -> f32 {
    let s = [acc[0] + acc[4], acc[1] + acc[5], acc[2] + acc[6], acc[3] + acc[7]];
    (s[0] + s[1]) + (s[2] + s[3])
}

/// [`dot`] (or [`l2sqr`] with `l2`) of `q` with four rows at once: the same lanes, the same
/// order of additions and no fused multiply-add, so each result is bit-identical to the one-row
/// function; four independent sums keep the adder busy where one sum waits on itself.
fn four(q: &[f32], rows: [&[f32]; 4], l2: bool) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if q.len() % 8 == 0 && simd::available() {
        // SAFETY: the CPU has AVX (checked above); lengths are checked inside.
        return unsafe { simd::four(q, rows, l2) };
    }
    rows.map(|r| if l2 { l2sqr(q, r) } else { dot(q, r) })
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;

    pub fn available() -> bool {
        std::is_x86_feature_detected!("avx")
    }

    #[target_feature(enable = "avx")]
    pub unsafe fn four(q: &[f32], rows: [&[f32]; 4], l2: bool) -> [f32; 4] {
        let n = q.len();
        assert!(n % 8 == 0 && rows.iter().all(|r| r.len() == n));
        let mut acc = [_mm256_setzero_ps(); 4];
        for k in (0..n).step_by(8) {
            // SAFETY: k + 8 <= n for q and every row
            let qv = unsafe { _mm256_loadu_ps(q.as_ptr().add(k)) };
            for (a, r) in acc.iter_mut().zip(&rows) {
                let rv = unsafe { _mm256_loadu_ps(r.as_ptr().add(k)) };
                let term = if l2 {
                    let t = _mm256_sub_ps(qv, rv);
                    _mm256_mul_ps(t, t)
                } else {
                    _mm256_mul_ps(qv, rv)
                };
                *a = _mm256_add_ps(*a, term);
            }
        }
        // hsum: s = lanes 0-3 + lanes 4-7, then (s0 + s1) + (s2 + s3)
        acc.map(|a| {
            let s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let h = _mm_hadd_ps(s, s);
            _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps::<0b01>(h, h)))
        })
    }
}

fn norms(rows: &[f32], dim: usize) -> Vec<f32> {
    rows.chunks_exact(dim).map(|r| dot(r, r)).collect()
}

/// Which child of node `i` (1-based) is the larger one, as faiss decides it.
fn larger_child(vals: &[f32], ids: &[i64], i1: usize, k: usize) -> usize {
    let i2 = i1 + 1;
    if i2 == k + 1 || cmax_cmp2(vals[i1 - 1], vals[i2 - 1], ids[i1 - 1], ids[i2 - 1]) { i1 } else { i2 }
}

/// faiss `heap_replace_top<CMax>`: drop the maximum, insert `(val, id)`.
fn heap_replace_top(vals: &mut [f32], ids: &mut [i64], val: f32, id: i64) {
    sift_down(vals, ids, vals.len(), val, id);
}

/// faiss `heap_pop<CMax>` on the first `k` slots: remove the maximum.
fn heap_pop(vals: &mut [f32], ids: &mut [i64], k: usize) {
    let (val, id) = (vals[k - 1], ids[k - 1]);
    sift_down(vals, ids, k, val, id);
}

/// Put `(val, id)` at the root of the `k`-slot heap and let it sink (1-based nodes, as in faiss).
fn sift_down(vals: &mut [f32], ids: &mut [i64], k: usize, val: f32, id: i64) {
    let mut i = 1;
    loop {
        let i1 = i << 1;
        if i1 > k {
            break;
        }
        let child = larger_child(vals, ids, i1, k);
        if cmax_cmp2(val, vals[child - 1], id, ids[child - 1]) {
            break;
        }
        vals[i - 1] = vals[child - 1];
        ids[i - 1] = ids[child - 1];
        i = child;
    }
    vals[i - 1] = val;
    ids[i - 1] = id;
}

/// `CMax::cmp2`: is the first `(value, id)` pair the greater one.
fn cmax_cmp2(v1: f32, v2: f32, i1: i64, i2: i64) -> bool {
    v1 > v2 || (v1 == v2 && i1 > i2)
}

/// faiss `heap_reorder<CMax>`: turn a heap into a list ascending by distance,
/// invalid (`-1`) slots dropped and the tail padded with `(NEUTRAL, -1)`.
fn heap_reorder(vals: &mut [f32], ids: &mut [i64]) {
    let k = vals.len();
    let mut valid = 0;
    for i in 0..k {
        let (val, id) = (vals[0], ids[0]);
        heap_pop(vals, ids, k - i);
        if id < 0 {
            continue;
        }
        vals[k - valid - 1] = val;
        ids[k - valid - 1] = id;
        valid += 1;
    }
    vals.copy_within(k - valid.., 0);
    ids.copy_within(k - valid.., 0);
    vals[valid..].fill(NEUTRAL);
    ids[valid..].fill(-1);
}

fn reorder_rows(vals: &mut [f32], ids: &mut [i64], k: usize) {
    for (v, i) in vals.chunks_exact_mut(k).zip(ids.chunks_exact_mut(k)) {
        heap_reorder(v, i);
    }
}

/// Exhaustive L2 search of `queries` over the rows of `db`, leaving one
/// *unsorted heap* of `k` entries per query in `vals`/`ids` (initialised to
/// `(NEUTRAL, -1)`). `db_norms` selects faiss' norm-expansion kernel.
fn scan_flat(db: &[f32], db_norms: Option<&[f32]>, dim: usize, queries: &[f32], k: usize, vals: &mut [f32], ids: &mut [i64]) {
    let block = (BLOCK_BYTES / (dim * 4)).max(1);
    let q_norms = db_norms.map(|_| norms(queries, dim));
    let rows = db.len() / dim;
    for start in (0..rows).step_by(block) {
        let end = (start + block).min(rows);
        let row = |j: usize| &db[j * dim..(j + 1) * dim];
        for (q, (qv, (hv, hi))) in queries.chunks_exact(dim).zip(vals.chunks_exact_mut(k).zip(ids.chunks_exact_mut(k))).enumerate() {
            let mut j = start;
            while j < end {
                // four rows at a time, then one by one; the heap sees them in order either way
                let (raw, count) = if j + 4 <= end {
                    (four(qv, [row(j), row(j + 1), row(j + 2), row(j + 3)], db_norms.is_none()), 4)
                } else {
                    let r = row(j);
                    ([if db_norms.is_some() { dot(qv, r) } else { l2sqr(qv, r) }, 0.0, 0.0, 0.0], 1)
                };
                for (o, &v) in raw[..count].iter().enumerate() {
                    let jj = j + o;
                    let dis = match (db_norms, &q_norms) {
                        (Some(dn), Some(qn)) => {
                            let d = qn[q] + dn[jj] - 2.0 * v;
                            if d < 0.0 { 0.0 } else { d }
                        }
                        _ => v,
                    };
                    if cmax_cmp2(hv[0], dis, hi[0], jj as i64) {
                        heap_replace_top(hv, hi, dis, jj as i64);
                    }
                }
                j += count;
            }
        }
    }
}

fn search_ivf(ivf: &Ivf, dim: usize, use_norms: bool, queries: &[f32], k: usize, dists: &mut [f32], ids: &mut [i64]) {
    let nq = queries.len() / dim;
    let nprobe = ivf.nprobe.min(ivf.nlist);
    let mut probe_d = vec![NEUTRAL; nq * nprobe];
    let mut probe_i = vec![-1i64; nq * nprobe];
    if nprobe > 0 {
        let centroid_norms = use_norms.then_some(ivf.centroid_norms.as_slice());
        scan_flat(&ivf.centroids, centroid_norms, dim, queries, nprobe, &mut probe_d, &mut probe_i);
        reorder_rows(&mut probe_d, &mut probe_i, nprobe);
    }
    for (qi, (q, (hv, hi))) in queries.chunks_exact(dim).zip(dists.chunks_exact_mut(k).zip(ids.chunks_exact_mut(k))).enumerate() {
        for &list in &probe_i[qi * nprobe..(qi + 1) * nprobe] {
            let Ok(list) = usize::try_from(list) else { continue };
            let (lo, end) = (ivf.offsets[list], ivf.offsets[list + 1]);
            for (&id, row) in ivf.ids[lo..end].iter().zip(ivf.vectors[lo * dim..end * dim].chunks_exact(dim)) {
                let dis = l2sqr(q, row);
                if cmax_cmp2(hv[0], dis, hi[0], id) {
                    heap_replace_top(hv, hi, dis, id);
                }
            }
        }
        heap_reorder(hv, hi);
    }
}

#[cfg(test)]
mod four_tests {
    use super::*;

    #[test]
    fn four_rows_at_once_match_one_row_bit_for_bit() {
        let mut s = 7u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * 3.0
        };
        for dim in [8usize, 256, 768] {
            let q: Vec<f32> = (0..dim).map(|_| next()).collect();
            let rows: Vec<Vec<f32>> = (0..4).map(|_| (0..dim).map(|_| next()).collect()).collect();
            let r = [&rows[0][..], &rows[1][..], &rows[2][..], &rows[3][..]];
            for l2 in [false, true] {
                let got = four(&q, r, l2);
                for (g, row) in got.iter().zip(&r) {
                    let want = if l2 { l2sqr(&q, row) } else { dot(&q, row) };
                    assert_eq!(g.to_bits(), want.to_bits(), "dim {dim} l2 {l2}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// File reader.

struct Reader<'a> {
    input: &'a mut dyn Read,
    left: usize,
    pos: usize,
    scratch: Vec<u8>,
    depth: usize,
}

impl<'a> Reader<'a> {
    fn new(input: &'a mut dyn Read, len: usize) -> Self {
        Self { input, left: len, pos: 0, scratch: Vec::new(), depth: 0 }
    }

    fn check(&self, count: usize, width: usize) -> Result<()> {
        ensure!(count <= self.left / width, "file truncated at offset {}: need {count} items of {width} bytes, {} left", self.pos, self.left);
        Ok(())
    }

    fn take(&mut self, n: usize) -> Result<&[u8]> {
        self.check(n, 1)?;
        if self.scratch.len() < n { self.scratch.resize(n, 0); }
        self.input.read_exact(&mut self.scratch[..n])?;
        self.pos += n;
        self.left -= n;
        Ok(&self.scratch[..n])
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn usize(&mut self) -> Result<usize> {
        let v = u64::from_le_bytes(self.take(8)?.try_into()?);
        usize::try_from(v).with_context(|| format!("size {v} does not fit in memory"))
    }

    fn fourcc(&mut self) -> Result<[u8; 4]> {
        Ok(self.take(4)?.try_into()?)
    }

    /// Keep scratch bounded even for a single large flat list. Append straight
    /// to the final arrays instead of allocating two temporaries for each list.
    fn append_f32s(&mut self, dst: &mut Vec<f32>, mut count: usize) -> Result<()> {
        self.check(count, 4)?;
        dst.try_reserve_exact(count)?;
        while count > 0 {
            let n = count.min(65536);
            let bytes = self.take(n * 4)?;
            dst.extend(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            count -= n;
        }
        Ok(())
    }

    fn f32s(&mut self, count: usize) -> Result<Vec<f32>> {
        let mut values = Vec::new();
        self.append_f32s(&mut values, count)?;
        Ok(values)
    }

    fn append_i64s(&mut self, dst: &mut Vec<i64>, mut count: usize) -> Result<()> {
        self.check(count, 8)?;
        dst.try_reserve_exact(count)?;
        while count > 0 {
            let n = count.min(32768);
            let bytes = self.take(n * 8)?;
            dst.extend(bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().expect("8-byte chunk"))));
            count -= n;
        }
        Ok(())
    }

    /// `WRITEVECTOR` of 64-bit elements: count, then the elements.
    fn i64_vector(&mut self) -> Result<Vec<i64>> {
        let n = self.usize()?;
        let mut ids = Vec::new();
        self.append_i64s(&mut ids, n)?;
        Ok(ids)
    }
}

fn name(fourcc: [u8; 4]) -> String {
    let s: String = fourcc.iter().map(|&b| if b.is_ascii_graphic() { b as char } else { '?' }).collect();
    format!("{s:?}")
}

struct Header {
    dim: usize,
    ntotal: usize,
}

/// `read_index_header`.
fn read_header(r: &mut Reader, kind: [u8; 4]) -> Result<Header> {
    let dim = r.i32()?;
    let ntotal = r.i64()?;
    r.i64()?; // two constant placeholders (1 << 20), kept by faiss for old readers
    r.i64()?;
    r.u8()?; // is_trained
    let metric = r.i32()?;
    if metric > 1 {
        r.take(4)?; // metric_arg
    }
    match metric {
        1 => {}
        0 => bail!("index {} uses the inner-product metric; only L2 indexes (what RVC builds) are supported", name(kind)),
        other => bail!("index {} uses faiss metric type {other}; only L2 (what RVC builds) is supported", name(kind)),
    }
    let dim = usize::try_from(dim).ok().filter(|&d| d > 0).with_context(|| format!("invalid dimension {dim}"))?;
    let ntotal = usize::try_from(ntotal).with_context(|| format!("invalid ntotal {ntotal}"))?;
    Ok(Header { dim, ntotal })
}

fn read_index(r: &mut Reader) -> Result<FaissIndex> {
    ensure!(r.depth < 4, "too many nested indexes");
    r.depth += 1;
    let result = read_body(r);
    r.depth -= 1;
    result
}

fn read_body(r: &mut Reader) -> Result<FaissIndex> {
    let kind = r.fourcc()?;
    match &kind {
        b"IxF2" | b"IxFl" => {
            let h = read_header(r, kind)?;
            let n = r.usize()?;
            ensure!(h.ntotal.checked_mul(h.dim) == Some(n), "flat index stores {n} floats, expected {} x {}", h.ntotal, h.dim);
            Ok(FaissIndex { dim: h.dim, ntotal: h.ntotal, body: Body::Flat(r.f32s(n)?), id_map: None })
        }
        b"IwFl" => read_ivf_flat(r, kind),
        b"IxMp" | b"IxM2" => {
            let h = read_header(r, kind)?;
            let mut sub = read_index(r)?;
            ensure!(sub.id_map.is_none(), "nested IndexIDMap is not supported");
            ensure!(sub.dim == h.dim && sub.ntotal == h.ntotal, "IndexIDMap header disagrees with its sub-index");
            let map = r.i64_vector()?;
            ensure!(map.len() == sub.ntotal, "IndexIDMap has {} ids for {} vectors", map.len(), sub.ntotal);
            sub.id_map = Some(map);
            Ok(sub)
        }
        b"IxPT" => bail!("IndexPreTransform (\"IxPT\") is not supported; RVC indexes are plain IVFFlat"),
        b"IxFI" => bail!("IndexFlatIP (\"IxFI\") uses the inner-product metric; only L2 indexes are supported"),
        other => bail!(
            "unsupported faiss index type {} (supported: IndexIVFFlat \"IwFl\", IndexFlatL2 \"IxF2\", IndexIDMap \"IxMp\")",
            name(*other)
        ),
    }
}

fn read_ivf_flat(r: &mut Reader, kind: [u8; 4]) -> Result<FaissIndex> {
    let h = read_header(r, kind)?;
    let nlist = r.usize()?;
    let nprobe = r.usize()?;
    let quantizer = read_index(r).context("reading the coarse quantizer")?;
    let centroids = match quantizer {
        FaissIndex { body: Body::Flat(xb), dim, ntotal, id_map: None } if dim == h.dim && ntotal == nlist => xb,
        _ => bail!("the coarse quantizer is not an IndexFlatL2 of {nlist} x {} centroids", h.dim),
    };
    // DirectMap: type, array, and for the hashtable type a second vector.
    let map_type = r.u8()?;
    ensure!(map_type <= 2, "invalid direct map type {map_type}");
    r.i64_vector()?;
    if map_type == 2 {
        r.i64_vector()?;
    }
    let lists = r.fourcc()?;
    ensure!(&lists == b"ilar", "unsupported inverted lists type {} (only in-memory \"ilar\")", name(lists));
    ensure!(r.usize()? == nlist, "inverted lists count differs from nlist");
    let code_size = r.usize()?;
    ensure!(code_size == h.dim * 4, "code_size {code_size} is not 4 * {} (IVFFlat stores raw f32 vectors)", h.dim);
    let mut sizes = vec![0usize; nlist];
    match &r.fourcc()? {
        b"full" => {
            let n = r.usize()?;
            ensure!(n == nlist, "full list size table has {n} entries, expected {nlist}");
            for s in &mut sizes {
                *s = r.usize()?;
            }
        }
        b"sprs" => {
            let n = r.usize()?;
            ensure!(n % 2 == 0, "sparse list table has an odd length {n}");
            for _ in 0..n / 2 {
                let (list, size) = (r.usize()?, r.usize()?);
                ensure!(list < nlist, "sparse list number {list} out of range");
                sizes[list] = size;
            }
        }
        other => bail!("unsupported inverted list layout {}", name(*other)),
    }
    let total = sizes.iter().try_fold(0usize, |acc, &s| acc.checked_add(s)).context("list sizes overflow")?;
    ensure!(total == h.ntotal, "inverted lists hold {total} vectors but the index says {}", h.ntotal);
    r.check(total, code_size.checked_add(8).context("invalid vector width")?)?;
    let mut offsets = Vec::with_capacity(nlist + 1);
    let mut ids = Vec::with_capacity(total);
    let mut vectors = Vec::with_capacity(total * h.dim);
    offsets.push(0);
    for &size in &sizes {
        if size > 0 {
            r.append_f32s(&mut vectors, size * h.dim)?;
            r.append_i64s(&mut ids, size)?;
        }
        offsets.push(ids.len());
    }
    let centroid_norms = norms(&centroids, h.dim);
    let ivf = Ivf { nlist, nprobe, centroids, centroid_norms, offsets, ids, vectors };
    Ok(FaissIndex { dim: h.dim, ntotal: h.ntotal, body: Body::Ivf(ivf), id_map: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_reorder_sorts_and_pads() {
        let mut vals = [NEUTRAL; 4];
        let mut ids = [-1i64; 4];
        for (v, id) in [(3.0, 30), (1.0, 10), (2.0, 20)] {
            if vals[0] > v {
                heap_replace_top(&mut vals, &mut ids, v, id);
            }
        }
        heap_reorder(&mut vals, &mut ids);
        assert_eq!((vals, ids), ([1.0, 2.0, 3.0, NEUTRAL], [10, 20, 30, -1]));
        // a full heap keeps the k smallest; equal distances do not displace earlier ones
        let (mut vals, mut ids) = ([NEUTRAL; 2], [-1i64; 2]);
        for (v, id) in [(5.0, 1), (1.0, 2), (1.0, 3), (1.0, 4), (0.5, 5)] {
            if vals[0] > v {
                heap_replace_top(&mut vals, &mut ids, v, id);
            }
        }
        heap_reorder(&mut vals, &mut ids);
        assert_eq!((vals, ids), ([0.5, 1.0], [5, 2]));
    }

    #[test]
    fn weights_follow_numpy_edge_cases() {
        let w = inverse_square_weights(&[1.0, 2.0, 1.0, 1.0], 2).unwrap();
        assert_eq!(w, vec![0.8, 0.2, 0.5, 0.5]);
        let zero = inverse_square_weights(&[0.0, 2.0], 2).unwrap();
        assert!(zero[0].is_nan() && zero[1] == 0.0);
        let pad = inverse_square_weights(&[1.0, f32::MAX], 2).unwrap();
        assert_eq!(pad, vec![1.0, 0.0]);
        assert!(inverse_square_weights(&[f32::MAX; 2], 2).unwrap().iter().all(|w| w.is_nan()));
        assert_eq!(inverse_square_weights(&[1.0; 3], 2), None);
    }

    #[test]
    fn pairwise_sum_blocks() {
        let a: Vec<f32> = (0..300).map(|i| 1.0 / (i as f32 + 1.0)).collect();
        let naive: f32 = a.iter().sum();
        assert!((numpy_pairwise_sum(&a) - naive).abs() < 1e-4);
        assert_eq!(numpy_pairwise_sum(&[1.0, 2.0, 3.0]), 6.0);
    }

    #[test]
    fn rejects_garbage() {
        assert!(FaissIndex::from_bytes(b"").is_err());
        assert!(FaissIndex::from_bytes(b"IwFl\x01").unwrap_err().to_string().contains("truncated"));
        assert!(FaissIndex::from_bytes(b"XXXXXXXXXXXX").unwrap_err().to_string().contains("unsupported"));
    }
}
