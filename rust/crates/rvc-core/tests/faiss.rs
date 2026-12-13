//! `rvc_core::faiss` against faiss itself: indexes built and searched by the real
//! faiss (`tools/py/golden_faiss.py`), stored in `tests/fixtures/faiss`.

use std::{fs, path::PathBuf};

use rvc_core::faiss::{FaissIndex, Metric, inverse_square_weights};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/faiss")
}

fn f32s(name: &str) -> Vec<f32> {
    let b = fs::read(dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn i64s(name: &str) -> Vec<i64> {
    let b = fs::read(dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn manifest() -> Vec<(String, usize)> {
    let text = fs::read_to_string(dir().join("manifest.txt")).unwrap();
    text.lines()
        .map(|l| {
            let mut it = l.split_whitespace();
            (it.next().unwrap().to_string(), it.next().unwrap().parse().unwrap())
        })
        .collect()
}

fn load(name: &str) -> FaissIndex {
    FaissIndex::read(dir().join(format!("{name}.index"))).unwrap_or_else(|e| panic!("{name}: {e:#}"))
}

/// Largest relative distance difference seen, to keep an eye on drift.
fn check_search(name: &str, index: &FaissIndex, queries: &str, dists: &str, ids: &str, k: usize) -> f32 {
    let q = f32s(queries);
    let (want_d, want_i) = (f32s(dists), i64s(ids));
    let (got_d, got_i) = index.search(&q, k).unwrap();
    assert_eq!(got_i.len(), want_i.len(), "{name}: {queries}");
    let mut worst = 0.0f32;
    for (row, (g, w)) in got_i.chunks(k).zip(want_i.chunks(k)).enumerate() {
        assert_eq!(g, w, "{name}: {queries} row {row} ids (got dists {:?}, faiss dists {:?})", &got_d[row * k..(row + 1) * k], &want_d[row * k..(row + 1) * k]);
    }
    for (i, (&g, &w)) in got_d.iter().zip(&want_d).enumerate() {
        // distances to the query itself are ~0 and carry only rounding noise
        let tol = 1e-4 * g.abs().max(w.abs()) + 1e-3;
        assert!((g - w).abs() <= tol, "{name}: {queries} entry {i}: {g} vs faiss {w}");
        if g > 1.0 || w > 1.0 {
            worst = worst.max((g - w).abs() / g.abs().max(w.abs()));
        }
    }
    worst
}

#[test]
fn search_matches_faiss_on_every_fixture() {
    let mut worst = 0.0f32;
    for (name, k) in manifest() {
        let index = load(&name);
        worst = worst.max(check_search(&name, &index, &format!("{name}.q.f32"), &format!("{name}.D.f32"), &format!("{name}.I.i64"), k));
        worst = worst.max(check_search(&name, &index, &format!("{name}.qs.f32"), &format!("{name}.Ds.f32"), &format!("{name}.Is.i64"), k));
    }
    println!("largest relative distance difference to faiss: {worst:e}");
}

#[test]
fn reconstruct_all_is_exact() {
    for (name, _) in manifest() {
        let recon = dir().join(format!("{name}.recon.f32"));
        if !recon.exists() {
            continue; // IndexIDMap: faiss itself cannot reconstruct_n through it
        }
        let index = load(&name);
        let got = index.reconstruct_all().unwrap();
        let want = f32s(&format!("{name}.recon.f32"));
        assert_eq!(got.len(), index.ntotal() * index.dim(), "{name}");
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()) && got.len() == want.len(), "{name}: reconstruct_n differs");
    }
}

#[test]
fn rvc_shaped_index_reports_its_parameters() {
    let v2 = load("ivf_v2_768");
    assert_eq!((v2.dim(), v2.ntotal(), v2.nlist(), v2.nprobe(), v2.metric()), (768, 300, Some(7), Some(1), Metric::L2));
    let centroids = v2.centroids().unwrap();
    assert_eq!(centroids.len(), 7 * 768);
    let mut seen = 0;
    for list in 0..7 {
        let (ids, vectors) = (v2.list_ids(list).unwrap(), v2.list_vectors(list).unwrap());
        assert_eq!(vectors.len(), ids.len() * 768);
        seen += ids.len();
    }
    assert_eq!(seen, 300);
    assert!(v2.list_ids(7).is_none());

    let v1 = load("ivf_v1_256");
    assert_eq!((v1.dim(), v1.ntotal(), v1.nlist(), v1.nprobe()), (256, 600, Some(15), Some(1)));
    let flat = load("flat_64");
    assert_eq!((flat.dim(), flat.ntotal(), flat.nlist(), flat.nprobe()), (64, 500, None, None));
    assert_eq!(load("ivf_nprobe4_32").nprobe(), Some(4));
}

#[test]
fn nprobe_can_be_changed_like_in_faiss() {
    // nprobe == nlist is an exhaustive search: it must equal the plain flat result over the same vectors
    let mut ivf = load("ivf_v1_256");
    let flat_vectors = ivf.reconstruct_all().unwrap();
    ivf.set_nprobe(ivf.nlist().unwrap());
    let q = f32s("ivf_v1_256.q.f32");
    let (d, i) = ivf.search(&q, 8).unwrap();
    for (row, qv) in q.chunks(256).enumerate() {
        let mut all: Vec<(f32, usize)> = flat_vectors
            .chunks(256)
            .enumerate()
            .map(|(id, v)| (v.iter().zip(qv).map(|(a, b)| (a - b) * (a - b)).sum(), id))
            .collect();
        all.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for j in 0..8 {
            // exact copies sit at ~0; a tie across ids cannot happen on random data
            assert_eq!(i[row * 8 + j], all[j].1 as i64, "row {row} rank {j}");
            assert!((d[row * 8 + j] - all[j].0).abs() <= 1e-3 + 1e-4 * all[j].0, "row {row} rank {j}");
        }
    }
}

#[test]
fn short_rows_are_padded_like_faiss() {
    let index = load("ivf_sparse_16");
    let (d, i) = index.search(&f32s("ivf_sparse_16.q.f32"), 8).unwrap();
    assert!(i.contains(&-1), "fixture should contain rows shorter than k");
    for (&dist, &id) in d.iter().zip(&i) {
        assert_eq!(id == -1, dist == f32::MAX);
    }
}

#[test]
fn weights_are_bit_identical_to_numpy() {
    let scores = f32s("weights_scores.f32");
    let want = f32s("weights.f32");
    let got = inverse_square_weights(&scores, 8).unwrap();
    assert_eq!(got.len(), want.len());
    let mut nan_rows = 0;
    for (row, (g, w)) in got.chunks(8).zip(want.chunks(8)).enumerate() {
        for (a, b) in g.iter().zip(w) {
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "row {row}: {g:?} vs numpy {w:?}");
        }
        nan_rows += g.iter().any(|x| x.is_nan()) as usize;
    }
    // the fixture queries include exact copies of stored vectors: score 0, inf/inf = NaN
    println!("rows with NaN (score 0): {nan_rows}");
}

#[test]
fn unsupported_indexes_get_clear_errors() {
    let err = |name: &str| FaissIndex::read(dir().join(name)).unwrap_err();
    let pt = format!("{:#}", err("unsupported_pretransform.index"));
    assert!(pt.contains("IndexPreTransform"), "{pt}");
    let ip = format!("{:#}", err("unsupported_ip.index"));
    assert!(ip.contains("inner-product"), "{ip}");
    let hnsw = format!("{:#}", err("unsupported_hnsw.index"));
    assert!(hnsw.contains("unsupported faiss index type"), "{hnsw}");
    let missing = format!("{:#}", err("does_not_exist.index"));
    assert!(missing.contains("does_not_exist.index"), "{missing}");
}

#[test]
fn truncated_files_are_errors_not_panics() {
    let bytes = fs::read(dir().join("ivf_v1_256.index")).unwrap();
    for cut in [0, 3, 20, 100, bytes.len() / 2, bytes.len() - 1] {
        assert!(FaissIndex::from_bytes(&bytes[..cut]).is_err(), "cut at {cut}");
    }
    assert!(FaissIndex::from_bytes(&bytes).is_ok());
}

#[test]
fn search_input_is_validated_and_thread_count_does_not_matter() {
    let index = load("ivf_v1_256");
    assert!(index.search(&[0.0; 10], 8).is_err());
    assert!(index.search(&[0.0; 256], 0).is_err());
    assert_eq!(index.search(&[], 8).unwrap().1.len(), 0);
    // one query at a time (sequential kernel for < 20) vs the whole batch is allowed to differ in rounding only;
    // the same batch twice, and a batch split differently over threads, must agree exactly
    let q = f32s("ivf_v1_256.q.f32");
    assert_eq!(index.search(&q, 8).unwrap(), index.search(&q, 8).unwrap());
    let mut doubled = q.clone();
    doubled.extend_from_slice(&q);
    let (d2, i2) = index.search(&doubled, 8).unwrap();
    let (d1, i1) = index.search(&q, 8).unwrap();
    assert_eq!((&d2[..d1.len()], &i2[..i1.len()]), (&d1[..], &i1[..]));
}
