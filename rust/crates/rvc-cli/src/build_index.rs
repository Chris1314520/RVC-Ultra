//! Build a FAISS-compatible L2 index from reference recordings using the
//! selected voice's encoder. Plain Flat for short takes, IVFFlat otherwise.
use anyhow::{Context, Result, ensure};
use rvc_audio::{LoadOptions, load_for_conversion};
use rvc_core::faiss::FaissIndex;
use rvc_engine::hubert::Hubert;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

fn header(w: &mut impl Write, code: &[u8; 4], d: usize, n: usize) -> Result<()> {
    w.write_all(code)?;
    w.write_all(&(d as i32).to_le_bytes())?;
    for x in [n, 1 << 20, 1 << 20] {
        w.write_all(&(x as i64).to_le_bytes())?;
    }
    w.write_all(&[1, 1, 0, 0, 0])?;
    Ok(())
}
fn word(w: &mut impl Write, n: usize) -> Result<()> {
    w.write_all(&(n as u64).to_le_bytes())?;
    Ok(())
}
fn row(w: &mut impl Write, v: &[f32]) -> Result<()> {
    for f in v {
        w.write_all(&f.to_le_bytes())?;
    }
    Ok(())
}
fn flat(w: &mut impl Write, d: usize, v: &[f32]) -> Result<()> {
    header(w, b"IxF2", d, v.len() / d)?;
    word(w, v.len())?;
    row(w, v)
}
fn assign(d: usize, c: &[f32], v: &[f32]) -> Result<Vec<Vec<usize>>> {
    let mut encoded = vec![];
    flat(&mut encoded, d, c)?;
    let (_, ids) = FaissIndex::from_bytes(&encoded)?.search(v, 1)?;
    let mut groups = vec![Vec::new(); c.len() / d];
    for (r, i) in ids.into_iter().enumerate() {
        groups.get_mut(i as usize).context("索引分组异常")?.push(r);
    }
    Ok(groups)
}
fn write_index(w: &mut impl Write, d: usize, v: &[f32]) -> Result<()> {
    let n = v.len() / d;
    ensure!(
        n >= 8 && v.len() == n * d && v.iter().all(|f| f.is_finite()),
        "参考音频无有效特征或时间太短。"
    );
    if n <= 1500 {
        return flat(w, d, v);
    }
    let k = ((n as f64).sqrt() as usize).min(512);
    // Deterministic, stratified centers. Bound the training sample on long recordings.
    let sample = |len: usize| {
        (0..len)
            .flat_map(|i| {
                let off = ((2 * i + 1) * n / (2 * len)) * d;
                &v[off..off + d]
            })
            .copied()
            .collect::<Vec<_>>()
    };
    let train = sample(n.min(8192));
    let mut c = sample(k);
    for _ in 0..6 {
        let groups = assign(d, &c, &train)?;
        for (center, ids) in c.chunks_exact_mut(d).zip(groups) {
            if ids.is_empty() {
                continue;
            }
            let count = ids.len() as f32;
            center.fill(0.);
            for id in ids {
                for (sum, x) in center.iter_mut().zip(&train[id * d..][..d]) {
                    *sum += x;
                }
            }
            for sum in center {
                *sum /= count;
            }
        }
    }
    // Discard tiny lists and reassign their vectors. Every probed list must
    // have all eight neighbours even for the stricter realtime search.
    let groups = loop {
        let groups = assign(d, &c, v)?;
        if groups.iter().all(|g| g.len() >= 8) {
            break groups;
        }
        c = c
            .chunks_exact(d)
            .zip(groups)
            .filter(|(_, g)| g.len() >= 8)
            .flat_map(|(r, _)| r.iter().copied())
            .collect();
        if c.len() <= d {
            return flat(w, d, v);
        }
    };
    header(w, b"IwFl", d, n)?;
    word(w, groups.len())?;
    word(w, 1)?;
    flat(w, d, &c)?;
    w.write_all(&[0])?;
    word(w, 0)?;
    w.write_all(b"ilar")?;
    word(w, groups.len())?;
    word(w, 4 * d)?;
    w.write_all(b"full")?;
    word(w, groups.len())?;
    for g in &groups {
        word(w, g.len())?;
    }
    for g in groups {
        for &id in &g {
            row(w, &v[id * d..][..d])?;
        }
        for id in g {
            word(w, id)?;
        }
    }
    Ok(())
}

pub fn build(
    encoder: &mut Hubert,
    load: &LoadOptions,
    files: &[PathBuf],
    dest: &Path,
) -> Result<usize> {
    let mut v = vec![];
    let mut d = 0;
    ensure!(
        !files.is_empty() && dest.is_absolute() && dest.extension().is_some_and(|e| e == "index"),
        "需要参考音频和新索引路径。"
    );
    for file in files {
        ensure!(file.is_absolute() && file.is_file(), "参考音频不存在。");
        let audio = load_for_conversion(file, load)?.audio;
        let filtered = rvc_core::filter::highpass(&audio).context("音频过短")?;
        for block in filtered.chunks(16_000 * 12) {
            if block.len() < 3200 || block.iter().all(|v| v.abs() < 0.00001) {
                continue;
            }
            let feats = encoder.extract_f64(block)?;
            d = feats.dim;
            ensure!(
                v.len() + feats.data.len() <= 96 * 1024 * 1024,
                "特征超过 384 MB，请分批选择较短的参考录音。"
            );
            v.extend(feats.data);
        }
    }
    ensure!(
        d > 0 && v.len() >= d * 8,
        "请提供至少 0.2 秒的有声参考录音。"
    );
    let mut out = BufWriter::with_capacity(262144, File::create_new(dest)?);
    write_index(&mut out, d, &v)?;
    out.flush()?;
    out.get_ref().sync_all()?;
    drop(out);
    let count = v.len() / d;
    drop(v);
    let saved = FaissIndex::read(dest)?;
    ensure!(
        saved.dim() == d && saved.ntotal() == count,
        "索引回读校验失败"
    );
    Ok(count)
}

#[test]
fn flat_and_ivf_round_trip() {
    for n in [123, 1600] {
        let d = 32;
        let v = (0..n * d)
            .map(|i| ((i as f32) * 0.015).sin())
            .collect::<Vec<_>>();
        let mut bytes = vec![];
        write_index(&mut bytes, d, &v).unwrap();
        let index = FaissIndex::from_bytes(&bytes).unwrap();
        assert_eq!(index.ntotal(), n);
        assert_eq!(index.nlist().is_some(), n > 1500);
        let (dist, ids) = index.search(&v[0..d], 8).unwrap();
        assert!(dist[0] < 1e-4 && ids.iter().all(|&id| id >= 0));
        assert_eq!(index.reconstruct_all().unwrap(), v);
        let positions = index.row_positions().unwrap();
        for (i, row) in v.chunks_exact(d).enumerate() {
            let p = positions.get(i).copied().unwrap_or(i);
            assert_eq!(&index.stored_vectors()[p * d..(p + 1) * d], row);
        }
        assert!(FaissIndex::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    }
}
