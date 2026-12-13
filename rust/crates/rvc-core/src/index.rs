//! Retrieval: mixing each content frame with its nearest neighbours from the
//! voice's `.index` (`Pipeline.vc` in `infer/vc/pipeline.py`). The neighbour
//! search is [`crate::faiss`]; this is the weighted mix that follows it.
//!
//! RVC-Ultra mixes with a native kernel and falls back to NumPy,
//! `np.sum(vectors[ids] * np.expand_dims(weights, axis=2), axis=1)`, whenever the
//! kernel refuses a row: faiss's `-1` "no neighbour" id (short inverted lists, seen
//! on real voices) or a non-finite weight. Both paths add the `k` float32 products
//! in order, so they agree wherever the kernel accepts. This function implements
//! the NumPy semantics for every input and so matches Ultra in all cases.

/// `out[frame] = sum_k weights[frame][k] * vectors[ids[frame][k]]`, frame by frame,
/// added in `k` order. `vectors` holds `dim`-wide rows; `ids` and `weights` hold
/// `k` per frame.
///
/// As in NumPy, a negative id counts from the end (faiss pads missing neighbours
/// with id `-1` and distance `f32::MAX`, whose weight is `0`, so the padding adds
/// nothing), and non-finite weights propagate into the output. Returns `None` for
/// malformed shapes or an id outside `-rows..rows`, where NumPy raises `IndexError`.
pub fn weighted_mix(vectors: &[f32], dim: usize, ids: &[i64], weights: &[f32], k: usize) -> Option<Vec<f32>> {
    if dim == 0 || k == 0 || vectors.len() % dim != 0 || ids.len() != weights.len() || ids.len() % k != 0 {
        return None;
    }
    let rows = i64::try_from(vectors.len() / dim).ok()?;
    let mut out = vec![0.0f32; ids.len() / k * dim];
    for ((frame, ids), weights) in out.chunks_exact_mut(dim).zip(ids.chunks_exact(k)).zip(weights.chunks_exact(k)) {
        for (&id, &weight) in ids.iter().zip(weights) {
            let row = if id < 0 { id + rows } else { id };
            if !(0..rows).contains(&row) {
                return None;
            }
            let offset = row as usize * dim;
            for (dst, &src) in frame.iter_mut().zip(&vectors[offset..offset + dim]) {
                *dst += src * weight;
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_features_match() {
        let v = [2.0, 4.0, 6.0, 8.0];
        assert_eq!(weighted_mix(&v, 2, &[1, 0, 0, 1], &[0.25, 0.75, 0.0, 1.0], 2), Some(vec![3.0, 5.0, 6.0, 8.0]));
    }

    #[test]
    fn negative_ids_count_from_the_end_like_numpy() {
        let v = [2.0, 4.0, 6.0, 8.0];
        // faiss padding: id -1 with weight 0 adds nothing
        assert_eq!(weighted_mix(&v, 2, &[0, -1], &[1.0, 0.0], 2), Some(vec![2.0, 4.0]));
        assert_eq!(weighted_mix(&v, 2, &[-2, -1], &[1.0, 1.0], 2), Some(vec![8.0, 12.0]));
    }

    #[test]
    fn ids_numpy_cannot_index_are_refused() {
        let v = [2.0, 4.0, 6.0, 8.0];
        assert_eq!(weighted_mix(&v, 2, &[2, 0], &[1.0; 2], 2), None);
        assert_eq!(weighted_mix(&v, 2, &[-3, 0], &[1.0; 2], 2), None);
    }

    #[test]
    fn non_finite_weights_propagate() {
        let v = [2.0, 4.0, 6.0, 8.0];
        let out = weighted_mix(&v, 2, &[0, 1], &[f32::NAN, 0.0], 2).unwrap();
        assert!(out.iter().all(|x| x.is_nan()));
    }
}
