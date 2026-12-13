//! Time RMVPE's CPU half (`rvc_core::gru`) on 120 s of frames with made-up weights.
use rvc_core::gru::{BiGru, LinearSigmoid, HIDDEN, OUTPUT};
use std::time::Instant;

fn values(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).max(1);
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s as f32 / u32::MAX as f32 - 0.5) * scale }).collect()
}

fn main() {
    let frames = 12608;
    let gru = BiGru::new(&values(2 * 3 * HIDDEN * HIDDEN, 1, 0.2), &values(2 * 3 * HIDDEN, 2, 0.5)).unwrap();
    let fc = LinearSigmoid::new(&values(360 * OUTPUT, 3, 0.1), &values(360, 4, 1.0)).unwrap();
    let gates = values(frames * 2 * 3 * HIDDEN, 5, 4.0);
    for half in [true, false] {
        for _ in 0..3 {
            let t = Instant::now();
            let states = gru.run(&gates, frames, half).unwrap();
            let g = t.elapsed();
            let t = Instant::now();
            let out = fc.run(&states, half).unwrap();
            println!("half={half} gru {:.1} ms  fc {:.1} ms  ({})", g.as_secs_f64() * 1e3, t.elapsed().as_secs_f64() * 1e3, out[17]);
        }
    }
}
