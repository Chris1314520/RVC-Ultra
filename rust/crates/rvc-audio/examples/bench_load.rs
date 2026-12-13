//! Time `load_mono(path, 16000)` (decode + channel mean + resample), warm, median of N runs.
//!
//!     cargo run --release -p rvc-audio --example bench_load -- <ffmpeg.exe|-> <file>...
//!
//! Prints decode and resample separately for each of the two resampler flavours.

use rvc_audio::resample::Resampler;
use rvc_audio::{Ffmpeg, LoadOptions, Precision, decode_file, load_mono, mix};
use std::path::Path;
use std::time::Instant;

fn median_ms(mut runs: Vec<f64>) -> f64 {
    runs.sort_by(f64::total_cmp);
    runs[runs.len() / 2]
}

fn time<T>(runs: usize, mut work: impl FnMut() -> T) -> f64 {
    median_ms(
        (0..runs)
            .map(|_| {
                let start = Instant::now();
                std::hint::black_box(work());
                start.elapsed().as_secs_f64() * 1000.0
            })
            .collect(),
    )
}

fn main() {
    let mut args = std::env::args().skip(1);
    let ffmpeg = args.next().filter(|a| a != "-").map(Ffmpeg::new);
    for file in args {
        let path = Path::new(&file);
        let decoded = decode_file(path, ffmpeg.as_ref()).expect("decode");
        let audio = &decoded.audio;
        let rate = audio.sample_rate;
        let mut line = format!(
            "{:<28} {:>2} ch {} Hz {:>6.1} s via {:?}: decode {:>6.1} ms",
            path.file_name().unwrap().to_string_lossy(),
            audio.channel_count(),
            rate,
            audio.duration_secs(),
            decoded.backend,
            time(7, || decode_file(path, ffmpeg.as_ref()).unwrap())
        );
        for precision in [Precision::Fp16Compat, Precision::F32] {
            let resampler = Resampler::new(rate, 16_000, precision).unwrap();
            let mono_f32 = mix::mean_f32(&audio.channels);
            let resample_ms = time(7, || resampler.process(&mono_f32));
            let mut options = LoadOptions::new(precision);
            options.ffmpeg = ffmpeg.clone();
            let total_ms = time(7, || load_mono(path, 16_000, &options).unwrap());
            line += &format!(" | {precision:?}: resample {resample_ms:>5.1} ms, load_mono total {total_ms:>6.1} ms");
        }
        println!("{line}");
    }
}
