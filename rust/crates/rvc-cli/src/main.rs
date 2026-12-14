//! RVC-Ultra-rs on the command line.
//!
//! rvc convert ...   whole conversions, audio file in, WAV file out (see `convert.rs`)
//! rvc live ...      microphone in, converted voice out, or a file through the same path (see `live/`)
//! rvc analyze ...   pitch and content features alone, as a benchmark (see `analyze.rs`)
//! rvc serve ...     the dubbing workbench's resident engine, JSON lines on stdin/stdout (see `serve.rs`)
//! rvc live-serve ... the workbench's 实时变声 page, JSON lines on stdin/stdout (see `live_serve.rs`)

mod analyze;
mod build_index;
mod convert;
mod export;
mod live;
mod live_serve;
mod serve;

use anyhow::{Result, bail};

const USAGE: &str = "usage: rvc convert --ort <onnxruntime.dll> --voice <voice.pth> --hubert <hubert.onnx> [--rmvpe <rmvpe.onnx>] [--f0-file <curve.txt|curve.csv>] [--index <file>] [options] <input>...
       --f0-file: UTF-8 seconds,Hz pairs (absolute pitch, after --key); requires a pitch-guided voice
       rvc live --ort <onnxruntime.dll> --models <dir> (--voice <voice.pth> | --voices <dir> --ask) [options]
       rvc live --list-devices
       rvc analyze --ort <onnxruntime.dll> [--pitch <rmvpe.onnx>] [--content <hubert.onnx>] [options] <16 kHz wav>...
       rvc serve --ort <onnxruntime.dll> --hubert <hubert_v2.onnx> [--hubert-v1 <hubert_v1.onnx>] [--rmvpe <rmvpe.onnx>] [--templates <dir>] [--ffmpeg <ffmpeg.exe>] [--index-root <dir>]...
       rvc live-serve --ort <onnxruntime.dll> --hubert <hubert_v2.onnx> [--hubert-v1 <hubert_v1.onnx>] [--rmvpe <rmvpe.onnx>] [--templates <dir>] [--index-root <dir>]...";

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("convert") => convert::run(args),
        Some("analyze") => analyze::run(args),
        Some("live") => live::run(args),
        Some("serve") => serve::run(args),
        Some("live-serve") => live_serve::run(args),
        Some("-h" | "--help") | None => {
            println!("{USAGE}");
            Ok(())
        }
        Some(other) => bail!("unknown command {other}\n{USAGE}"),
    }
}
