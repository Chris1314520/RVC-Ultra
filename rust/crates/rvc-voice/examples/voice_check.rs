//! voice_check <templates dir> <voice.pth>...: which template each voice loads into, and whether
//! its weights fill it (no GPU).
use anyhow::Result;
use rvc_voice::Voice;
use std::path::Path;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let templates = Path::new(args.first().map(String::as_str).unwrap_or("templates"));
    let mut failed = 0;
    for path in &args[1..] {
        let result = Voice::open(Path::new(path), templates).and_then(|voice| {
            let a = voice.template.acoustic.fill(&voice.checkpoint)?.len();
            let v = voice.template.vocoder.fill(&voice.checkpoint)?.len();
            let name = voice.template.dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
            Ok(format!("{name} {} speakers, {} Hz, {} MB of weights", voice.architecture.n_spk, voice.sample_rate(), (a + v) >> 20))
        });
        match result {
            Ok(line) => println!("ok   {path}: {line}"),
            Err(e) => {
                failed += 1;
                println!("FAIL {path}: {e:#}");
            }
        }
    }
    if failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}
