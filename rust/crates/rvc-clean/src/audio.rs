use super::*;
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::{
    io::{BufWriter, Read},
    os::windows::process::CommandExt,
    process::{Command, Stdio},
};

pub type Audio = Vec<Vec<f32>>;
const MAX: usize = 600 * RATE;
const INPUT: [&str; 4] = [
    "-protocol_whitelist",
    "file",
    "-format_whitelist",
    "wav,flac,mp3,mov,aac,ogg,aiff,asf,matroska,avi,flv,mpegts,mpeg,mpegvideo",
];
fn codec(path: &Path, source: &Path) -> Command {
    let mut cmd = Command::new(path);
    cmd.creation_flags(0x08000000)
        .stdin(Stdio::null())
        .args(["-v", "error"])
        .args(INPUT)
        .arg("-i")
        .arg(source);
    cmd
}
fn fast_wav(source: &Path) -> Result<Audio> {
    let mut reader = WavReader::open(source)?;
    let spec = reader.spec();
    let n = spec.channels as usize;
    ensure!(
        spec.sample_rate == RATE as u32
            && (1..=2).contains(&n)
            && reader.duration() as usize <= MAX,
        "WAV"
    );
    let mut x = vec![Vec::with_capacity(reader.duration() as usize); n];
    match spec.sample_format {
        SampleFormat::Int => {
            let scale = 2f32.powi(1 - spec.bits_per_sample as i32);
            for (i, v) in reader.samples::<i32>().enumerate() {
                x[i % n].push(v? as f32 * scale);
            }
        }
        SampleFormat::Float => {
            for (i, v) in reader.samples::<f32>().enumerate() {
                x[i % n].push(v?);
            }
        }
    }
    Ok(x)
}
fn transcode(bin: &Path, path: &Path) -> Result<Audio> {
    let info = codec(&bin.join("ffprobe.exe"), path)
        .args([
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels,sample_rate,codec_name,duration",
            "-of",
            "json",
        ])
        .output()?;
    ensure!(info.status.success(), "音频无法解码，请检查文件是否完整。");
    let meta: Value = serde_json::from_slice(&info.stdout)?;
    let s = &meta["streams"][0];
    let n = s["channels"].as_u64().context("文件中没有音轨")? as usize;
    ensure!((1..=2).contains(&n), "当前支持单声道和双声道。");
    let rate = s["sample_rate"].as_str().unwrap_or("0").parse::<usize>()?;
    ensure!((4000..=384000).contains(&rate), "音轨采样率不支持");
    let mut proc = codec(&bin.join("ffmpeg.exe"), path)
        .args([
            "-xerror",
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-ar",
            "48000",
            "-t",
            "601",
            "-ac",
            &n.to_string(),
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()?;
    let result = (|| -> Result<Audio> {
        let mut audio = vec![Vec::new(); n];
        let mut buf = [0u8; 65536];
        let mut pending = 0;
        let mut reader = proc.stdout.take().context("pipe")?;
        loop {
            let len = reader.read(&mut buf[pending..])?;
            if len == 0 {
                break;
            }
            let end = pending + len;
            pending = end % (n * 4);
            for (i, b) in buf[..end - pending].chunks_exact(4).enumerate() {
                audio[i % n].push(f32::from_le_bytes(b.try_into()?));
            }
            ensure!(audio[0].len() <= MAX + 8192, "单条音频不能超过 10 分钟。");
            buf.copy_within(end - pending..end, 0);
        }
        ensure!(pending == 0, "音轨截断");
        if s["codec_name"] == "aac" {
            if let Some(d) = s["duration"].as_str().and_then(|d| d.parse::<f64>().ok()) {
                let length = (d * RATE as f64).round() as usize;
                if length > 0 && audio[0].len().saturating_sub(length) <= 2048 * RATE / rate {
                    for ch in &mut audio {
                        ch.truncate(length);
                    }
                }
            }
        }
        Ok(audio)
    })();
    if result.is_err() {
        let _ = proc.kill();
    }
    let status = proc.wait()?;
    let audio = result?;
    ensure!(status.success(), "音频无法解码，请检查文件是否完整。");
    Ok(audio)
}
pub fn decode(bin: &Path, path: &Path) -> Result<Audio> {
    use std::path::{Component, Prefix};
    ensure!(
        path.is_absolute()
            && matches!(path.components().next(),Some(Component::Prefix(p)) if matches!(p.kind(),Prefix::Disk(_)))
            && !path.to_string_lossy().chars().skip(2).any(|c| c == ':')
            && path.is_file()
            && path.metadata()?.len() <= 600 * 1024 * 1024,
        "请使用不超过 600 MB 的本地文件。"
    );
    let real = path.canonicalize()?;
    ensure!(
        matches!(real.components().next(),Some(Component::Prefix(p)) if matches!(p.kind(),Prefix::Disk(_)|Prefix::VerbatimDisk(_))),
        "请使用本地音频。"
    );
    let pcm = if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    {
        fast_wav(path).or_else(|_| transcode(bin, path))?
    } else {
        transcode(bin, path)?
    };
    ensure!(
        (4800..=MAX).contains(&pcm[0].len()),
        "录音长度须在 0.1 秒至 10 分钟之间。"
    );
    ensure!(
        pcm.iter()
            .all(|x| x.len() == pcm[0].len() && x.iter().all(|v| v.is_finite() && v.abs() <= 64.)),
        "无效采样"
    );
    Ok(pcm)
}

pub fn energy(pcm: &Audio) -> f64 {
    pcm.iter()
        .flatten()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>()
        / (pcm.len() * pcm[0].len()) as f64
}
pub fn diff_db(out: &Audio, src: &Audio) -> f64 {
    let diff = out
        .iter()
        .flatten()
        .zip(src.iter().flatten())
        .map(|(x, y)| f64::from(x - y).powi(2))
        .sum::<f64>()
        / (src.len() * src[0].len()) as f64;
    if !diff.is_finite() {
        return f64::NAN;
    }
    10. * (diff.max(1e-20) / energy(src).max(1e-20)).log10()
}
pub fn ramp(pos: usize, len: usize) -> f32 {
    0.5 - 0.5 * (std::f64::consts::PI * (pos as f64 + 0.5) / len as f64).cos() as f32
}
pub fn save(dest: &Path, pcm: &Audio) -> Result<()> {
    ensure!(
        dest.is_absolute()
            && dest
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
            && !dest.exists(),
        "请使用新的 WAV 文件名，已有结果不会覆盖。"
    );
    let mut tmp = tempfile::NamedTempFile::new_in(dest.parent().context("output")?)?;
    let spec = WavSpec {
        channels: pcm.len() as u16,
        sample_rate: RATE as u32,
        bits_per_sample: 24,
        sample_format: SampleFormat::Int,
    };
    let frames = pcm[0].len();
    let quant = |x: f32| (x * 8388608.).floor().clamp(-8388608., 8388607.) as i32;
    {
        let mut wav = WavWriter::new(BufWriter::new(tmp.as_file_mut()), spec)?;
        for i in 0..frames {
            for ch in pcm {
                ensure!(ch[i].is_finite(), "模型产生异常采样");
                wav.write_sample(quant(ch[i]))?;
            }
        }
        wav.finalize()?;
    }
    tmp.as_file().sync_all()?;
    {
        let mut check = WavReader::open(tmp.path())?;
        ensure!(
            check.spec() == spec && check.duration() as usize == frames,
            "净音长度或格式错误"
        );
        let mut samples = check.samples::<i32>();
        for i in 0..frames {
            for ch in pcm {
                ensure!(
                    samples.next().context("音频截断")?? == quant(ch[i]),
                    "回读不一致"
                );
            }
        }
    }
    tmp.persist_noclobber(dest)?;
    Ok(())
}
