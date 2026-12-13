//! `--ask`: choose the voice, the microphone, the speaker and the key by typing numbers, for a
//! test started by double-clicking.

use crate::live::{args::Args, voices};
use anyhow::{Context, Result, bail};
use rvc_live::stream::DeviceList;
use std::io::{BufRead, Write};

/// One answer from the console; empty means the default.
fn answer(prompt: &str) -> Result<String> {
    print!("{prompt}");
    std::io::stdout().flush()?;
    let mut line = String::new();
    if std::io::stdin().lock().read_line(&mut line)? == 0 {
        bail!("no input");
    }
    Ok(line.trim().to_string())
}

/// A numbered choice of `items`; Enter takes `default`.
fn pick(title: &str, items: &[String], default: usize) -> Result<usize> {
    println!("\n{title}");
    for (i, item) in items.iter().enumerate() {
        let mark = if i == default { "（默认）" } else { "" };
        println!("  {}. {item}{mark}", i + 1);
    }
    loop {
        let text = answer("输入序号后回车（直接回车用默认）：")?;
        if text.is_empty() {
            return Ok(default);
        }
        match text.parse::<usize>() {
            Ok(n) if (1..=items.len()).contains(&n) => return Ok(n - 1),
            _ => println!("请输入 1 到 {} 之间的数字。", items.len()),
        }
    }
}

/// Fill in what the command line left open.
pub fn fill(args: &mut Args) -> Result<()> {
    if args.voice.is_none() {
        let folder = args.voices.as_deref().context("--ask needs --voice or --voices <dir>")?;
        let found = voices::list(folder);
        if found.is_empty() {
            bail!("{} 里没有 .pth 音色文件", folder.display());
        }
        let names: Vec<String> = found
            .iter()
            .map(|p| p.strip_prefix(folder).unwrap_or(p).to_string_lossy().into_owned())
            .collect();
        args.voice = Some(found[pick("用哪个音色？", &names, 0)?].clone());
    }
    let devices = DeviceList::read()?;
    let default_of = |list: &[String], name: &Option<String>| {
        name.as_ref().and_then(|n| list.iter().position(|d| d == n)).unwrap_or(0)
    };
    if args.input.is_none() {
        let i = pick("用哪个麦克风？", &devices.inputs, default_of(&devices.inputs, &devices.default_input))?;
        args.input = Some((i + 1).to_string());
    }
    if args.output.is_none() {
        let i = pick("声音从哪里放出来？（戴耳机，别用音箱，否则会回声啸叫）", &devices.outputs, default_of(&devices.outputs, &devices.default_output))?;
        args.output = Some((i + 1).to_string());
    }
    loop {
        let text = answer("\n变调多少个半音？（男变女一般 12，女变男 -12，直接回车为 0）：")?;
        if text.is_empty() {
            break;
        }
        match text.parse::<f64>() {
            Ok(key) if (-36.0..=36.0).contains(&key) => {
                args.model.key = key;
                break;
            }
            _ => println!("请输入 -36 到 36 之间的数字。"),
        }
    }
    Ok(())
}
