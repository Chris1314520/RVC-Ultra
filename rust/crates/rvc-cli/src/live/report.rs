//! What a simulated run measured, printed for a person.

use rvc_live::{layout::BlockLayout, simulate::Simulation};
use std::time::Duration;

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// The value below which `share` of the sorted `values` lie.
fn percentile(values: &[f64], share: f64) -> f64 {
    let at = ((values.len() - 1) as f64 * share).round() as usize;
    values[at]
}

pub fn print(run: &Simulation, layout: &BlockLayout, margin_ms: f64) {
    let block_ms = layout.seconds(layout.block) * 1e3;
    let mut compute: Vec<f64> = run.blocks.iter().map(|b| ms(b.compute)).collect();
    compute.sort_by(f64::total_cmp);
    let mean = |pick: fn(&rvc_live::simulate::BlockRecord) -> Duration| {
        run.blocks.iter().map(|b| ms(pick(b))).sum::<f64>() / run.blocks.len() as f64
    };
    let over = compute.iter().filter(|&&c| c > block_ms).count();
    let delay_ms = layout.seconds(run.delay) * 1e3;
    let p95 = percentile(&compute, 0.95);
    println!("分块数 {}，每块 {block_ms:.0} ms", run.blocks.len());
    println!(
        "每块换声耗时：中位 {:.1} ms，95% 在 {:.1} ms 以内，最慢 {:.1} ms；超过一块时长的有 {over} 块",
        percentile(&compute, 0.5),
        p95,
        compute[compute.len() - 1]
    );
    println!(
        "  其中平均：内容特征 {:.1}，索引 {:.1}，音高 {:.1}，声学 {:.1}，声码器 {:.1} ms",
        mean(|b| b.model.content),
        mean(|b| b.model.index),
        mean(|b| b.model.pitch),
        mean(|b| b.model.acoustic),
        mean(|b| b.model.vocoder),
    );
    println!(
        "  音高细分：梅尔谱 {:.1}，网络 {:.1}，循环层 {:.1}，解码 {:.1} ms",
        mean(|b| b.model.pitch_parts.mel),
        mean(|b| b.model.pitch_parts.network),
        mean(|b| b.model.pitch_parts.cpu),
        mean(|b| b.model.pitch_parts.decode),
    );
    println!(
        "端到端延迟（不含声卡）：约 {:.0} ms = 攒一块 {block_ms:.0} + 换声 {p95:.0} + 播放缓冲 {margin_ms:.0} + 对齐拼接 {delay_ms:.0}",
        block_ms + p95 + margin_ms + delay_ms
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_pick_from_the_sorted_values() {
        let values = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!((percentile(&values, 0.5), percentile(&values, 0.95), percentile(&values, 0.0)), (3.0, 5.0, 1.0));
    }
}
