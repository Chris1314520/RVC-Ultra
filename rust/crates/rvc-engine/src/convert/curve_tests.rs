//! The JSON was generated from the workbench's own prepare_pitch and
//! pitch_with_overrides methods with synthetic, already shifted frequencies.
//! No Python, real voice or audio device is involved in this regression test.
use super::{SAMPLE_RATE, WINDOW, check_curve};
use rvc_core::post::{Pitch, PitchCurve, coarse_from_f0};
use serde_json::Value;

#[test]
fn workbench_curve_oracle() {
    let fixture: Value = serde_json::from_str(include_str!("workbench_curve_oracle.json")).unwrap();
    assert_eq!(fixture["frames_per_second"], SAMPLE_RATE / WINDOW);
    let pad = fixture["padding_frames"].as_u64().unwrap() as usize;
    let frames = fixture["unpadded_frames"].as_u64().unwrap() as usize;
    let end = pad + frames;
    let cases = fixture["cases"].as_object().unwrap();
    assert_eq!(cases.len(), 12);
    for (name, case) in cases {
        let curve = case["curve"].as_str().map(str::parse::<PitchCurve>).transpose();
        let admissible = curve
            .as_ref()
            .is_ok_and(|c| check_curve(case["f0"].as_bool().unwrap(), c.as_ref()).is_ok());
        assert_eq!(admissible, case["accepted"].as_bool().unwrap(), "{name}");
        if !admissible {
            println!("{name}: rejected as expected");
            continue;
        }
        let stock: Vec<f64> = serde_json::from_value(case["stock"].clone()).unwrap();
        let expected: Vec<f64> = serde_json::from_value(case["hz"].clone()).unwrap();
        let expected_coarse: Vec<i64> = serde_json::from_value(case["coarse"].clone()).unwrap();
        let mut hz = vec![110.; pad + end + 1]; // includes the extra RMVPE frame
        hz[pad..end].copy_from_slice(&stock);
        let pitch = match curve.unwrap() {
            Some(c) => c.overlay(&mut hz, pad + end, pad).unwrap(),
            None => Pitch {
                continuous: hz.iter().map(|&f| f as f32).collect(),
                coarse: coarse_from_f0(&hz),
            },
        };
        assert!(hz[..pad].iter().chain(&hz[end..]).all(|&f| f == 110.), "{name}");
        let changed: Vec<_> = hz[pad..end]
            .iter()
            .zip(&stock)
            .enumerate()
            .filter_map(|(i, (x, y))| (x != y).then_some(i))
            .collect();
        assert_eq!(case["keys_changed"], serde_json::json!(changed), "{name}");
        assert_eq!(&pitch.coarse[pad..end], &expected_coarse, "{name}");
        for (i, &f) in expected.iter().enumerate() {
            assert!((hz[pad + i] - f).abs() <= 1e-10, "{name} frame {i}");
            assert_eq!(
                pitch.continuous[pad + i].to_bits(),
                (f as f32).to_bits(),
                "{name} frame {i}"
            );
        }
        println!("{name}: {} frames, edited {changed:?}", expected.len());
    }
}
