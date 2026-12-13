//! `filter` and `post` against golden vectors made by `tools/py/golden_post.py`
//! (SciPy / NumPy / librosa / torch running RVC-Ultra's own functions).
//!
//! Each test prints the largest error it measured (`cargo test -- --nocapture`);
//! the assertions are the tolerances stated next to them.

use rvc_core::filter::{self, HIGHPASS_A, HIGHPASS_B, HIGHPASS_PADLEN, HIGHPASS_ZI};
use rvc_core::post;
use std::fs;
use std::path::PathBuf;

// --------------------------------------------------------------------------- fixtures

/// Just enough JSON for the manifest.
#[derive(Debug, Clone)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> &Json {
        match self {
            Json::Obj(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v).unwrap_or_else(|| panic!("no key {key}")),
            _ => panic!("not an object looking for {key}"),
        }
    }
    fn arr(&self) -> &[Json] {
        match self {
            Json::Arr(v) => v,
            _ => panic!("not an array"),
        }
    }
    fn str(&self) -> &str {
        match self {
            Json::Str(s) => s,
            other => panic!("not a string: {other:?}"),
        }
    }
    fn f64(&self) -> f64 {
        match self {
            Json::Num(n) => *n,
            other => panic!("not a number: {other:?}"),
        }
    }
    fn usize(&self) -> usize {
        self.f64() as usize
    }
    fn bool(&self) -> bool {
        match self {
            Json::Bool(b) => *b,
            other => panic!("not a bool: {other:?}"),
        }
    }
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn value(&mut self) -> Json {
        self.ws();
        match self.s[self.i] {
            b'{' => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.ws();
                    if self.s[self.i] == b'}' {
                        self.i += 1;
                        return Json::Obj(items);
                    }
                    if self.s[self.i] == b',' {
                        self.i += 1;
                        continue;
                    }
                    let key = self.string();
                    self.ws();
                    assert_eq!(self.s[self.i], b':');
                    self.i += 1;
                    items.push((key, self.value()));
                }
            }
            b'[' => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.ws();
                    if self.s[self.i] == b']' {
                        self.i += 1;
                        return Json::Arr(items);
                    }
                    if self.s[self.i] == b',' {
                        self.i += 1;
                        continue;
                    }
                    items.push(self.value());
                }
            }
            b'"' => Json::Str(self.string()),
            b't' => {
                self.i += 4;
                Json::Bool(true)
            }
            b'f' => {
                self.i += 5;
                Json::Bool(false)
            }
            b'n' => {
                self.i += 4;
                Json::Null
            }
            _ => {
                let start = self.i;
                while self.i < self.s.len() && matches!(self.s[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    self.i += 1;
                }
                Json::Num(std::str::from_utf8(&self.s[start..self.i]).unwrap().parse().unwrap())
            }
        }
    }
    fn string(&mut self) -> String {
        assert_eq!(self.s[self.i], b'"');
        self.i += 1;
        let mut out = Vec::new();
        while self.s[self.i] != b'"' {
            if self.s[self.i] == b'\\' {
                self.i += 1;
                match self.s[self.i] {
                    b'n' => out.push(b'\n'),
                    b't' => out.push(b'\t'),
                    b'u' => {
                        let code = u32::from_str_radix(std::str::from_utf8(&self.s[self.i + 1..self.i + 5]).unwrap(), 16).unwrap();
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(char::from_u32(code).unwrap_or('?').encode_utf8(&mut buf).as_bytes());
                        self.i += 4;
                    }
                    c => out.push(c),
                }
            } else {
                out.push(self.s[self.i]);
            }
            self.i += 1;
        }
        self.i += 1;
        String::from_utf8(out).unwrap()
    }
}

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join("post")
}

fn manifest() -> Json {
    let text = fs::read(dir().join("manifest.json")).expect("run tools/py/golden_post.py first");
    Parser { s: &text, i: 0 }.value()
}

/// Python's `float.hex()` back to the exact double.
fn hex_f64(s: &str) -> f64 {
    let (neg, s) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s),
    };
    let s = s.strip_prefix("0x").expect("hex float");
    let (mant, exp) = s.split_once('p').expect("exponent");
    let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
    let digits = u64::from_str_radix(&format!("{int}{frac}"), 16).unwrap();
    let e: i32 = exp.parse().unwrap();
    let v = digits as f64 * 2f64.powi(e - 4 * frac.len() as i32);
    if neg { -v } else { v }
}

fn bytes(entry: &Json, dtype: &str) -> Vec<u8> {
    assert_eq!(entry.get("dtype").str(), dtype, "fixture dtype");
    let raw = fs::read(dir().join(entry.get("file").str())).unwrap();
    assert_eq!(raw.len(), entry.get("len").usize() * if dtype.ends_with("64") { 8 } else { 4 });
    raw
}

fn f32s(entry: &Json) -> Vec<f32> {
    bytes(entry, "f32").chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn f64s(entry: &Json) -> Vec<f64> {
    bytes(entry, "f64").chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}
fn i32s(entry: &Json) -> Vec<i64> {
    bytes(entry, "i32").chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect()
}

// --------------------------------------------------------------------------- measuring

/// Largest absolute error over the largest reference magnitude (never below `floor`).
fn peak_rel(got: &[f64], want: &[f64], floor: f64) -> f64 {
    assert_eq!(got.len(), want.len(), "length");
    let peak = want.iter().fold(floor, |m, v| m.max(v.abs()));
    got.iter().zip(want).fold(0.0f64, |m, (g, w)| m.max((g - w).abs())) / peak
}

/// Largest |got - want| / (|want| + tiny * peak): element-wise relative error that does not blow
/// up where the reference crosses zero.
fn elem_rel(got: &[f64], want: &[f64], tiny: f64) -> f64 {
    let peak = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    got.iter().zip(want).fold(0.0f64, |m, (g, w)| m.max((g - w).abs() / (w.abs() + tiny * peak + f64::MIN_POSITIVE)))
}

fn max_ulps_f32(got: &[f32], want: &[f32]) -> i64 {
    assert_eq!(got.len(), want.len(), "length");
    got.iter()
        .zip(want)
        .map(|(g, w)| {
            // Map the float32 bit patterns to a monotonic integer line.
            let key = |x: f32| {
                let b = x.to_bits() as i32;
                if b < 0 { i32::MIN.wrapping_sub(b) as i64 } else { b as i64 }
            };
            (key(*g) - key(*w)).abs()
        })
        .max()
        .unwrap_or(0)
}

// --------------------------------------------------------------------------- filter

#[test]
fn highpass_coefficients_are_scipys_bit_for_bit() {
    let m = manifest();
    let c = m.get("constants");
    let hex = |k: &str| c.get(k).arr().iter().map(|v| hex_f64(v.str())).collect::<Vec<_>>();
    assert_eq!(hex("butter_b"), HIGHPASS_B);
    assert_eq!(hex("butter_a"), HIGHPASS_A);
    assert_eq!(hex("lfilter_zi"), HIGHPASS_ZI);
    assert_eq!(c.get("padlen").usize(), HIGHPASS_PADLEN);
}

/// Peak-relative tolerance for the filter.
const HIGHPASS_TOL: f64 = 1e-9;

#[test]
fn highpass_matches_scipy_filtfilt() {
    let m = manifest();
    let (mut worst_peak, mut worst_elem, mut compared) = (0.0f64, 0.0f64, 0);
    for case in m.get("highpass").arr() {
        let name = case.get("name").str();
        let input = f32s(case.get("input"));
        let got = filter::highpass(&input);
        if case.get("expect_error").bool() {
            assert!(got.is_none(), "{name}: SciPy raises, Rust must return None");
            continue;
        }
        let got = got.unwrap_or_else(|| panic!("{name}: unexpected None"));
        let want = f64s(case.get("output"));
        let p = peak_rel(&got, &want, 1e-300);
        // Silence and tiny amplitudes: compare against a floor so 0/0 noise does not count.
        let e = elem_rel(&got, &want, 1e-6);
        eprintln!("highpass {name:<10} n={:<6} peak-rel {p:.2e}  elem-rel(1e-6 floor) {e:.2e}", input.len());
        assert!(p <= HIGHPASS_TOL, "{name}: peak-relative error {p:e}");
        worst_peak = worst_peak.max(p);
        worst_elem = worst_elem.max(e);
        compared += 1;
    }
    eprintln!("highpass: {compared} cases, worst peak-rel {worst_peak:.2e}, worst elem-rel {worst_elem:.2e}");
    assert!(compared >= 15);
}

#[test]
fn reflect_pad_matches_numpy_exactly() {
    let m = manifest();
    let mut compared = 0;
    for case in m.get("reflect_pad").arr() {
        let name = case.get("name").str();
        let x = f64s(case.get("x"));
        let (l, r) = (case.get("left").usize(), case.get("right").usize());
        let got = filter::reflect_pad(&x, l, r);
        if case.get("expect_error").bool() {
            // NumPy raises for an empty signal that must be extended; Rust returns it empty.
            assert!(got.is_empty(), "{name}");
            continue;
        }
        assert_eq!(got, f64s(case.get("output")), "{name}");
        compared += 1;
    }
    eprintln!("reflect_pad: {compared} cases bit-identical");
    assert!(compared >= 15);
}

// --------------------------------------------------------------------------- f0

#[test]
fn f0_mel_constants_agree_with_numpy() {
    let m = manifest();
    let c = m.get("constants");
    let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
    let (lo, hi) = (hex_f64(c.get("f0_mel_min").str()), hex_f64(c.get("f0_mel_max").str()));
    eprintln!("f0_mel_min: rust {:e} numpy {:e} (diff {:e}); f0_mel_max: rust {:e} numpy {:e} (diff {:e})", mel(50.0), lo, mel(50.0) - lo, mel(1100.0), hi, mel(1100.0) - hi);
    assert_eq!(mel(post::F0_MIN), lo);
    assert_eq!(mel(post::F0_MAX), hi);
}

#[test]
fn f0_postprocessing_matches_get_f0() {
    let m = manifest();
    let (mut cases, mut frames, mut coarse_mismatch) = (0, 0usize, 0usize);
    let (mut worst_interp, mut worst_bak_ulps) = (0.0f64, 0i64);
    for case in m.get("f0").arr() {
        let name = case.get("name").str();
        let raw = f64s(case.get("f0"));
        let key = case.get("up_key").f64();

        let mut interp = raw.clone();
        post::interpolate_unvoiced(&mut interp);
        let want_interp = f64s(case.get("interp"));
        let interp_err = interp.iter().zip(&want_interp).fold(0.0f64, |m, (a, b)| m.max((a - b).abs() / b.abs().max(1e-300)));
        worst_interp = worst_interp.max(interp_err);
        assert_eq!(interp, want_interp, "{name}: interpolation must be bit-identical");

        let got = post::process_f0(&raw, key);
        let want_coarse = i32s(case.get("coarse"));
        let want_bak = f32s(case.get("f0bak"));
        let bad: Vec<usize> = (0..want_coarse.len()).filter(|&i| got.coarse[i] != want_coarse[i]).collect();
        if !bad.is_empty() {
            let i = bad[0];
            eprintln!("f0 {name}: {} coarse mismatches, first at {i}: f0 {} rust {} numpy {}", bad.len(), raw[i], got.coarse[i], want_coarse[i]);
        }
        coarse_mismatch += bad.len();
        assert_eq!(got.coarse.len(), want_coarse.len(), "{name}");
        let ulps = max_ulps_f32(&got.continuous, &want_bak);
        worst_bak_ulps = worst_bak_ulps.max(ulps);
        eprintln!("f0 {name:<22} frames {:<6} coarse mismatches {} f0bak max {ulps} ulp", raw.len(), bad.len());
        frames += raw.len();
        cases += 1;
    }
    eprintln!("f0: {cases} cases, {frames} frames; coarse mismatches {coarse_mismatch}; interp rel {worst_interp:.1e}; f0bak <= {worst_bak_ulps} ulp(f32)");
    assert_eq!(coarse_mismatch, 0, "integer coarse pitch must match exactly");
    assert_eq!(worst_bak_ulps, 0, "f0bak (float32) must match exactly");
}

// --------------------------------------------------------------------------- features

#[test]
fn upsample2x_matches_interpolate_exactly() {
    let m = manifest();
    for case in m.get("upsample2x").arr() {
        let dim = case.get("dim").usize();
        let got = post::upsample2x(&f32s(case.get("input")), dim);
        assert_eq!(got, f32s(case.get("output")), "{}", case.get("name").str());
    }
}

#[test]
fn protect_mix_matches_vc_exactly() {
    let m = manifest();
    for case in m.get("protect").arr() {
        let name = case.get("name").str();
        let dim = case.get("dim").usize();
        let got = post::protect_mix(
            &f32s(case.get("feats")),
            &f32s(case.get("feats0")),
            &f32s(case.get("pitchf")),
            case.get("protect").f64(),
            dim,
        )
        .unwrap();
        let want = f32s(case.get("output"));
        let ulps = max_ulps_f32(&got, &want);
        eprintln!("protect {name:<24} max {ulps} ulp");
        assert_eq!(got, want, "{name}");
    }
}

// --------------------------------------------------------------------------- change_rms

/// librosa's float32 rms: at most this many float32 ulps from the reference.
const RMS_MAX_ULPS: i64 = 1;

#[test]
fn rms_matches_librosa() {
    let m = manifest();
    let mut worst = 0;
    for case in m.get("rms").arr() {
        let name = case.get("name").str();
        let sr = case.get("sr").usize();
        let input = case.get("input");
        let want = f32s(case.get("output"));
        let got = if case.get("in_dtype").str() == "f64" {
            post::librosa_rms(&f64s(input), sr / 2 * 2, sr / 2)
        } else {
            post::librosa_rms(&f32s(input), sr / 2 * 2, sr / 2)
        };
        let ulps = max_ulps_f32(&got, &want);
        eprintln!("rms {name:<12} frames {:<3} max {ulps} ulp", want.len());
        worst = worst.max(ulps);
    }
    // numpy squares with a SIMD `powf(x, 2)` that is not correctly rounded (about 1 square in 10^4 is
    // 1 ulp off `x*x`), which Rust cannot reproduce; that can move a frame's mean by 1 ulp.
    assert!(worst <= RMS_MAX_ULPS, "worst {worst} ulp");
}

#[test]
fn linear_resize_matches_interpolate() {
    let m = manifest();
    let mut worst = 0;
    for case in m.get("linear").arr() {
        let name = case.get("name").str();
        let got = post::linear_resize(&f32s(case.get("input")), case.get("out_len").usize());
        let want = f32s(case.get("output"));
        let ulps = max_ulps_f32(&got, &want);
        eprintln!("linear {name:<10} out {:<6} max {ulps} ulp", want.len());
        worst = worst.max(ulps);
    }
    assert_eq!(worst, 0, "linear interpolation must be bit-identical");
}

/// `change_rms` output: at most this many float32 ulps (1 ulp = 1.2e-7 relative) from the reference.
const CHANGE_RMS_MAX_ULPS: i64 = 3;

#[test]
fn change_rms_matches_pipeline() {
    let m = manifest();
    let mut worst = 0;
    for case in m.get("change_rms").arr() {
        let name = case.get("name").str();
        let (sr1, sr2) = (case.get("sr1").usize(), case.get("sr2").usize());
        let got = post::change_rms(&f64s(case.get("data1")), sr1, &f32s(case.get("data2")), sr2, case.get("rate").f64()).unwrap();
        let want = f32s(case.get("output"));
        let ulps = max_ulps_f32(&got, &want);
        let rel = elem_rel(&got.iter().map(|&v| v as f64).collect::<Vec<_>>(), &want.iter().map(|&v| v as f64).collect::<Vec<_>>(), 1e-6);
        eprintln!("change_rms {name:<14} n={:<6} max {ulps} ulp, elem-rel {rel:.2e}", want.len());
        worst = worst.max(ulps);
    }
    eprintln!("change_rms: worst {worst} ulp");
    assert!(worst <= CHANGE_RMS_MAX_ULPS, "worst {worst} ulp");
}
