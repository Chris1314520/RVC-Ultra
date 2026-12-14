//! Small ONNX writer for one pinned architecture. Inline scalars and shapes,
//! put tensors in a single memory-backed external initializer. No pickle execution,
//! model exporter, temporary weight files or Python installation.
use super::*;
use half::f16;
use rvc_voice::{checkpoint::rebuild_tensor, pickle, zip::Archive};
use std::collections::BTreeMap;

type Bytes = Vec<u8>;
fn varint(v: &mut Bytes, mut n: u64) {
    while n >= 128 {
        v.push((n as u8) | 128);
        n >>= 7;
    }
    v.push(n as u8);
}
fn int(v: &mut Bytes, tag: u64, x: i64) {
    varint(v, tag << 3);
    varint(v, x as u64);
}
fn data(v: &mut Bytes, tag: u64, x: impl AsRef<[u8]>) {
    let x = x.as_ref();
    varint(v, tag << 3 | 2);
    varint(v, x.len() as u64);
    v.extend(x);
}
fn attribute(name: &str, x: i64) -> Bytes {
    let mut a = vec![];
    data(&mut a, 1, name);
    int(&mut a, 20, 2);
    int(&mut a, 3, x);
    a
}
fn list(name: &str, values: &[i64]) -> Bytes {
    let mut a = vec![];
    data(&mut a, 1, name);
    int(&mut a, 20, 7);
    for &i in values {
        int(&mut a, 8, i);
    }
    a
}
fn io(name: &str) -> Bytes {
    let mut shape = vec![];
    let mut time = vec![];
    data(&mut time, 2, "frames");
    data(&mut shape, 1, time);
    let mut dim = vec![];
    int(&mut dim, 1, 4100);
    data(&mut shape, 1, dim);
    let mut tensor = vec![];
    int(&mut tensor, 1, 1);
    data(&mut tensor, 2, shape);
    let mut ty = vec![];
    data(&mut ty, 1, tensor);
    let mut value = vec![];
    data(&mut value, 1, name);
    data(&mut value, 2, ty);
    value
}
#[derive(Default)]
struct Net {
    g: Bytes,
    weights: Bytes,
    id: u32,
    cpu: bool,
}
impl Net {
    fn name(&mut self) -> String {
        self.id += 1;
        format!("v{}", self.id)
    }
    fn tensor(&mut self, name: &str, shape: &[usize], kind: i64, raw: &[u8]) {
        let mut t = vec![];
        for &d in shape {
            int(&mut t, 1, d as i64);
        }
        int(&mut t, 2, kind);
        data(&mut t, 8, name);
        if raw.len() >= 1024 {
            let offset = self.weights.len();
            int(&mut t, 14, 1);
            for (k, v) in [
                ("location", "weights.bin".into()),
                ("offset", offset.to_string()),
                ("length", raw.len().to_string()),
            ] {
                let mut entry = vec![];
                data(&mut entry, 1, k);
                data(&mut entry, 2, v);
                data(&mut t, 13, entry);
            }
            self.weights.extend_from_slice(raw);
        } else {
            data(&mut t, 9, raw);
        }
        data(&mut self.g, 5, t);
    }
    fn ints(&mut self, v: &[i64]) -> String {
        let name = self.name();
        self.tensor(
            &name,
            &[v.len()],
            7,
            &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Bytes>(),
        );
        name
    }
    fn float(&mut self, v: f32) -> String {
        let name = self.name();
        self.tensor(&name, &[], 1, &v.to_le_bytes());
        name
    }
    fn opn(&mut self, op: &str, ins: &[&str], attrs: &[Bytes], count: usize) -> Vec<String> {
        let mut n = vec![];
        for &s in ins {
            data(&mut n, 1, s);
        }
        let out: Vec<_> = (0..count).map(|_| self.name()).collect();
        for s in &out {
            data(&mut n, 2, s);
        }
        if let Some(ms) = op.strip_prefix("ms.") {
            data(&mut n, 7, "com.microsoft");
            data(&mut n, 4, ms);
        } else {
            data(&mut n, 4, op);
        }
        for a in attrs {
            data(&mut n, 5, a);
        }
        data(&mut self.g, 1, n);
        out
    }
    fn op(&mut self, op: &str, ins: &[&str], attrs: &[Bytes]) -> String {
        self.opn(op, ins, attrs, 1).pop().unwrap()
    }
    fn cast(&mut self, x: &str, to: i64) -> String {
        if self.cpu {
            return x.into();
        }
        self.op("Cast", &[x], &[attribute("to", to)])
    }
    fn shape(&mut self, x: &str, shape: &[i64]) -> String {
        let dims = self.ints(shape);
        self.op("Reshape", &[x, &dims], &[])
    }
    fn split(&mut self, x: &str, axis: i64, sizes: &[i64]) -> Vec<String> {
        let sizes_name = self.ints(sizes);
        self.opn(
            "Split",
            &[x, &sizes_name],
            &[attribute("axis", axis)],
            sizes.len(),
        )
    }
    fn linear(&mut self, x: &str, key: &str, bias: bool) -> String {
        let w = self.op("Transpose", &[&format!("{key}.weight")], &[]);
        let a = self.op("MatMul", &[x, &w], &[]);
        if bias {
            self.op("Add", &[&a, &format!("{key}.bias")], &[])
        } else {
            a
        }
    }
    // Normalize in f32. Gamma already includes sqrt(feature_width).
    fn norm(&mut self, x: &str, key: &str, input: bool) -> String {
        let x = if input { x.to_owned() } else { self.cast(x, 1) };
        let len = self.op("ReduceL2", &[&x], &[list("axes", &[-1])]);
        let eps = self.float(1e-12);
        let len = self.op("Max", &[&len, &eps], &[]);
        let scaled = self.op("Div", &[&x, &len], &[]);
        let y = self.op("Mul", &[&scaled, &format!("{key}.gamma")], &[]);
        self.cast(&y, 10)
    }
    fn transformer(&mut self, x: &str, k: &str, axis: usize) -> String {
        let x = self.op("Transpose", &[x], &[list("perm", &[1, 0, 2])]);
        let key = format!("{k}.0");
        let a = self.norm(&x, &format!("{key}.norm"), false);
        let qkv = self.linear(&a, &format!("{key}.to_qkv"), false);
        let parts = self.split(&qkv, 2, &[512, 512, 512]);
        let mut rotated = Vec::new();
        for part in &parts[..2] {
            rotated.push(self.op(
                "ms.RotaryEmbedding",
                &[part, "pos", &format!("cos{axis}"), &format!("sin{axis}")],
                &[
                    attribute("interleaved", 1),
                    attribute("num_heads", 8),
                    attribute("rotary_embedding_dim", 64),
                ],
            ));
        }
        let h = self.op(
            "ms.MultiHeadAttention",
            &[&rotated[0], &rotated[1], &parts[2]],
            &[attribute("num_heads", 8)],
        );
        let gates = self.linear(&a, &format!("{key}.to_gates"), true);
        let gates = self.op("Sigmoid", &[&gates], &[]);
        let gates = self.shape(&gates, &[0, 0, 8, 1]);
        let h = self.shape(&h, &[0, 0, 8, 64]);
        let h = self.op("Mul", &[&h, &gates], &[]);
        let h = self.shape(&h, &[0, 0, 512]);
        let y = self.linear(&h, &format!("{key}.to_out.0"), false);
        let x = self.op("Add", &[&x, &y], &[]);
        let f = self.norm(&x, &format!("{k}.1.net.0"), false);
        let f = self.linear(&f, &format!("{k}.1.net.1"), true);
        let f = self.op("ms.Gelu", &[&f], &[]);
        let f = self.linear(&f, &format!("{k}.1.net.4"), true);
        self.op("Add", &[&x, &f], &[])
    }
    fn build(mut self, widths: &[i64]) -> (Bytes, Bytes) {
        data(&mut self.g, 2, "bs317");
        data(&mut self.g, 11, io("spectra"));
        self.tensor("pos", &[1], 7, &0i64.to_le_bytes());
        let parts = self.split("spectra", 1, widths);
        let mut bands = Vec::new();
        for (i, p) in parts.iter().enumerate() {
            let key = format!("band_split.to_features.{i}");
            let y = self.norm(p, &format!("{key}.0"), true);
            bands.push(self.linear(&y, &format!("{key}.1"), true));
        }
        let mut x = self.op(
            "Concat",
            &bands.iter().map(String::as_str).collect::<Vec<_>>(),
            &[attribute("axis", 1)],
        );
        x = self.shape(&x, &[-1, 62, 512]);
        for layer in 0..12 {
            for a in 0..2 {
                x = self.transformer(&x, &format!("layers.{layer}.{a}.layers.0"), a);
            }
        }
        let x = self.norm(&x, "final_norm", false);
        let bands = self.split(&x, 1, &[1; 62]);
        let mut masks = vec![];
        for (i, b) in bands.iter().enumerate() {
            let k = format!("mask_estimators.0.to_freqs.{i}.0");
            let b = self.shape(b, &[-1, 512]);
            let m = self.linear(&b, &format!("{k}.0"), true);
            let m = self.op("Tanh", &[&m], &[]);
            let m = self.linear(&m, &format!("{k}.2"), true);
            let pair = self.split(&m, 1, &[widths[i]; 2]);
            let gate = self.op("Sigmoid", &[&pair[1]], &[]);
            masks.push(self.op("Mul", &[&pair[0], &gate], &[]));
        }
        let mask = self.op(
            "Concat",
            &masks.iter().map(String::as_str).collect::<Vec<_>>(),
            &[attribute("axis", 1)],
        );
        let mask = self.cast(&mask, 1);
        data(&mut self.g, 12, io(&mask));
        let mut model = vec![];
        int(&mut model, 1, 8);
        for (domain, version) in [("", 17), ("com.microsoft", 1)] {
            let mut ops = vec![];
            data(&mut ops, 1, domain);
            int(&mut ops, 2, version);
            data(&mut model, 8, ops);
        }
        data(&mut model, 7, self.g);
        (model, self.weights)
    }
}

pub(super) fn model(path: &Path, cpu: bool) -> Result<(Bytes, Bytes)> {
    let bytes = checked(
        path,
        319754015,
        "414b7ea8e3f57485282886f0bae273a898e02b9ca14524cdefa0fb9f5784e4d1",
    )?;
    let zip = Archive::new(bytes)?;
    let name = zip
        .names()
        .find(|n| n.ends_with("data.pkl"))
        .context("模型格式不符")?;
    let root = pickle::load(zip.get(name).unwrap())?;
    let dict = root.dict().context("weights")?;
    ensure!(dict.len() == 699, "模型张量数量异常");
    let mut net = Net {
        cpu,
        weights: Vec::with_capacity(if cpu { 640_000_000 } else { 320_000_000 }),
        ..Default::default()
    };
    let mut widths = BTreeMap::new();
    for (key, value) in dict {
        let key = key.as_str().context("tensor name")?;
        let t = rebuild_tensor(value, &zip, name.trim_end_matches("data.pkl"))?;
        if key.ends_with(".rotary_embed.freqs") {
            if key.starts_with("layers.0.") {
                let axis = key.split('.').nth(2).unwrap();
                let f = t.to_f32()?;
                for func in ["cos", "sin"] {
                    let mut raw = vec![];
                    for p in 0..801 {
                        for w in &f {
                            let a = p as f32 * w;
                            let v = if func == "cos" { a.cos() } else { a.sin() };
                            if cpu {
                                raw.extend(v.to_le_bytes());
                            } else {
                                raw.extend(f16::from_f32(v).to_le_bytes());
                            }
                        }
                    }
                    net.tensor(
                        &format!("{func}{axis}"),
                        &[801, 32],
                        if cpu { 1 } else { 10 },
                        &raw,
                    );
                }
            }
        } else if key.ends_with(".gamma") || cpu {
            if key.starts_with("band_split.") && key.ends_with(".gamma") {
                let i = key.split('.').nth(2).unwrap().parse::<usize>()?;
                widths.insert(i, t.shape[0] as i64);
            }
            let scale = if key.ends_with(".gamma") {
                (t.shape[0] as f32).sqrt()
            } else {
                1.
            };
            let raw = t
                .to_f32()?
                .into_iter()
                .flat_map(|v| (v * scale).to_le_bytes())
                .collect::<Bytes>();
            net.tensor(key, &t.shape, 1, &raw);
        } else {
            ensure!(t.dtype == rvc_voice::DType::F16, "模型精度异常");
            net.tensor(key, &t.shape, 10, &t.data);
        }
    }
    drop(zip);
    let widths = widths.into_values().collect::<Vec<_>>();
    ensure!(
        widths.len() == 62 && widths.iter().sum::<i64>() == 4100,
        "频带尺寸异常"
    );
    Ok(net.build(&widths))
}
