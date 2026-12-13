//! A pickle reader for checkpoints. It never runs code: a `GLOBAL` becomes a name, and calling one
//! (`REDUCE`, `NEWOBJ`) becomes a [`Value::Call`] holding the name and the arguments, for the
//! caller to interpret (`torch._utils._rebuild_tensor_v2`, `collections.OrderedDict`). Unknown
//! opcodes are errors. Persistent ids (`BINPERSID`, how torch refers to tensor storages) become
//! [`Value::Persistent`].

use anyhow::{Context, Result, bail};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    /// Key-value pairs in insertion order.
    Dict(Vec<(Value, Value)>),
    /// `module.name`
    Global(String),
    /// A call of `func` with `args`, plus the state a later `BUILD` set on the result.
    Call { func: Box<Value>, args: Vec<Value>, state: Option<Box<Value>> },
    Persistent(Box<Value>),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(i64::from(*b)),
            _ => None,
        }
    }

    pub fn as_float(&self) -> Option<f64> {
        match self {
            Value::Float(f) => Some(*f),
            Value::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    /// Items of a tuple or a list.
    pub fn items(&self) -> Option<&[Value]> {
        match self {
            Value::Tuple(v) | Value::List(v) => Some(v),
            _ => None,
        }
    }

    /// A dict, or `collections.OrderedDict(...)` with its items.
    pub fn dict(&self) -> Option<&[(Value, Value)]> {
        match self {
            Value::Dict(d) => Some(d),
            Value::Call { func, state: Some(state), .. } if **func == Value::Global("collections.OrderedDict".into()) => state.dict(),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.dict()?.iter().find(|(k, _)| k.as_str() == Some(key)).map(|(_, v)| v)
    }
}

/// Reads one pickle (protocol 0-5 opcodes that checkpoints use).
pub fn load(data: &[u8]) -> Result<Value> {
    let mut vm = Machine { data, at: 0, stack: Vec::new(), marks: Vec::new(), memo: HashMap::new() };
    vm.run()
}

struct Machine<'a> {
    data: &'a [u8],
    at: usize,
    stack: Vec<Value>,
    marks: Vec<usize>,
    memo: HashMap<u32, Value>,
}

impl Machine<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let bytes = self.data.get(self.at..self.at + n).context("pickle truncated")?;
        self.at += n;
        Ok(bytes)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn line(&mut self) -> Result<String> {
        let end = self.data[self.at..].iter().position(|&c| c == b'\n').context("pickle truncated")?;
        let s = std::str::from_utf8(&self.data[self.at..self.at + end])?.to_string();
        self.at += end + 1;
        Ok(s)
    }

    fn string(&mut self, n: usize) -> Result<Value> {
        Ok(Value::Str(std::str::from_utf8(self.take(n)?)?.to_string()))
    }

    fn pop(&mut self) -> Result<Value> {
        self.stack.pop().context("pickle stack underflow")
    }

    fn top(&mut self) -> Result<&mut Value> {
        self.stack.last_mut().context("pickle stack underflow")
    }

    fn pop_mark(&mut self) -> Result<Vec<Value>> {
        let mark = self.marks.pop().context("pickle MARK missing")?;
        if mark > self.stack.len() {
            bail!("pickle MARK past the stack");
        }
        Ok(self.stack.split_off(mark))
    }

    fn memo_put(&mut self, key: u32) -> Result<()> {
        let value = self.stack.last().context("pickle stack underflow")?.clone();
        self.memo.insert(key, value);
        Ok(())
    }

    fn memo_get(&mut self, key: u32) -> Result<()> {
        let value = self.memo.get(&key).with_context(|| format!("pickle memo {key} missing"))?.clone();
        self.stack.push(value);
        Ok(())
    }

    fn set_items(&mut self, items: Vec<Value>) -> Result<()> {
        if items.len() % 2 != 0 {
            bail!("SETITEMS with an odd number of values");
        }
        let target = self.top()?;
        let dict = match target {
            Value::Dict(d) => d,
            Value::Call { state, .. } => {
                // OrderedDict(): items set after the call
                let state = state.get_or_insert_with(|| Box::new(Value::Dict(Vec::new())));
                match &mut **state {
                    Value::Dict(d) => d,
                    _ => bail!("SETITEMS on an object with non-dict state"),
                }
            }
            _ => bail!("SETITEMS on a non-dict"),
        };
        let mut it = items.into_iter();
        while let (Some(k), Some(v)) = (it.next(), it.next()) {
            dict.push((k, v));
        }
        Ok(())
    }

    fn append(&mut self, items: Vec<Value>) -> Result<()> {
        match self.top()? {
            Value::List(list) => list.extend(items),
            _ => bail!("APPEND on a non-list"),
        }
        Ok(())
    }

    fn run(&mut self) -> Result<Value> {
        loop {
            let op = self.u8()?;
            match op {
                0x80 => {
                    self.u8()?; // PROTO
                }
                0x95 => {
                    self.u64()?; // FRAME
                }
                b'.' => return self.pop(), // STOP
                b'(' => self.marks.push(self.stack.len()), // MARK
                b'0' => {
                    self.pop()?; // POP
                }
                b'1' => {
                    self.pop_mark()?; // POP_MARK
                }
                b'2' => {
                    let v = self.top()?.clone(); // DUP
                    self.stack.push(v);
                }
                b'}' => self.stack.push(Value::Dict(Vec::new())),
                b']' => self.stack.push(Value::List(Vec::new())),
                b')' => self.stack.push(Value::Tuple(Vec::new())),
                b't' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::Tuple(items));
                }
                b'l' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::List(items));
                }
                b'd' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::Dict(Vec::new()));
                    self.set_items(items)?;
                }
                0x85..=0x87 => {
                    let n = usize::from(op - 0x84); // TUPLE1..3
                    if self.stack.len() < n {
                        bail!("pickle stack underflow");
                    }
                    let items = self.stack.split_off(self.stack.len() - n);
                    self.stack.push(Value::Tuple(items));
                }
                b's' => {
                    let v = self.pop()?; // SETITEM
                    let k = self.pop()?;
                    self.set_items(vec![k, v])?;
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    self.set_items(items)?;
                }
                b'a' => {
                    let v = self.pop()?;
                    self.append(vec![v])?;
                }
                b'e' => {
                    let items = self.pop_mark()?;
                    self.append(items)?;
                }
                b'J' => {
                    let v = self.u32()? as i32;
                    self.stack.push(Value::Int(i64::from(v)));
                }
                b'K' => {
                    let v = self.u8()?;
                    self.stack.push(Value::Int(i64::from(v)));
                }
                b'M' => {
                    let v = self.u16()?;
                    self.stack.push(Value::Int(i64::from(v)));
                }
                0x8a => {
                    // LONG1: little-endian two's complement
                    let n = usize::from(self.u8()?);
                    let bytes = self.take(n)?;
                    if n > 8 {
                        bail!("integer wider than 64 bits");
                    }
                    let mut v: i64 = 0;
                    for (i, &byte) in bytes.iter().enumerate() {
                        v |= i64::from(byte) << (8 * i);
                    }
                    if n > 0 && n < 8 && bytes[n - 1] & 0x80 != 0 {
                        v -= 1 << (8 * n);
                    }
                    self.stack.push(Value::Int(v));
                }
                b'I' => {
                    let line = self.line()?; // INT (protocol 0), also 00/01 for booleans
                    self.stack.push(match line.as_str() {
                        "00" => Value::Bool(false),
                        "01" => Value::Bool(true),
                        s => Value::Int(s.parse()?),
                    });
                }
                b'G' => {
                    let v = f64::from_be_bytes(self.take(8)?.try_into()?);
                    self.stack.push(Value::Float(v));
                }
                b'N' => self.stack.push(Value::None),
                0x88 => self.stack.push(Value::Bool(true)),
                0x89 => self.stack.push(Value::Bool(false)),
                b'X' => {
                    let n = self.u32()? as usize;
                    let s = self.string(n)?;
                    self.stack.push(s);
                }
                0x8c => {
                    let n = usize::from(self.u8()?);
                    let s = self.string(n)?;
                    self.stack.push(s);
                }
                0x8d => {
                    let n = usize::try_from(self.u64()?)?;
                    let s = self.string(n)?;
                    self.stack.push(s);
                }
                b'T' => {
                    let n = self.u32()? as usize; // BINSTRING (protocol 2 str)
                    let s = self.string(n)?;
                    self.stack.push(s);
                }
                b'U' => {
                    let n = usize::from(self.u8()?);
                    let s = self.string(n)?;
                    self.stack.push(s);
                }
                b'B' => {
                    let n = self.u32()? as usize;
                    let b = self.take(n)?.to_vec();
                    self.stack.push(Value::Bytes(b));
                }
                b'C' => {
                    let n = usize::from(self.u8()?);
                    let b = self.take(n)?.to_vec();
                    self.stack.push(Value::Bytes(b));
                }
                b'c' => {
                    let module = self.line()?; // GLOBAL
                    let name = self.line()?;
                    self.stack.push(Value::Global(format!("{module}.{name}")));
                }
                0x93 => {
                    let name = self.pop()?; // STACK_GLOBAL
                    let module = self.pop()?;
                    match (module, name) {
                        (Value::Str(m), Value::Str(n)) => self.stack.push(Value::Global(format!("{m}.{n}"))),
                        _ => bail!("STACK_GLOBAL needs two strings"),
                    }
                }
                b'q' => {
                    let k = u32::from(self.u8()?);
                    self.memo_put(k)?;
                }
                b'r' => {
                    let k = self.u32()?;
                    self.memo_put(k)?;
                }
                0x94 => {
                    let k = self.memo.len() as u32; // MEMOIZE
                    self.memo_put(k)?;
                }
                b'h' => {
                    let k = u32::from(self.u8()?);
                    self.memo_get(k)?;
                }
                b'j' => {
                    let k = self.u32()?;
                    self.memo_get(k)?;
                }
                b'R' => {
                    let args = self.pop()?; // REDUCE
                    let func = self.pop()?;
                    let args = match args {
                        Value::Tuple(a) => a,
                        _ => bail!("REDUCE arguments are not a tuple"),
                    };
                    self.stack.push(Value::Call { func: Box::new(func), args, state: None });
                }
                0x81 => {
                    let args = self.pop()?; // NEWOBJ
                    let class = self.pop()?;
                    let args = match args {
                        Value::Tuple(a) => a,
                        _ => bail!("NEWOBJ arguments are not a tuple"),
                    };
                    self.stack.push(Value::Call { func: Box::new(class), args, state: None });
                }
                b'b' => {
                    let new_state = self.pop()?; // BUILD
                    match self.top()? {
                        Value::Call { state, .. } => *state = Some(Box::new(new_state)),
                        _ => bail!("BUILD on a value that is not an object"),
                    }
                }
                b'Q' => {
                    let pid = self.pop()?; // BINPERSID
                    self.stack.push(Value::Persistent(Box::new(pid)));
                }
                other => bail!("unsupported pickle opcode 0x{other:02x} at byte {}", self.at - 1),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_protocol_2_dict() {
        // pickle.dumps({"a": 1, "b": [1.5, None, True], "c": (-2, 70000)}, protocol=2)
        let data = b"\x80\x02}q\x00(X\x01\x00\x00\x00aq\x01K\x01X\x01\x00\x00\x00bq\x02]q\x03(G?\xf8\x00\x00\x00\x00\x00\x00N\x88eX\x01\x00\x00\x00cq\x04J\xfe\xff\xff\xffJp\x11\x01\x00\x86q\x05u.";
        let v = load(data).unwrap();
        assert_eq!(v.get("a"), Some(&Value::Int(1)));
        assert_eq!(v.get("b").unwrap().items().unwrap(), &[Value::Float(1.5), Value::None, Value::Bool(true)]);
        assert_eq!(v.get("c").unwrap().items().unwrap(), &[Value::Int(-2), Value::Int(70000)]);
    }

    #[test]
    fn calls_are_recorded_not_run() {
        // pickle.dumps(collections.OrderedDict(x=1), protocol=2)
        let data = b"\x80\x02ccollections\nOrderedDict\nq\x00)Rq\x01X\x01\x00\x00\x00xq\x02K\x01s.";
        let v = load(data).unwrap();
        assert_eq!(v.get("x"), Some(&Value::Int(1)));
    }

    #[test]
    fn unknown_opcodes_are_errors() {
        assert!(load(b"\x80\x02\xff.").is_err());
    }
}
