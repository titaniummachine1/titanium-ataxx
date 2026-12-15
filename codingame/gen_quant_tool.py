#!/usr/bin/env python3
"""Generate quant_bench.rs: mixed-precision quantization bench for TrackB (B3/B4) nets.

Modules board/pat3/nnfeat/tnn5 verbatim (cfg(test) stripped, same as gen_bot.py).
Bench main: quantize per policy (bits per tensor + optional per-row overrides CSV),
dequantize -> serialize variant .tnn -> parse -> forward_f32 vs raw baseline on sampled
.tdat boards; writes packed ship-format stream; prints metrics JSON.
Usage: quant_bench <tnn> <tdat> <policy.json> <packed_out> <nboards> [overrides.csv]
Ship format v2, per tensor: [row-bit codes 3 bits/row packed][scales f16le/row (0 if
passthrough)][one LSB-first bitstream: per row either raw f32 bits (32), i8 levels
padded to 8, or offset levels at `bits` width]. Row-bit code map: 2->0,3->1,4->2,5->3,
6->4,8->5,32->6. Scales: per-row f16 of max|row|/q, q=2^(b-1)-1 (127 for 8 bits).
"""
import pathlib, sys

ROOT = pathlib.Path(r"C:\gitProjects\codigame-ataxx")
SRC = ROOT / "crates" / "titanium" / "src"
OUT = ROOT / "codingame" / "quant_bench.rs"
sys.path.insert(0, str(ROOT / "codingame"))
from gen_bot import strip_cfg_test  # noqa: E402

BENCH_MAIN = r'''
// ===================== quant bench main (generated tool) =====================
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom, Write};

struct Spec { name: &'static str, rows: usize, cols: usize }

fn u32le(d: &[u8], o: usize) -> usize { u32::from_le_bytes(d[o..o + 4].try_into().unwrap()) as usize }

fn pol_get(text: &str, name: &str) -> u32 {
    let needle = format!("\"{}\"", name);
    if let Some(i) = text.find(&needle) {
        let rest = &text[i + needle.len()..];
        if let Some(c) = rest.find(':') {
            let num: String = rest[c + 1..].chars().skip_while(|ch| !ch.is_ascii_digit()).take_while(|ch| ch.is_ascii_digit()).collect();
            if let Ok(v) = num.parse() { return v; }
        }
    }
    4
}

fn to_half(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = (b >> 16) & 0x8000;
    let exp = ((b >> 23) & 0xff) as i32 - 127;
    let mant = b & 0x7f_ffff;
    if exp > 15 { return (sign | 0x7c00) as u16; }
    if exp < -24 { return sign as u16; }
    let m = mant | 0x80_0000;
    if exp < -14 {
        let shift = (-14 - exp) as u32;
        let mut kept = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && kept & 1 == 1) { kept += 1; }
        return (sign | kept) as u16;
    }
    let mut kept = m >> 13;
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && kept & 1 == 1) { kept += 1; }
    let mut e = (exp + 15) as u32;
    if kept == 0x800 {
        kept >>= 1;
        e += 1;
        if e >= 31 { return (sign | 0x7c00) as u16; }
    }
    (sign | (e << 10) | (kept & 0x3ff)) as u16
}

fn from_half(h: u16) -> f32 {
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as u32;
    let mag = if exp == 0 {
        frac as f32 * 2f32.powi(-24)
    } else if exp == 31 {
        f32::INFINITY
    } else {
        (1024 + frac) as f32 * 2f32.powi(exp - 25)
    };
    if h & 0x8000 != 0 { -mag } else { mag }
}

fn bits_code(b: u32) -> u64 { match b { 2 => 0, 3 => 1, 4 => 2, 5 => 3, 6 => 4, 8 => 5, _ => 6 } }

struct BitWriter { acc: u64, n: u32, out: Vec<u8> }
impl BitWriter {
    fn new() -> Self { BitWriter { acc: 0, n: 0, out: Vec::new() } }
    fn push(&mut self, val: u64, width: u32) {
        self.acc |= val << self.n;
        self.n += width;
        while self.n >= 8 {
            self.out.push((self.acc & 0xff) as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 { self.out.push((self.acc & 0xff) as u8); }
        self.out
    }
}

fn quantize(vals: &[f32], rows: usize, cols: usize, row_bits: &[u32], packed: &mut Vec<u8>) -> Vec<f32> {
    let mut out = vec![0f32; vals.len()];
    // Header: row-bit codes, 3 bits each.
    let mut hdr = BitWriter::new();
    for r in 0..rows { hdr.push(bits_code(row_bits[r]), 3); }
    packed.extend_from_slice(&hdr.finish());
    // Scales (filled during row loop, written after header in stream order below via temp).
    let mut scales: Vec<u16> = vec![0; rows];
    let mut data = BitWriter::new();
    for r in 0..rows {
        let bits = row_bits[r];
        let row = &vals[r * cols..(r + 1) * cols];
        if bits >= 32 {
            for (k, x) in row.iter().enumerate() {
                out[r * cols + k] = *x;
                data.push(x.to_bits() as u64, 32);
            }
        } else {
            let q: i32 = if bits >= 8 { 127 } else { (1i32 << (bits - 1)) - 1 };
            let mx = row.iter().fold(0f32, |m, x| m.max(x.abs()));
            let sh = if mx == 0.0 { 0 } else { to_half(mx / q as f32) };
            scales[r] = sh;
            let step = from_half(sh);
            let width = if bits >= 8 { 8 } else { bits };
            for (k, x) in row.iter().enumerate() {
                let lv = if step == 0.0 { 0 } else { ((*x / step).round() as i32).clamp(-q, q) };
                out[r * cols + k] = lv as f32 * step;
                data.push((lv + q) as u64, width);
            }
        }
    }
    for s in &scales { packed.extend_from_slice(&s.to_le_bytes()); }
    packed.extend_from_slice(&data.finish());
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!("usage: quant_bench <tnn> <tdat> <policy.json> <packed_out> <nboards> [overrides.csv]");
        std::process::exit(2);
    }
    let raw = std::fs::read(&args[1]).expect("read tnn");
    let magic = &raw[0..4];
    if magic != b"T5B1" && magic != b"T5B3" && magic != b"T5B4" {
        eprintln!("unsupported magic (tool supports T5B1/T5B3/T5B4): {:?}", magic);
        std::process::exit(2);
    }
    let dw_pair = magic == b"T5B4";
    let is_t5b1 = magic == b"T5B1";
    let (entries, width, l1, l2, nets, flags) =
        (u32le(&raw, 4), u32le(&raw, 8), u32le(&raw, 12), u32le(&raw, 16), u32le(&raw, 20), u32le(&raw, 24));
    let globals = if is_t5b1 { 6 } else { u32le(&raw, 28) };
    let has_dis = flags & 1 != 0;
    let pdim_file = if dw_pair { 2 * 5 * width } else { 5 * width };
    let db = 25usize;
    let mut specs: Vec<Spec> = vec![
        Spec { name: "lut", rows: entries, cols: width },
        Spec { name: "dw", rows: 6, cols: width },
        Spec { name: "dw_b", rows: 1, cols: width },
        Spec { name: "dtab", rows: db, cols: pdim_file },
        Spec { name: "l1_w", rows: nets * l1, cols: pdim_file },
        Spec { name: "l1_b", rows: 1, cols: nets * l1 },
        Spec { name: "l1_gw", rows: nets * l1, cols: globals },
        Spec { name: "film_g", rows: nets * db, cols: l1 },
        Spec { name: "film_b", rows: nets * db, cols: l1 },
        Spec { name: "l2_w", rows: nets * l2, cols: if is_t5b1 { l1 } else { 2 * l1 } },
        Spec { name: "l2_b", rows: 1, cols: nets * l2 },
        Spec { name: "out_w", rows: nets, cols: if is_t5b1 { l1 + l2 } else { 2 * (l1 + l2) } },
        Spec { name: "out_b", rows: 1, cols: nets },
    ];
    if has_dis {
        specs.push(Spec { name: "dis_w", rows: nets, cols: if is_t5b1 { l1 + l2 } else { 2 * (l1 + l2) } });
        specs.push(Spec { name: "dis_b", rows: 1, cols: nets });
    }
    let mut tensors: Vec<Vec<f32>> = Vec::new();
    let mut p = if is_t5b1 { 28usize } else { 32usize };
    for s in &specs {
        let n = s.rows * s.cols;
        let mut v = vec![0f32; n];
        for i in 0..n {
            v[i] = f32::from_le_bytes(raw[p + 4 * i..p + 4 * i + 4].try_into().unwrap());
        }
        p += 4 * n;
        tensors.push(v);
    }
    if p != raw.len() {
        eprintln!("tensor layout mismatch: consumed {} of {}", p, raw.len());
        std::process::exit(2);
    }
    let policy_text = std::fs::read_to_string(&args[3]).expect("read policy");
    let mut overrides: HashMap<(String, usize), u32> = HashMap::new();
    if args.len() > 6 {
        let ov = std::fs::read_to_string(&args[6]).expect("read overrides");
        for line in ov.lines() {
            let parts: Vec<&str> = line.trim().split(',').collect();
            if parts.len() == 3 {
                if let (Ok(row), Ok(bits)) = (parts[1].trim().parse::<usize>(), parts[2].trim().parse::<u32>()) {
                    overrides.insert((parts[0].trim().to_string(), row), bits);
                }
            }
        }
    }
    let mut packed: Vec<u8> = Vec::new();
    let mut variant_bytes: Vec<u8> = raw[..if is_t5b1 { 28 } else { 32 }].to_vec();
    for (idx, s) in specs.iter().enumerate() {
        let base = pol_get(&policy_text, s.name);
        let row_bits: Vec<u32> = (0..s.rows)
            .map(|r| overrides.get(&(s.name.to_string(), r)).copied().unwrap_or(base))
            .collect();
        let dq = quantize(&tensors[idx], s.rows, s.cols, &row_bits, &mut packed);
        for x in &dq { variant_bytes.extend_from_slice(&x.to_le_bytes()); }
    }
    std::fs::write(&args[4], &packed).expect("write packed");
    let nboards: usize = args[5].parse().unwrap_or(1000);
    let mut f = std::fs::File::open(&args[2]).expect("open tdat");
    let total = (f.metadata().expect("meta").len() / 48) as usize;
    let stride = (total / nboards).max(1);
    let mut boards: Vec<board::Board> = Vec::with_capacity(nboards);
    let mut rec = [0u8; 48];
    for i in 0..nboards {
        let r = i * stride;
        if r >= total { break; }
        f.seek(SeekFrom::Start((r * 48) as u64)).expect("seek");
        f.read_exact(&mut rec).expect("read rec");
        let occ0 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
        let occ1 = u64::from_le_bytes(rec[8..16].try_into().unwrap());
        boards.push(board::Board::from_occ(occ0, occ1, 0, rec[40]));
    }
    let net0 = tnn5::Tnn5::parse(&raw).expect("parse raw");
    let net1 = tnn5::Tnn5::parse(&variant_bytes).expect("parse variant");
    let mut diffs: Vec<f32> = Vec::with_capacity(boards.len());
    let (mut se, mut ae, mut sx, mut sy, mut sxx, mut syy, mut sxy, mut flips) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0usize);
    for b in &boards {
        let x = net0.forward_f32(b) as f64;
        let y = net1.forward_f32(b) as f64;
        let d = (y - x) as f32;
        diffs.push(d.abs());
        se += d as f64 * d as f64;
        ae += (d as f64).abs();
        sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y;
        if (x > 0.0) != (y > 0.0) { flips += 1; }
    }
    let n = boards.len() as f64;
    let rmse = (se / n).sqrt();
    let mae_cp = ae / n * 400.0;
    let cov = sxy - sx * sy / n;
    let corr = cov / (((sxx - sx * sx / n) * (syy - sy * sy / n)).sqrt().max(1e-30));
    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p95 = diffs[(diffs.len() as f64 * 0.95) as usize];
    println!(
        "{{\"rmse\":{:.6},\"mae_cp\":{:.3},\"corr\":{:.6},\"signflip\":{:.5},\"p95_logit\":{:.5},\"n\":{}}}",
        rmse, mae_cp, corr, flips as f64 / n, p95, boards.len()
    );
}
'''

def main() -> int:
    mods = []
    for name in ["board", "pat3", "nnfeat", "tnn5"]:
        src = (SRC / f"{name}.rs").read_text(encoding="utf-8").replace("core::arch", "std::arch")
        mods.append(f"mod {name} {{\n{strip_cfg_test(src)}\n}}\n")
    stub = ("mod config {\n    pub fn fingerprint(d: &[u8]) -> u64 {\n"
            "        let mut h: u64 = 0xcbf29ce4; for &x in d { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); } h\n    }\n}\n"
            "mod search {\n    pub fn eval_profile_on() -> bool { false }\n"
            "    pub fn prof_ticks() -> u64 { 0 }\n"
            "    pub fn prof_add(_slot: u32, _v: u64) {}\n}\n")
    header = "// GENERATED by codingame/gen_quant_tool.py — quant bench v2 (f16 scales, continuous bitstream). Do not edit by hand.\n"
    OUT.write_text(header + "".join(mods) + stub + BENCH_MAIN, encoding="utf-8")
    print(f"wrote {OUT} bytes={OUT.stat().st_size:,}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
