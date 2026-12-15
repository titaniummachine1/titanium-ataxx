//! D991 HCE + pair-pattern evaluation (lab hce-train --pairs, set 4, 32 buckets):
//! linear model in cp units over (ours + gataxx) hand terms per empties bucket
//! plus pair-pattern classes and the mobility table. Weights quantized
//! (base i16, pairs i8, mob i16; per-block f32 scales in the packed stream),
//! DEFLATE-packed payload in d991_payload.rs. Feature definitions are literal
//! ports of lab hcecmp::feats(set 4) / ours() and lab pairs::Pairs::feats.

use crate::board::{box1, Board, RING1};
use crate::nnfeat::victim_planes;
use std::collections::HashMap;

include!("d991_payload.rs");

const ALL49: u64 = (1u64 << 49) - 1;

const NCLASS_EXPECTED: usize = 66420;
const PLACEMENTS: usize = 80;

fn box2(x: u64) -> u64 {
    box1(box1(x))
}

fn sq_class(sq: usize) -> usize {
    let (r, c) = (sq / 7, sq % 7);
    let a = r.min(6 - r);
    let b = c.min(6 - c);
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    [[0usize, 1, 2, 3], [1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]][a][b]
}

fn bucket(empty: u64) -> usize {
    (empty.count_ones() as usize * 32 / 50).min(31)
}

fn pairs_within(s: u64) -> f32 {
    let mut n = 0u32;
    let mut x = s;
    while x != 0 {
        let q = x.trailing_zeros() as usize;
        x &= x - 1;
        n += (RING1[q] & s).count_ones();
    }
    n as f32 / 2.0
}

fn transform_sq(sq: usize, t: usize) -> usize {
    let n: i32 = 6;
    let (x, y) = ((sq % 7) as i32, (sq / 7) as i32);
    let (nx, ny) = match t {
        0 => (x, y),
        1 => (n - y, x),
        2 => (n - x, n - y),
        3 => (y, n - x),
        4 => (n - x, y),
        5 => (x, n - y),
        6 => (y, x),
        _ => (n - y, n - x),
    };
    (ny * 7 + nx) as usize
}

pub struct D991Table {
    base: Vec<i16>,
    pairs_w: Vec<i8>,
    mob: Vec<i16>,
    scale_b: f32,
    scale_p: f32,
    scale_m: f32,
    class: Vec<u32>,
    first: [u8; PLACEMENTS],
    second: [u8; PLACEMENTS],
    digits: [[u8; 16]; 16],
}

struct BitReader<'a> {
    d: &'a [u8],
    pos: usize,
    bit: u32,
    have: u32,
}
impl<'a> BitReader<'a> {
    fn bits(&mut self, n: u32) -> Option<u32> {
        while self.have < n {
            if self.pos >= self.d.len() {
                return None;
            }
            self.bit |= (self.d[self.pos] as u32) << self.have;
            self.pos += 1;
            self.have += 8;
        }
        let v = self.bit & ((1u32 << n) - 1);
        self.bit >>= n;
        self.have -= n;
        Some(v)
    }
    fn align(&mut self) {
        self.bit = 0;
        self.have = 0;
    }
}

fn huff_build(lengths: &[u8]) -> ([u16; 16], Vec<u16>) {
    let mut counts = [0u16; 16];
    for &l in lengths {
        counts[l as usize] += 1;
    }
    counts[0] = 0;
    let mut offs = [0u16; 16];
    for len in 1..16 {
        offs[len] = offs[len - 1] + counts[len - 1];
    }
    let total: usize = counts.iter().map(|&c| c as usize).sum();
    let mut symbols = vec![0u16; total];
    for (sym, &l) in lengths.iter().enumerate() {
        if l != 0 {
            symbols[offs[l as usize] as usize] = sym as u16;
            offs[l as usize] += 1;
        }
    }
    (counts, symbols)
}

fn huff_decode(br: &mut BitReader, counts: &[u16; 16], symbols: &[u16]) -> Option<u16> {
    let mut code: i32 = 0;
    let mut first: i32 = 0;
    let mut index: i32 = 0;
    for len in 1..16usize {
        code |= br.bits(1)? as i32;
        let count = counts[len] as i32;
        if code - first < count {
            return Some(symbols[(index + (code - first)) as usize]);
        }
        index += count;
        first = (first + count) << 1;
        code <<= 1;
    }
    None
}

fn inflate(data: &[u8]) -> Option<Vec<u8>> {
    const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
    const LEN_EXTRA: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    const DIST_BASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
    const DIST_EXTRA: [u32; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
    let mut br = BitReader { d: data, pos: 0, bit: 0, have: 0 };
    let mut out: Vec<u8> = Vec::new();
    loop {
        let bfinal = br.bits(1)?;
        let btype = br.bits(2)?;
        if btype == 0 {
            br.align();
            if br.pos + 4 > br.d.len() {
                return None;
            }
            let len = u16::from_le_bytes([br.d[br.pos], br.d[br.pos + 1]]) as usize;
            br.pos += 4;
            if br.pos + len > br.d.len() {
                return None;
            }
            out.extend_from_slice(&br.d[br.pos..br.pos + len]);
            br.pos += len;
        } else {
            let (lit_counts, lit_syms, dist_counts, dist_syms);
            if btype == 1 {
                let mut ll = [0u8; 288];
                for (i, v) in ll.iter_mut().enumerate() {
                    *v = if i < 144 { 8 } else if i < 256 { 9 } else if i < 280 { 7 } else { 8 };
                }
                let (c, s) = huff_build(&ll);
                lit_counts = c;
                lit_syms = s;
                let (c2, s2) = huff_build(&[5u8; 32]);
                dist_counts = c2;
                dist_syms = s2;
            } else if btype == 2 {
                let hlit = br.bits(5)? as usize + 257;
                let hdist = br.bits(5)? as usize + 1;
                let hclen = br.bits(4)? as usize + 4;
                const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let mut clen = [0u8; 19];
                for i in 0..hclen {
                    clen[ORDER[i]] = br.bits(3)? as u8;
                }
                let (cc, cs) = huff_build(&clen);
                let mut lengths = vec![0u8; hlit + hdist];
                let mut idx = 0usize;
                while idx < lengths.len() {
                    let sym = huff_decode(&mut br, &cc, &cs)?;
                    match sym {
                        0..=15 => {
                            lengths[idx] = sym as u8;
                            idx += 1;
                        }
                        16 => {
                            let prev = *lengths.get(idx.wrapping_sub(1))?;
                            let rep = 3 + br.bits(2)? as usize;
                            for _ in 0..rep {
                                if idx >= lengths.len() {
                                    return None;
                                }
                                lengths[idx] = prev;
                                idx += 1;
                            }
                        }
                        17 => {
                            idx += 3 + br.bits(3)? as usize;
                        }
                        18 => {
                            idx += 11 + br.bits(7)? as usize;
                        }
                        _ => return None,
                    }
                    if idx > lengths.len() {
                        return None;
                    }
                }
                let (c, s) = huff_build(&lengths[..hlit]);
                lit_counts = c;
                lit_syms = s;
                let (c2, s2) = huff_build(&lengths[hlit..]);
                dist_counts = c2;
                dist_syms = s2;
            } else {
                return None;
            }
            loop {
                let sym = huff_decode(&mut br, &lit_counts, &lit_syms)?;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let li = (sym - 257) as usize;
                    if li >= 29 {
                        return None;
                    }
                    let length = LEN_BASE[li] as usize + br.bits(LEN_EXTRA[li])? as usize;
                    let dsym = huff_decode(&mut br, &dist_counts, &dist_syms)? as usize;
                    if dsym >= 30 {
                        return None;
                    }
                    let dist = DIST_BASE[dsym] as usize + br.bits(DIST_EXTRA[dsym])? as usize;
                    if dist > out.len() {
                        return None;
                    }
                    let start = out.len() - dist;
                    for k in 0..length {
                        let b = out[start + k];
                        out.push(b);
                    }
                }
            }
        }
        if bfinal == 1 {
            break;
        }
    }
    Some(out)
}

impl D991Table {
    pub fn load() -> Option<D991Table> {
        let mut comp: Vec<u8> = Vec::new();
        let mut acc: u32 = 0;
        let mut nbits: u32 = 0;
        for ch in D991_PAYLOAD.chars() {
            let v = ch as u32;
            if !(0x3400..0xB400).contains(&v) {
                return None;
            }
            acc |= (v - 0x3400) << nbits;
            nbits += 15;
            while nbits >= 8 {
                comp.push((acc & 0xFF) as u8);
                acc >>= 8;
                nbits -= 8;
            }
        }
        let raw = inflate(&comp)?;
        if raw.len() != D991_RAW_LEN {
            return None;
        }
        let mut h: u32 = 0;
        for &b in &raw {
            h = h.wrapping_mul(31).wrapping_add(b as u32);
        }
        if h != D991_SUM {
            return None;
        }
        let f32le = |o: usize| -> Option<f32> {
            Some(f32::from_le_bytes(raw.get(o..o + 4)?.try_into().ok()?))
        };
        let scale_b = f32le(0)?;
        let scale_p = f32le(4)?;
        let scale_m = f32le(8)?;
        fn take_bits(raw: &[u8], bitpos: &mut usize, n: u32) -> Option<i32> {
            let mut v: i32 = 0;
            for i in 0..n {
                let byte = *raw.get(*bitpos / 8)?;
                let bit = ((byte >> (*bitpos % 8)) & 1) as i32;
                v |= bit << i;
                *bitpos += 1;
            }
            if v >= (1 << (n - 1)) {
                v -= 1 << n;
            }
            Some(v)
        }
        let mut bitpos = 12 * 8usize;
        let mut base = vec![0i16; 6752];
        for w in base.iter_mut() {
            *w = take_bits(&raw, &mut bitpos, 10)? as i16;
        }
        bitpos = (bitpos + 7) / 8 * 8;
        let mut pairs_w = vec![0i8; NCLASS_EXPECTED];
        for w in pairs_w.iter_mut() {
            *w = take_bits(&raw, &mut bitpos, 6)? as i8;
        }
        bitpos = (bitpos + 7) / 8 * 8;
        let mut o = bitpos / 8;
        let mut mob = vec![0i16; 2500];
        for w in mob.iter_mut() {
            *w = *raw.get(o)? as i8 as i16;
            o += 1;
        }
        if o != raw.len() {
            return None;
        }
        // Pair class enumeration identical to lab pairs::Pairs::new
        // (placement order, ternary code order, canonical-min key, ids in
        // encounter order).
        let mut first = [0u8; PLACEMENTS];
        let mut second = [0u8; PLACEMENTS];
        let mut p = 0usize;
        macro_rules! addp {
            ($ax:expr, $ay:expr, $bx:expr, $by:expr) => {{
                first[p] = ($ay * 7 + $ax) as u8;
                second[p] = ($by * 7 + $bx) as u8;
                p += 1;
            }};
        }
        for y in 0..6usize {
            for x in 0..=3usize {
                addp!(x, y, x + 2, y);
            }
        }
        for y in 0..=3usize {
            for x in 0..6usize {
                addp!(x, y, x, y + 2);
            }
        }
        for y in 0..=3usize {
            for x in 0..=3usize {
                addp!(x, y, x + 2, y + 2);
            }
        }
        for y in 0..=3usize {
            for x in 0..=3usize {
                addp!(x, y + 2, x + 2, y);
            }
        }
        debug_assert_eq!(p, PLACEMENTS);
        let sqs = |p: usize| -> [usize; 8] {
            let (a, b) = (first[p] as usize, second[p] as usize);
            [a, a + 1, a + 7, a + 8, b, b + 1, b + 7, b + 8]
        };
        let mut by_fp: HashMap<u64, usize> = HashMap::new();
        for p in 0..PLACEMENTS {
            let fp = sqs(p).iter().fold(0u64, |m, &s| m | 1 << s);
            assert!(by_fp.insert(fp, p).is_none());
        }
        let mut digits = [[0u8; 16]; 16];
        for m in 0..16usize {
            for t in 0..16usize {
                if m & t != 0 {
                    continue;
                }
                let mut idx = 0u8;
                for i in 0..4 {
                    let dd = if m >> i & 1 != 0 {
                        1
                    } else if t >> i & 1 != 0 {
                        2
                    } else {
                        0
                    };
                    idx |= dd << (2 * i);
                }
                digits[m][t] = idx;
            }
        }
        let mut class = vec![u32::MAX; PLACEMENTS << 16];
        let mut ids: HashMap<u32, u32> = HashMap::new();
        for p in 0..PLACEMENTS {
            let sq = sqs(p);
            for code in 0..6561u32 {
                let mut st = [0u8; 8];
                let mut c = code;
                for s in st.iter_mut() {
                    *s = (c % 3) as u8;
                    c /= 3;
                }
                let enc = |sqv: &[usize; 8], at: &[u8; 49]| -> u32 {
                    let mut pat = 0u32;
                    for (i, &s) in sqv.iter().enumerate() {
                        pat |= (at[s] as u32) << (2 * (i % 4) + 8 * (i / 4));
                    }
                    pat
                };
                let mut at = [0u8; 49];
                for i in 0..8 {
                    at[sq[i]] = st[i];
                }
                let key = (p as u32) << 16 | enc(&sq, &at);
                let mut best = u32::MAX;
                for t in 0..8 {
                    let mut at2 = [0u8; 49];
                    let mut fp = 0u64;
                    for i in 0..8 {
                        let s2 = transform_sq(sq[i], t);
                        at2[s2] = st[i];
                        fp |= 1 << s2;
                    }
                    let img = by_fp[&fp];
                    best = best.min((img as u32) << 16 | enc(&sqs(img), &at2));
                }
                let n = ids.len() as u32;
                let id = *ids.entry(best).or_insert(n);
                class[key as usize] = id;
            }
        }
        if ids.len() != NCLASS_EXPECTED {
            return None;
        }
        Some(D991Table {
            base,
            pairs_w,
            mob,
            scale_b,
            scale_p,
            scale_m,
            class,
            first,
            second,
            digits,
        })
    }

    fn block(&self, me: u64, op: u64, s: u8) -> u32 {
        let s = s as u32;
        let m = ((me >> s) & 3) | ((me >> (s + 7)) & 3) << 2;
        let t = ((op >> s) & 3) | ((op >> (s + 7)) & 3) << 2;
        self.digits[m as usize][t as usize] as u32
    }

    /// Base (bucketed hand terms) part in cp.
    fn base_cp(&self, b: &Board) -> f32 {
        let (me, op, e) = (b.me(), b.opp(), b.empty());
        let off = bucket(e) * 211;
        let w = |i: usize| self.base[off + i] as f32 * self.scale_b;
        let mut acc = [0f32; 205];
        let (bm, bo) = (box2(me), box2(op));
        let (lo, lm) = (bo & e, bm & e);
        let pe = victim_planes(e);
        let holes = e & !(pe[0] | pe[1] | pe[2] | pe[3]);
        let be = box1(e);
        let near_e = box2(e);
        let (pl_o, pl_m, ps_o, ps_m) = (victim_planes(lo), victim_planes(lm), victim_planes(op & near_e), victim_planes(me & near_e));
        let cnt = |p: &[u64; 4], sq: usize| -> usize {
            (((p[0] >> sq) & 1) | (((p[1] >> sq) & 1) << 1) | (((p[2] >> sq) & 1) << 2) | (((p[3] >> sq) & 1) << 3)) as usize
        };
        // ours() block (205)
        acc[0] = 1.0;
        acc[1] = (me.count_ones() as i32 - op.count_ones() as i32) as f32;
        acc[2] = (me & be).count_ones() as f32 - (op & be).count_ones() as f32;
        acc[3] = (holes & bm & !bo).count_ones() as f32 - (holes & bo & !bm).count_ones() as f32;
        acc[4] = (holes & bm & bo).count_ones() as f32;
        acc[5] = if lm == 0 { 1.0 } else { 0.0 };
        acc[6] = if lo == 0 { 1.0 } else { 0.0 };
        let mut x = me;
        while x != 0 {
            let q = x.trailing_zeros() as usize;
            x &= x - 1;
            acc[7 + sq_class(q) * 9 + cnt(&pl_o, q)] += 1.0;
            acc[7 + 180 + cnt(&ps_o, q)] += 1.0;
        }
        let mut x = op;
        while x != 0 {
            let q = x.trailing_zeros() as usize;
            x &= x - 1;
            acc[7 + 90 + sq_class(q) * 9 + cnt(&pl_m, q)] += 1.0;
            acc[7 + 189 + cnt(&ps_m, q)] += 1.0;
        }
        let mut sum: f32 = acc.iter().enumerate().map(|(i, v)| w(i) * v).sum();
        // gataxx terms at off+205: bias, material, safe, edge, reach, cohesion
        let goff = off + 205;
        let gw = |i: usize| self.base[goff + i] as f32 * self.scale_b;
        let ez = box1(e);
        let (rm, ro) = (box2(me) & e, box2(op) & e);
        let safe = (me & !ez).count_ones() as f32 - (op & !ez).count_ones() as f32;
        let edge = bocc_edge(me, op);
        let reach = (me & !box1(ro)).count_ones() as f32 - (op & !box1(rm)).count_ones() as f32;
        let coh = pairs_within(me) - pairs_within(op);
        let mat = (me.count_ones() as i32 - op.count_ones() as i32) as f32;
        sum += gw(0) + gw(1) * mat + gw(2) * safe + gw(3) * edge + gw(4) * reach + gw(5) * coh;
        sum
    }

    fn pairs_cp(&self, b: &Board) -> f32 {
        let (me, op) = (b.me(), b.opp());
        let mut bl = [0u32; 41];
        for y in 0..6u8 {
            for x in 0..6u8 {
                let s = y * 7 + x;
                bl[s as usize] = self.block(me, op, s);
            }
        }
        let mut sum = 0f32;
        for p in 0..PLACEMENTS {
            let pat = bl[self.first[p] as usize] | bl[self.second[p] as usize] << 8;
            let c = self.class[p << 16 | pat as usize];
            if c != u32::MAX {
                sum += self.pairs_w[c as usize] as f32 * self.scale_p;
            }
        }
        let occ = me | op;
        let mob_idx = |own: u64| -> usize {
            occ.count_ones() as usize * 50 + (box2(own) & !occ & ALL49).count_ones() as usize
        };
        let a = mob_idx(me);
        let bb = mob_idx(op);
        if a != bb {
            sum += self.mob[a] as f32 * self.scale_m - self.mob[bb] as f32 * self.scale_m;
        }
        sum
    }

    /// Full eval in cp units (side to move), as trained.
    pub fn eval_cp(&self, b: &Board) -> f32 {
        self.base_cp(b) + self.pairs_cp(b)
    }

    /// Base part only, in search units (x4/25 of cp), for the margin skip.
    pub fn eval_base_units(&self, b: &Board) -> i32 {
        (self.base_cp(b) * 4.0 / 25.0).round() as i32
    }

    /// Full eval in Java search units (1/16 piece), rounded.
    pub fn eval_units(&self, b: &Board) -> i32 {
        (self.eval_cp(b) * 4.0 / 25.0).round() as i32
    }
}

fn bocc_edge(me: u64, op: u64) -> f32 {
    const EDGE: u64 = {
        let mut m = 0u64;
        let mut sq = 0usize;
        while sq < 49 {
            let (r, c) = (sq / 7, sq % 7);
            if r == 0 || r == 6 || c == 0 || c == 6 {
                m |= 1u64 << sq;
            }
            sq += 1;
        }
        m
    };
    (me & EDGE).count_ones() as f32 - (op & EDGE).count_ones() as f32
}
