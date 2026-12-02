//! `TNN5` non-incremental L2-hot NNUE inference (`T5A1` Speed-Demon `S-49-h64-i8-mlp16` and
//! `T5B1` Spatial Jump-Radius `B2-16-D4DW5`), built on stateless `BorderD4` 3x3 patterns + globals.
//!
//! All production hot paths use strict integer AVX2/BMI2 arithmetic (`i16` LUT/L1/L2 + `vpmaddwd`
//! + single-shot rescaling, zero floats/divs/transcendentals in eval/FiLM/head paths; one final
//! `i32 as f32 * inv_out_scale` at return), plus an exact `f32` training-parity reference `forward_f32`.

use std::io;

use crate::board::{Board, SQUARES};
use crate::nnfeat::{self, DELTA_BINS, GLOBAL_K};
use crate::pat3::{self, BORDER_D4_TOTAL, D4_RADII, POOL_REGIONS};

const GLOBAL_DIV: [f64; GLOBAL_K] = [49.0, 49.0, 12.0, 25.0, 40.0, 17.0];

pub const T5A_MAGIC: &[u8; 4] = b"T5A1";
pub const T5B_MAGIC: &[u8; 4] = b"T5B1";

// Best empirical Haswell _mm_prefetch lookahead (updated by prefetch_bench verification).
const T5A_PREFETCH_K: usize = 0;
const T5B_PREFETCH_K: usize = 0;

#[repr(align(64))]
#[derive(Clone)]
struct Aligned<T: Copy>(Vec<T>);

impl<T: Copy> Aligned<T> {
    fn from_vec(v: Vec<T>) -> Self {
        Self(v)
    }
}
impl<T: Copy> std::ops::Deref for Aligned<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

pub enum Tnn5 {
    TrackA(Tnn5A),
    TrackB(Tnn5B),
}

pub struct Tnn5A {
    pub fingerprint: u64,
    pub entries: usize,
    pub width: usize, // 64
    pub l1: usize,    // 16
    pub buckets: usize,
    pub has_dis: bool,
    // f32 reference tensors
    lut: Vec<f32>,
    lut_b: Vec<f32>,
    dtab: Vec<f32>,
    l1_w: Vec<f32>,
    l1_b: Vec<f32>,
    l1_gw: Vec<f32>,
    film_g: Vec<f32>,
    film_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
    // Quantized integer tensors
    sh_lut: u8,     // LUT scale = 1 << sh_lut (10..=13); x_i16 in [0, 1024] (2^10)
    sh_w1: u8,      // L1 weight scale = 1 << sh_w1; hc in [0, 1024] (2^10)
    sh_out: u8,     // out/dis weight scale = 1 << sh_out; h1 at 2^10 = 1024
    lut_i16: Aligned<i16>,
    lut_b_i32: Aligned<i32>,
    dtab_i32: Aligned<i32>,
    l1_w_i16: Aligned<i16>,   // [buckets][16][64]
    l1_b_i32: Aligned<i32>,   // scaled by 2^(10 + sh_w1)
    l1_gw_i32: Aligned<i32>,  // scaled by 2^(10 + sh_w1) / GLOBAL_DIV[k]
    film_g_i32: Aligned<i32>, // scaled by 2^8
    film_b_i32: Aligned<i32>, // scaled by 2^18
    out_w_i16: Aligned<i16>,  // scaled by 2^sh_out
    out_b_i32: Aligned<i32>,  // scaled by 2^(10 + sh_out)
    dis_w_i16: Aligned<i16>,
    dis_b_i32: Aligned<i32>,
    inv_out_scale: f32,
}

pub struct Tnn5B {
    pub fingerprint: u64,
    pub entries: usize,
    pub width: usize, // 16
    pub l1: usize,    // 64
    pub l2: usize,    // 32
    pub buckets: usize,
    pub has_dis: bool,
    // f32 reference tensors
    lut: Vec<f32>,
    dw: Vec<f32>,   // [6][16]
    dw_b: Vec<f32>, // [16]
    dtab: Vec<f32>, // [25][80]
    l1_w: Vec<f32>, // [buckets][64][80]
    l1_b: Vec<f32>,
    l1_gw: Vec<f32>,
    film_g: Vec<f32>,
    film_b: Vec<f32>,
    l2_w: Vec<f32>, // [buckets][32][64]
    l2_b: Vec<f32>,
    out_w: Vec<f32>, // [buckets][96]
    out_b: Vec<f32>,
    // Quantized integer tensors
    sh_y: u8,    // Y = DW5+CReLU & pooled scale = 2^sh_y (sh_grid + sh_dw - 15)
    sh_dw: u8,   // DW5 weights at 2^sh_dw
    sh_w1: u8,   // L1 weights at 2^sh_w1
    sh_w2: u8,   // L2 weights at 2^sh_w2; h1/h2 at 2^10 = 1024
    sh_out: u8,  // out/dis weights at 2^sh_out
    lut_i16: Aligned<i16>,    // [3321][16] at 2^sh_grid
    dw_i16: Aligned<i16>,     // [6][16] at 2^sh_dw
    dw_b_i16: Aligned<i16>,   // [16] at 2^sh_y
    dtab_i16: Aligned<i16>,   // [25][80] at 2^sh_y
    l1_w_i16: Aligned<i16>,   // [buckets][64][80]
    l1_b_i32: Aligned<i32>,   // scaled by 2^(sh_y + sh_w1)
    l1_gw_i32: Aligned<i32>,  // scaled by 2^(sh_y + sh_w1) / GLOBAL_DIV[k]
    film_g_i32: Aligned<i32>, // scaled by 2^8
    film_b_i32: Aligned<i32>, // scaled by 2^18
    l2_w_i16: Aligned<i16>,   // [buckets][32][64]
    l2_b_i32: Aligned<i32>,   // scaled by 2^(10 + sh_w2)
    out_w_i16: Aligned<i16>,  // [buckets][96]
    out_b_i32: Aligned<i32>,  // scaled by 2^(10 + sh_out)
    dis_w_i16: Aligned<i16>,
    dis_b_i32: Aligned<i32>,
    inv_out_scale: f32,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn take_f32s(d: &[u8], p: &mut usize, n: usize) -> io::Result<Vec<f32>> {
    let end = *p + 4 * n;
    if end > d.len() {
        return Err(bad("truncated TNN5 weight payload"));
    }
    let v = d[*p..end]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    *p = end;
    Ok(v)
}

fn max_abs(v: &[f32]) -> f32 {
    v.iter().fold(0.0f32, |m, &x| m.max(x.abs()))
}

fn pick_pow2_i16(v: &[f32], lo_sh: u8, hi_sh: u8) -> u8 {
    let m = max_abs(v);
    let mut best = lo_sh;
    for sh in lo_sh..=hi_sh {
        if (m * (1u32 << sh) as f32).round() <= 32766.0 {
            best = sh;
        }
    }
    best
}

fn quantize_i16_vec(v: &[f32], sh: u8) -> Vec<i16> {
    let scale = (1u32 << sh) as f32;
    v.iter().map(|&x| (x * scale).round().clamp(-32766.0, 32766.0) as i16).collect()
}

impl Tnn5 {
    pub fn is_tnn5_magic(d: &[u8]) -> bool {
        d.len() >= 4 && (&d[0..4] == T5A_MAGIC || &d[0..4] == T5B_MAGIC)
    }

    pub fn parse(d: &[u8]) -> io::Result<Self> {
        if d.len() < 24 {
            return Err(bad("TNN5 file too short"));
        }
        let u = |off: usize| -> u32 { u32::from_le_bytes(d[off..off + 4].try_into().unwrap()) };
        if &d[0..4] == T5A_MAGIC {
            let entries = u(4) as usize;
            let width = u(8) as usize;
            let l1 = u(12) as usize;
            let buckets = u(16) as usize;
            let flags = u(20);
            if entries != BORDER_D4_TOTAL || width != 64 || l1 != 16 || buckets == 0 {
                return Err(bad(format!("T5A1 unsupported shape: entries={entries} w={width} l1={l1} b={buckets}")));
            }
            let has_dis = (flags & 1) != 0;
            let mut p = 24usize;
            let lut = take_f32s(d, &mut p, entries * width)?;
            let lut_b = take_f32s(d, &mut p, width)?;
            let dtab = take_f32s(d, &mut p, DELTA_BINS * width)?;
            let l1_w = take_f32s(d, &mut p, buckets * l1 * width)?;
            let l1_b = take_f32s(d, &mut p, buckets * l1)?;
            let l1_gw = take_f32s(d, &mut p, buckets * l1 * GLOBAL_K)?;
            let film_g = take_f32s(d, &mut p, buckets * DELTA_BINS * l1)?;
            let film_b = take_f32s(d, &mut p, buckets * DELTA_BINS * l1)?;
            let out_w = take_f32s(d, &mut p, buckets * l1)?;
            let out_b = take_f32s(d, &mut p, buckets)?;
            let dis_w = if has_dis { take_f32s(d, &mut p, buckets * l1)? } else { vec![0.0; buckets * l1] };
            let dis_b = if has_dis { take_f32s(d, &mut p, buckets)? } else { vec![0.0; buckets] };
            if p != d.len() {
                return Err(bad("T5A1 trailing bytes"));
            }
            Ok(Tnn5::TrackA(Tnn5A::build(
                crate::config::fingerprint(d),
                entries,
                width,
                l1,
                buckets,
                has_dis,
                lut,
                lut_b,
                dtab,
                l1_w,
                l1_b,
                l1_gw,
                film_g,
                film_b,
                out_w,
                out_b,
                dis_w,
                dis_b,
            )))
        } else if &d[0..4] == T5B_MAGIC {
            if d.len() < 28 {
                return Err(bad("T5B1 header too short"));
            }
            let entries = u(4) as usize;
            let width = u(8) as usize;
            let l1 = u(12) as usize;
            let l2 = u(16) as usize;
            let buckets = u(20) as usize;
            let flags = u(24);
            if entries != BORDER_D4_TOTAL || (width != 16 && width != 32) || l1 != 64 || l2 != 32 || buckets == 0 {
                return Err(bad(format!("T5B1 unsupported shape: entries={entries} w={width} l1={l1} l2={l2} b={buckets}")));
            }
            let has_dis = (flags & 1) != 0;
            let mut p = 28usize;
            let lut = take_f32s(d, &mut p, entries * width)?;
            let dw = take_f32s(d, &mut p, D4_RADII * width)?;
            let dw_b = take_f32s(d, &mut p, width)?;
            let pool_dim = POOL_REGIONS * width; // 80
            let dtab = take_f32s(d, &mut p, DELTA_BINS * pool_dim)?;
            let l1_w = take_f32s(d, &mut p, buckets * l1 * pool_dim)?;
            let l1_b = take_f32s(d, &mut p, buckets * l1)?;
            let l1_gw = take_f32s(d, &mut p, buckets * l1 * GLOBAL_K)?;
            let film_g = take_f32s(d, &mut p, buckets * DELTA_BINS * l1)?;
            let film_b = take_f32s(d, &mut p, buckets * DELTA_BINS * l1)?;
            let l2_w = take_f32s(d, &mut p, buckets * l2 * l1)?;
            let l2_b = take_f32s(d, &mut p, buckets * l2)?;
            let out_in = l1 + l2;
            let out_w = take_f32s(d, &mut p, buckets * out_in)?;
            let out_b = take_f32s(d, &mut p, buckets)?;
            let dis_w = if has_dis { take_f32s(d, &mut p, buckets * out_in)? } else { vec![0.0; buckets * out_in] };
            let dis_b = if has_dis { take_f32s(d, &mut p, buckets)? } else { vec![0.0; buckets] };
            if p != d.len() {
                return Err(bad("T5B1 trailing bytes"));
            }
            Ok(Tnn5::TrackB(Tnn5B::build(
                crate::config::fingerprint(d),
                entries,
                width,
                l1,
                l2,
                buckets,
                has_dis,
                lut,
                dw,
                dw_b,
                dtab,
                l1_w,
                l1_b,
                l1_gw,
                film_g,
                film_b,
                l2_w,
                l2_b,
                out_w,
                out_b,
                dis_w,
                dis_b,
            )))
        } else {
            Err(bad("unknown TNN5 magic"))
        }
    }

    pub fn fingerprint(&self) -> u64 {
        match self {
            Tnn5::TrackA(a) => a.fingerprint,
            Tnn5::TrackB(b) => b.fingerprint,
        }
    }
    pub fn buckets(&self) -> usize {
        match self {
            Tnn5::TrackA(a) => a.buckets,
            Tnn5::TrackB(b) => b.buckets,
        }
    }
    pub fn has_dis(&self) -> bool {
        match self {
            Tnn5::TrackA(a) => a.has_dis,
            Tnn5::TrackB(b) => b.has_dis,
        }
    }
    pub fn l1(&self) -> usize {
        match self {
            Tnn5::TrackA(a) => a.l1,
            Tnn5::TrackB(b) => b.l1,
        }
    }
    pub fn l2(&self) -> usize {
        match self {
            Tnn5::TrackA(_) => 0,
            Tnn5::TrackB(b) => b.l2,
        }
    }
    pub fn width(&self) -> usize {
        match self {
            Tnn5::TrackA(a) => a.width,
            Tnn5::TrackB(b) => b.width,
        }
    }

    pub fn drop_f32_reference(&mut self) {
        match self {
            Tnn5::TrackA(a) => {
                a.lut = Vec::new();
                a.lut_b = Vec::new();
                a.dtab = Vec::new();
                a.l1_w = Vec::new();
                a.l1_gw = Vec::new();
            }
            Tnn5::TrackB(b) => {
                b.lut = Vec::new();
                b.dw = Vec::new();
                b.dtab = Vec::new();
                b.l1_w = Vec::new();
                b.l2_w = Vec::new();
                b.l1_gw = Vec::new();
            }
        }
    }

    #[inline]
    pub fn forward_with_dis(&self, b: &Board) -> (f32, i32) {
        match self {
            Tnn5::TrackA(a) => a.forward_with_dis(b),
            Tnn5::TrackB(tb) => tb.forward_with_dis(b),
        }
    }

    pub fn forward_f32(&self, b: &Board) -> f32 {
        match self {
            Tnn5::TrackA(a) => a.forward_f32(b),
            Tnn5::TrackB(tb) => tb.forward_f32(b),
        }
    }
}

impl Tnn5A {
    #[allow(clippy::too_many_arguments)]
    fn build(
        fingerprint: u64,
        entries: usize,
        width: usize,
        l1: usize,
        buckets: usize,
        has_dis: bool,
        lut: Vec<f32>,
        lut_b: Vec<f32>,
        dtab: Vec<f32>,
        l1_w: Vec<f32>,
        l1_b: Vec<f32>,
        l1_gw: Vec<f32>,
        film_g: Vec<f32>,
        film_b: Vec<f32>,
        out_w: Vec<f32>,
        out_b: Vec<f32>,
        dis_w: Vec<f32>,
        dis_b: Vec<f32>,
    ) -> Self {
        let sh_lut = pick_pow2_i16(&lut, 10, 13);
        let sh_w1 = pick_pow2_i16(&l1_w, 8, 12);
        let mut sh_out = pick_pow2_i16(&out_w, 4, 12);
        sh_out = sh_out.min(pick_pow2_i16(&dis_w, 4, 12));

        let q_lut = (1u64 << sh_lut) as f64;
        let lut_b_i32: Vec<i32> = lut_b.iter().map(|&x| (x as f64 * q_lut).round() as i32).collect();
        let dtab_i32: Vec<i32> = dtab.iter().map(|&x| (x as f64 * q_lut).round() as i32).collect();
        let q_l1_in = (1u64 << (10 + sh_w1)) as f64;
        let l1_b_i32: Vec<i32> = l1_b.iter().map(|&x| (x as f64 * q_l1_in).round() as i32).collect();
        let mut l1_gw_i32 = Vec::with_capacity(l1_gw.len());
        for (idx, &w) in l1_gw.iter().enumerate() {
            let k = idx % GLOBAL_K;
            l1_gw_i32.push(((w as f64 * q_l1_in) / GLOBAL_DIV[k]).round() as i32);
        }
        let film_g_i32: Vec<i32> = film_g.iter().map(|&x| (x * 256.0).round() as i32).collect();
        let film_b_i32: Vec<i32> = film_b.iter().map(|&x| (x * 262144.0).round() as i32).collect();
        let out_scale = (1u64 << (10 + sh_out)) as f64;
        let out_b_i32: Vec<i32> = out_b.iter().map(|&x| (x as f64 * out_scale).round() as i32).collect();
        let dis_b_i32: Vec<i32> = dis_b.iter().map(|&x| (x as f64 * out_scale).round() as i32).collect();

        Self {
            fingerprint,
            entries,
            width,
            l1,
            buckets,
            has_dis,
            lut_i16: Aligned::from_vec(quantize_i16_vec(&lut, sh_lut)),
            lut_b_i32: Aligned::from_vec(lut_b_i32),
            dtab_i32: Aligned::from_vec(dtab_i32),
            l1_w_i16: Aligned::from_vec(quantize_i16_vec(&l1_w, sh_w1)),
            l1_b_i32: Aligned::from_vec(l1_b_i32),
            l1_gw_i32: Aligned::from_vec(l1_gw_i32),
            film_g_i32: Aligned::from_vec(film_g_i32),
            film_b_i32: Aligned::from_vec(film_b_i32),
            out_w_i16: Aligned::from_vec(quantize_i16_vec(&out_w, sh_out)),
            out_b_i32: Aligned::from_vec(out_b_i32),
            dis_w_i16: Aligned::from_vec(quantize_i16_vec(&dis_w, sh_out)),
            dis_b_i32: Aligned::from_vec(dis_b_i32),
            inv_out_scale: (1.0 / out_scale) as f32,
            sh_lut,
            sh_w1,
            sh_out,
            lut,
            lut_b,
            dtab,
            l1_w,
            l1_b,
            l1_gw,
            film_g,
            film_b,
            out_w,
            out_b,
        }
    }

    pub fn forward_f32(&self, b: &Board) -> f32 {
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4(b.me(), b.opp(), &mut idx);
        let empties = b.empty().count_ones() as usize;
        let bucket = (empties * self.buckets / 50).min(self.buckets - 1);
        let (db_us, _, glob) = nnfeat::global_features(b);

        let mut acc = self.lut_b.clone();
        for &id in &idx {
            let row = &self.lut[id as usize * 64..(id as usize + 1) * 64];
            for (a, &r) in acc.iter_mut().zip(row) {
                *a += r;
            }
        }
        let drow = &self.dtab[db_us * 64..(db_us + 1) * 64];
        for (a, &d) in acc.iter_mut().zip(drow) {
            *a = (*a + d).clamp(0.0, 1.0);
        }

        let mut h1 = [0.0f32; 16];
        let fg_off = (bucket * DELTA_BINS + db_us) * 16;
        for j in 0..16 {
            let r = bucket * 16 + j;
            let row = &self.l1_w[r * 64..(r + 1) * 64];
            let mut s = self.l1_b[r];
            for k in 0..64 {
                s += row[k] * acc[k];
            }
            let grow = &self.l1_gw[r * GLOBAL_K..(r + 1) * GLOBAL_K];
            for k in 0..GLOBAL_K {
                s += grow[k] * glob[k];
            }
            let hc = s.clamp(0.0, 1.0);
            h1[j] = hc + hc * self.film_g[fg_off + j] + self.film_b[fg_off + j];
        }
        let orow = &self.out_w[bucket * 16..(bucket + 1) * 16];
        let mut o = self.out_b[bucket];
        for j in 0..16 {
            o += orow[j] * h1[j];
        }
        o
    }

    #[inline]
    pub fn forward_with_dis(&self, b: &Board) -> (f32, i32) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2") {
            return unsafe { self.forward_avx2_kernel::<T5A_PREFETCH_K>(b) };
        }
        self.forward_int_scalar(b)
    }

    fn forward_int_scalar(&self, b: &Board) -> (f32, i32) {
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4(b.me(), b.opp(), &mut idx);
        let empties = b.empty().count_ones() as usize;
        let bucket = (empties * self.buckets / 50).min(self.buckets - 1);
        let (db_us, _, gi) = nnfeat::global_features_int(b);

        let mut acc = [0i32; 64];
        acc.copy_from_slice(&self.lut_b_i32[..64]);
        for &id in &idx {
            let row = &self.lut_i16[id as usize * 64..(id as usize + 1) * 64];
            for c in 0..64 {
                acc[c] += row[c] as i32;
            }
        }
        let drow = &self.dtab_i32[db_us * 64..(db_us + 1) * 64];
        let sh_x = self.sh_lut - 10;
        let half_x = if sh_x > 0 { 1i32 << (sh_x - 1) } else { 0 };
        let mut x_i16 = [0i16; 64];
        for c in 0..64 {
            x_i16[c] = ((acc[c] + drow[c] + half_x) >> sh_x).clamp(0, 1024) as i16;
        }

        let mut h1_i16 = [0i16; 16];
        let sh_hc = self.sh_w1;
        let half1 = 1i32 << (sh_hc - 1);
        let fg_off = (bucket * DELTA_BINS + db_us) * 16;
        for j in 0..16 {
            let r = bucket * 16 + j;
            let row = &self.l1_w_i16[r * 64..(r + 1) * 64];
            let mut s = self.l1_b_i32[r];
            for k in 0..64 {
                s += x_i16[k] as i32 * row[k] as i32;
            }
            let grow = &self.l1_gw_i32[r * GLOBAL_K..(r + 1) * GLOBAL_K];
            for k in 0..GLOBAL_K {
                s += grow[k] * gi[k];
            }
            let hc = ((s + half1) >> sh_hc).clamp(0, 1024);
            let fx = ((hc << 8) + hc * self.film_g_i32[fg_off + j] + self.film_b_i32[fg_off + j] + 128) >> 8;
            h1_i16[j] = fx.clamp(-32766, 32766) as i16;
        }
        let orow = &self.out_w_i16[bucket * 16..(bucket + 1) * 16];
        let mut os = self.out_b_i32[bucket];
        for j in 0..16 {
            os += orow[j] as i32 * h1_i16[j] as i32;
        }
        let drow = &self.dis_w_i16[bucket * 16..(bucket + 1) * 16];
        let mut ds = self.dis_b_i32[bucket];
        if self.has_dis {
            for j in 0..16 {
                ds += drow[j] as i32 * h1_i16[j] as i32;
            }
        }
        let eval_logit = os as f32 * self.inv_out_scale;
        let dis_cp = if self.has_dis {
            let sh = 10 + self.sh_out;
            let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
            ((prod >> sh) as i32).clamp(0, 30000)
        } else {
            0
        };
        (eval_logit, dis_cp)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi2")]
    unsafe fn forward_avx2_kernel<const PF: usize>(&self, b: &Board) -> (f32, i32) {
        use std::arch::x86_64::*;
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4_bmi2(b.me(), b.opp(), &mut idx);
        let empties = b.empty().count_ones() as usize;
        let bucket = (empties * self.buckets / 50).min(self.buckets - 1);
        let (db_us, _, gi) = nnfeat::global_features_int(b);

        // Guardrail #2: all 49 i16 LUT rows + bias + delta_tab accumulated in 8 i32 YMMs!
        let bp = self.lut_b_i32.0.as_ptr() as *const __m256i;
        let mut r0 = _mm256_loadu_si256(bp);
        let mut r1 = _mm256_loadu_si256(bp.add(1));
        let mut r2 = _mm256_loadu_si256(bp.add(2));
        let mut r3 = _mm256_loadu_si256(bp.add(3));
        let mut r4 = _mm256_loadu_si256(bp.add(4));
        let mut r5 = _mm256_loadu_si256(bp.add(5));
        let mut r6 = _mm256_loadu_si256(bp.add(6));
        let mut r7 = _mm256_loadu_si256(bp.add(7));

        let lp = self.lut_i16.0.as_ptr();
        for i in 0..SQUARES {
            if PF > 0 && i + PF < SQUARES {
                let nidx = *idx.get_unchecked(i + PF) as usize;
                _mm_prefetch(lp.add(nidx * 64) as *const i8, _MM_HINT_T0);
            }
            let id = *idx.get_unchecked(i) as usize;
            let p = lp.add(id * 64) as *const __m128i;
            r0 = _mm256_add_epi32(r0, _mm256_cvtepi16_epi32(_mm_loadu_si128(p)));
            r1 = _mm256_add_epi32(r1, _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(1))));
            r2 = _mm256_add_epi32(r2, _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(2))));
            r3 = _mm256_add_epi32(r3, _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(3))));
            r4 = _mm256_add_epi32(r4, _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(4))));
            r5 = _mm256_add_epi32(r5, _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(5))));
            r6 = _mm256_add_epi32(r6, _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(6))));
            r7 = _mm256_add_epi32(r7, _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(7))));
        }

        let dp = self.dtab_i32.0.as_ptr().add(db_us * 64) as *const __m256i;
        let z = _mm256_setzero_si256();
        let top1024 = _mm256_set1_epi32(1024);
        let sh_x = self.sh_lut as i32 - 10;
        let sh_xv = _mm256_set1_epi32(sh_x);
        let half_x = _mm256_set1_epi32(if sh_x > 0 { 1i32 << (sh_x - 1) } else { 0 });
        let cvt_x = |acc_v: __m256i, d_ptr: *const __m256i| -> __m256i {
            let s = _mm256_add_epi32(_mm256_add_epi32(acc_v, _mm256_loadu_si256(d_ptr)), half_x);
            _mm256_min_epi32(_mm256_max_epi32(_mm256_srav_epi32(s, sh_xv), z), top1024)
        };
        let x0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(cvt_x(r0, dp), cvt_x(r1, dp.add(1))));
        let x1 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(cvt_x(r2, dp.add(2)), cvt_x(r3, dp.add(3))));
        let x2 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(cvt_x(r4, dp.add(4)), cvt_x(r5, dp.add(5))));
        let x3 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(cvt_x(r6, dp.add(6)), cvt_x(r7, dp.add(7))));

        // Strict-integer L1 (64 -> 16) via vpmaddwd + l1_gw_i32 + FiLM
        let wp = self.l1_w_i16.0.as_ptr().add(bucket * 16 * 64) as *const __m256i;
        let l1bp = self.l1_b_i32.0.as_ptr().add(bucket * 16);
        let l1gp = self.l1_gw_i32.0.as_ptr().add(bucket * 16 * GLOBAL_K);

        let mut hc_arr = [0i32; 16];
        for o4 in (0..16).step_by(4) {
            let dot = |row_ptr: *const __m256i| -> __m256i {
                let d0 = _mm256_madd_epi16(x0, _mm256_loadu_si256(row_ptr));
                let d1 = _mm256_madd_epi16(x1, _mm256_loadu_si256(row_ptr.add(1)));
                let d2 = _mm256_madd_epi16(x2, _mm256_loadu_si256(row_ptr.add(2)));
                let d3 = _mm256_madd_epi16(x3, _mm256_loadu_si256(row_ptr.add(3)));
                _mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3))
            };
            let s0 = dot(wp.add(o4 * 4));
            let s1 = dot(wp.add((o4 + 1) * 4));
            let s2 = dot(wp.add((o4 + 2) * 4));
            let s3 = dot(wp.add((o4 + 3) * 4));

            let h01 = _mm256_hadd_epi32(s0, s1);
            let h23 = _mm256_hadd_epi32(s2, s3);
            let h0123 = _mm256_hadd_epi32(h01, h23);
            let dot4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256::<1>(h0123));
            let sums = _mm_add_epi32(dot4, _mm_loadu_si128(l1bp.add(o4) as *const __m128i));

            let mut tmp = [0i32; 4];
            _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, sums);
            for j in 0..4 {
                let gr = l1gp.add((o4 + j) * GLOBAL_K);
                tmp[j] += *gr * gi[0]
                    + *gr.add(1) * gi[1]
                    + *gr.add(2) * gi[2]
                    + *gr.add(3) * gi[3]
                    + *gr.add(4) * gi[4]
                    + *gr.add(5) * gi[5];
            }
            _mm_storeu_si128(
                hc_arr.as_mut_ptr().add(o4) as *mut __m128i,
                _mm_loadu_si128(tmp.as_ptr() as *const __m128i),
            );
        }

        // Vectorized CReLU + FiLM across 16 dims -> h1_i16 at 2^10 = 1024
        let sh_hc = self.sh_w1 as i32;
        let sh1v = _mm256_set1_epi32(sh_hc);
        let half1 = _mm256_set1_epi32(1i32 << (sh_hc - 1));
        let fg_off = (bucket * DELTA_BINS + db_us) * 16;
        let fgp = self.film_g_i32.0.as_ptr().add(fg_off) as *const __m256i;
        let fbp = self.film_b_i32.0.as_ptr().add(fg_off) as *const __m256i;
        let rnd128 = _mm256_set1_epi32(128);
        let lo_cap = _mm256_set1_epi32(-32766);
        let hi_cap = _mm256_set1_epi32(32766);

        let film_chunk = |v_in: __m256i, fg: __m256i, fb: __m256i| -> __m256i {
            let hc = _mm256_min_epi32(
                _mm256_max_epi32(_mm256_srav_epi32(_mm256_add_epi32(v_in, half1), sh1v), z),
                top1024,
            );
            let shifted = _mm256_slli_epi32::<8>(hc);
            let prod = _mm256_mullo_epi32(hc, fg);
            let fx = _mm256_srai_epi32::<8>(_mm256_add_epi32(_mm256_add_epi32(shifted, prod), _mm256_add_epi32(fb, rnd128)));
            _mm256_min_epi32(_mm256_max_epi32(fx, lo_cap), hi_cap)
        };
        let f_lo = film_chunk(
            _mm256_loadu_si256(hc_arr.as_ptr() as *const __m256i),
            _mm256_loadu_si256(fgp),
            _mm256_loadu_si256(fbp),
        );
        let f_hi = film_chunk(
            _mm256_loadu_si256(hc_arr.as_ptr().add(8) as *const __m256i),
            _mm256_loadu_si256(fgp.add(1)),
            _mm256_loadu_si256(fbp.add(1)),
        );
        let h1_i16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(f_lo, f_hi));

        // Final 16-dim dot products for out + dis
        let op = self.out_w_i16.0.as_ptr().add(bucket * 16) as *const __m256i;
        let od = _mm256_madd_epi16(h1_i16, _mm256_loadu_si256(op));
        let o128 = _mm_add_epi32(_mm256_castsi256_si128(od), _mm256_extracti128_si256::<1>(od));
        let o64 = _mm_add_epi32(o128, _mm_shuffle_epi32::<0x4E>(o128));
        let o32 = _mm_add_epi32(o64, _mm_shuffle_epi32::<0xB1>(o64));
        let os = _mm_cvtsi128_si32(o32) + *self.out_b_i32.0.get_unchecked(bucket);

        let dis_cp = if self.has_dis {
            let dp = self.dis_w_i16.0.as_ptr().add(bucket * 16) as *const __m256i;
            let dd = _mm256_madd_epi16(h1_i16, _mm256_loadu_si256(dp));
            let d128 = _mm_add_epi32(_mm256_castsi256_si128(dd), _mm256_extracti128_si256::<1>(dd));
            let d64 = _mm_add_epi32(d128, _mm_shuffle_epi32::<0x4E>(d128));
            let d32 = _mm_add_epi32(d64, _mm_shuffle_epi32::<0xB1>(d64));
            let ds = _mm_cvtsi128_si32(d32) + *self.dis_b_i32.0.get_unchecked(bucket);
            let sh = 10 + self.sh_out;
            let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
            ((prod >> sh) as i32).clamp(0, 30000)
        } else {
            0
        };
        (os as f32 * self.inv_out_scale, dis_cp)
    }
}

impl Tnn5B {
    #[allow(clippy::too_many_arguments)]
    fn build(
        fingerprint: u64,
        entries: usize,
        width: usize,
        l1: usize,
        l2: usize,
        buckets: usize,
        has_dis: bool,
        lut: Vec<f32>,
        dw: Vec<f32>,
        dw_b: Vec<f32>,
        dtab: Vec<f32>,
        l1_w: Vec<f32>,
        l1_b: Vec<f32>,
        l1_gw: Vec<f32>,
        film_g: Vec<f32>,
        film_b: Vec<f32>,
        l2_w: Vec<f32>,
        l2_b: Vec<f32>,
        out_w: Vec<f32>,
        out_b: Vec<f32>,
        dis_w: Vec<f32>,
        dis_b: Vec<f32>,
    ) -> Self {
        let sh_dw = pick_pow2_i16(&dw, 10, 14);
        let ml = max_abs(&lut);
        // Pick sh_grid in 6..=10 so 8 * max|lut| * 2^sh_grid <= 32000 (rad4 sum fits i16)
        // AND sh_y = sh_grid + sh_dw - 15 is in 4..=9 (49 * 2^sh_y <= 25088 < 32767 for glob pool).
        let mut sh_grid = 6u8;
        for sg in 6..=10u8 {
            let sy = sg as i32 + sh_dw as i32 - 15;
            if (8.0 * ml * (1u32 << sg) as f32).round() <= 32000.0 && (4..=9).contains(&sy) {
                sh_grid = sg;
            }
        }
        let sh_y = (sh_grid as i32 + sh_dw as i32 - 15) as u8;

        let sh_w1 = pick_pow2_i16(&l1_w, 8, 12);
        let sh_w2 = pick_pow2_i16(&l2_w, 8, 12);
        let mut sh_out = pick_pow2_i16(&out_w, 4, 12);
        sh_out = sh_out.min(pick_pow2_i16(&dis_w, 4, 12));

        let q_l1_in = (1u64 << (sh_y + sh_w1)) as f64;
        let l1_b_i32: Vec<i32> = l1_b.iter().map(|&x| (x as f64 * q_l1_in).round() as i32).collect();
        let mut l1_gw_i32 = Vec::with_capacity(l1_gw.len());
        for (idx, &w) in l1_gw.iter().enumerate() {
            let k = idx % GLOBAL_K;
            l1_gw_i32.push(((w as f64 * q_l1_in) / GLOBAL_DIV[k]).round() as i32);
        }
        let film_g_i32: Vec<i32> = film_g.iter().map(|&x| (x * 256.0).round() as i32).collect();
        let film_b_i32: Vec<i32> = film_b.iter().map(|&x| (x * 262144.0).round() as i32).collect();

        let q_l2_in = (1u64 << (10 + sh_w2)) as f64;
        let l2_b_i32: Vec<i32> = l2_b.iter().map(|&x| (x as f64 * q_l2_in).round() as i32).collect();

        let out_scale = (1u64 << (10 + sh_out)) as f64;
        let out_b_i32: Vec<i32> = out_b.iter().map(|&x| (x as f64 * out_scale).round() as i32).collect();
        let dis_b_i32: Vec<i32> = dis_b.iter().map(|&x| (x as f64 * out_scale).round() as i32).collect();

        Self {
            fingerprint,
            entries,
            width,
            l1,
            l2,
            buckets,
            has_dis,
            lut_i16: Aligned::from_vec(quantize_i16_vec(&lut, sh_grid)),
            dw_i16: Aligned::from_vec(quantize_i16_vec(&dw, sh_dw)),
            dw_b_i16: Aligned::from_vec(quantize_i16_vec(&dw_b, sh_y)),
            dtab_i16: Aligned::from_vec(quantize_i16_vec(&dtab, sh_y)),
            l1_w_i16: Aligned::from_vec(quantize_i16_vec(&l1_w, sh_w1)),
            l1_b_i32: Aligned::from_vec(l1_b_i32),
            l1_gw_i32: Aligned::from_vec(l1_gw_i32),
            film_g_i32: Aligned::from_vec(film_g_i32),
            film_b_i32: Aligned::from_vec(film_b_i32),
            l2_w_i16: Aligned::from_vec(quantize_i16_vec(&l2_w, sh_w2)),
            l2_b_i32: Aligned::from_vec(l2_b_i32),
            out_w_i16: Aligned::from_vec(quantize_i16_vec(&out_w, sh_out)),
            out_b_i32: Aligned::from_vec(out_b_i32),
            dis_w_i16: Aligned::from_vec(quantize_i16_vec(&dis_w, sh_out)),
            dis_b_i32: Aligned::from_vec(dis_b_i32),
            inv_out_scale: (1.0 / out_scale) as f32,
            sh_y,
            sh_dw,
            sh_w1,
            sh_w2,
            sh_out,
            lut,
            dw,
            dw_b,
            dtab,
            l1_w,
            l1_b,
            l1_gw,
            film_g,
            film_b,
            l2_w,
            l2_b,
            out_w,
            out_b,
        }
    }

    pub fn forward_f32(&self, b: &Board) -> f32 {
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4(b.me(), b.opp(), &mut idx);
        let empties = b.empty().count_ones() as usize;
        let bucket = (empties * self.buckets / 50).min(self.buckets - 1);
        let (db_us, _, glob) = nnfeat::global_features(b);
        let w = self.width;
        let pdim = POOL_REGIONS * w;

        let mut x = [[0.0f32; 32]; SQUARES];
        for sq in 0..SQUARES {
            let id = idx[sq] as usize;
            x[sq][..w].copy_from_slice(&self.lut[id * w..(id + 1) * w]);
        }

        let mut pools = [[0.0f32; 32]; POOL_REGIONS];
        let tab = pat3::tables();
        for sq in 0..SQUARES {
            let r0 = (sq / 7) as i32;
            let c0 = (sq % 7) as i32;
            let mut rad_sum = [[0.0f32; 32]; D4_RADII];
            for src in 0..SQUARES {
                let dr = ((src / 7) as i32 - r0).abs();
                let dc = ((src % 7) as i32 - c0).abs();
                let rad = match (dr.min(dc), dr.max(dc)) {
                    (0, 0) => Some(0),
                    (0, 1) => Some(1),
                    (1, 1) => Some(2),
                    (0, 2) => Some(3),
                    (1, 2) => Some(4),
                    (2, 2) => Some(5),
                    _ => None,
                };
                if let Some(ri) = rad {
                    for c in 0..w {
                        rad_sum[ri][c] += x[src][c];
                    }
                }
            }
            let g = tab.sq_pool_group[sq] as usize;
            for c in 0..w {
                let mut m = x[sq][c] + self.dw_b[c];
                for ri in 0..D4_RADII {
                    m += self.dw[ri * w + c] * rad_sum[ri][c];
                }
                let y = m.clamp(0.0, 1.0);
                pools[0][c] += y * (1.0 / 16.0);
                let gs = if g < 3 { 1.0 / 8.0 } else { 1.0 / 4.0 };
                pools[1 + g][c] += y * gs;
            }
        }

        let mut p_in = [0.0f32; 160];
        let drow = &self.dtab[db_us * pdim..(db_us + 1) * pdim];
        for reg in 0..POOL_REGIONS {
            for c in 0..w {
                let k = reg * w + c;
                p_in[k] = (pools[reg][c] + drow[k]).clamp(0.0, 1.0);
            }
        }

        let mut h1 = [0.0f32; 64];
        let fg_off = (bucket * DELTA_BINS + db_us) * 64;
        for j in 0..64 {
            let r = bucket * 64 + j;
            let row = &self.l1_w[r * pdim..(r + 1) * pdim];
            let mut s = self.l1_b[r];
            for k in 0..pdim {
                s += row[k] * p_in[k];
            }
            let grow = &self.l1_gw[r * GLOBAL_K..(r + 1) * GLOBAL_K];
            for k in 0..GLOBAL_K {
                s += grow[k] * glob[k];
            }
            let hc = s.clamp(0.0, 1.0);
            h1[j] = hc + hc * self.film_g[fg_off + j] + self.film_b[fg_off + j];
        }

        let mut h1_c = [0.0f32; 64];
        for j in 0..64 {
            h1_c[j] = h1[j].clamp(0.0, 1.0);
        }
        let mut h2 = [0.0f32; 32];
        for j in 0..32 {
            let r = bucket * 32 + j;
            let row = &self.l2_w[r * 64..(r + 1) * 64];
            let mut s = self.l2_b[r];
            for k in 0..64 {
                s += row[k] * h1_c[k];
            }
            h2[j] = s.clamp(0.0, 1.0);
        }

        let orow = &self.out_w[bucket * 96..(bucket + 1) * 96];
        let mut o = self.out_b[bucket];
        for j in 0..64 {
            o += orow[j] * h1[j];
        }
        for j in 0..32 {
            o += orow[64 + j] * h2[j];
        }
        o
    }

    #[inline]
    pub fn forward_with_dis(&self, b: &Board) -> (f32, i32) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2") {
            return unsafe { self.forward_avx2_kernel::<T5B_PREFETCH_K>(b) };
        }
        self.forward_int_scalar(b)
    }

    fn forward_int_scalar(&self, b: &Board) -> (f32, i32) {
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4(b.me(), b.opp(), &mut idx);
        let empties = b.empty().count_ones() as usize;
        let bucket = (empties * self.buckets / 50).min(self.buckets - 1);
        let (db_us, _, gi) = nnfeat::global_features_int(b);
        let w = self.width;
        let pdim = POOL_REGIONS * w;

        let mut grid = [[0i16; 32]; 121];
        for r in 0..7usize {
            for c in 0..7usize {
                let id = idx[r * 7 + c] as usize;
                let row = &self.lut_i16[id * w..(id + 1) * w];
                grid[(r + 2) * 11 + (c + 2)][..w].copy_from_slice(row);
            }
        }
        let mut g = [[0i16; 32]; 4];
        let tab = pat3::tables();
        let top_y = 1i16 << self.sh_y;
        let res_shift = 15 - self.sh_dw as i32;
        let mut sq = 0usize;
        for r in 2..9usize {
            for c in 2..9usize {
                let base = r * 11 + c;
                let center = grid[base];
                let mut sums = [[0i16; 32]; 6];
                for ch in 0..w {
                    sums[0][ch] = center[ch];
                    sums[1][ch] = grid[base - 11][ch] + grid[base + 11][ch] + grid[base - 1][ch] + grid[base + 1][ch];
                    sums[2][ch] = grid[base - 12][ch] + grid[base - 10][ch] + grid[base + 10][ch] + grid[base + 12][ch];
                    sums[3][ch] = grid[base - 22][ch] + grid[base + 22][ch] + grid[base - 2][ch] + grid[base + 2][ch];
                    sums[4][ch] = grid[base - 23][ch] + grid[base - 21][ch] + grid[base + 21][ch] + grid[base + 23][ch]
                        + grid[base - 13][ch] + grid[base - 9][ch] + grid[base + 9][ch] + grid[base + 13][ch];
                    sums[5][ch] = grid[base - 24][ch] + grid[base - 20][ch] + grid[base + 20][ch] + grid[base + 24][ch];
                }
                let grp = tab.sq_pool_group[sq] as usize;
                for ch in 0..w {
                    let mut m = (center[ch] >> res_shift) as i32 + self.dw_b_i16[ch] as i32;
                    for ri in 0..6 {
                        let prod = (sums[ri][ch] as i32 * self.dw_i16[ri * w + ch] as i32 + 16384) >> 15;
                        m += prod;
                    }
                    g[grp][ch] += (m.clamp(0, top_y as i32)) as i16;
                }
                sq += 1;
            }
        }
        let drow = &self.dtab_i16[db_us * pdim..(db_us + 1) * pdim];
        let mut p_i16 = [0i16; 160];
        let shifts = [4i32, 3, 3, 3, 2];
        for ch in 0..w {
            let glob = g[0][ch] + g[1][ch] + g[2][ch] + g[3][ch];
            let vals = [glob, g[0][ch], g[1][ch], g[2][ch], g[3][ch]];
            for reg in 0..5 {
                let s = shifts[reg];
                let q = (vals[reg] + (1i16 << (s - 1))) >> s;
                p_i16[reg * w + ch] = q.saturating_add(drow[reg * w + ch]).clamp(0, top_y);
            }
        }

        let mut h1_i16 = [0i16; 64];
        let mut h1_c = [0i16; 64];
        let sh_hc = self.sh_y as i32 + self.sh_w1 as i32 - 10;
        let half1 = 1i32 << (sh_hc - 1);
        let fg_off = (bucket * DELTA_BINS + db_us) * 64;
        for j in 0..64 {
            let r = bucket * 64 + j;
            let row = &self.l1_w_i16[r * pdim..(r + 1) * pdim];
            let mut s = self.l1_b_i32[r];
            for k in 0..pdim {
                s += p_i16[k] as i32 * row[k] as i32;
            }
            let grow = &self.l1_gw_i32[r * GLOBAL_K..(r + 1) * GLOBAL_K];
            for k in 0..GLOBAL_K {
                s += grow[k] * gi[k];
            }
            let hc = ((s + half1) >> sh_hc).clamp(0, 1024);
            let fx = ((hc << 8) + hc * self.film_g_i32[fg_off + j] + self.film_b_i32[fg_off + j] + 128) >> 8;
            let h1v = fx.clamp(-32766, 32766) as i16;
            h1_i16[j] = h1v;
            h1_c[j] = h1v.clamp(0, 1024);
        }

        let mut h2_i16 = [0i16; 32];
        let half2 = 1i32 << (self.sh_w2 - 1);
        for j in 0..32 {
            let r = bucket * 32 + j;
            let row = &self.l2_w_i16[r * 64..(r + 1) * 64];
            let mut s = self.l2_b_i32[r];
            for k in 0..64 {
                s += h1_c[k] as i32 * row[k] as i32;
            }
            h2_i16[j] = ((s + half2) >> self.sh_w2).clamp(0, 1024) as i16;
        }

        let orow = &self.out_w_i16[bucket * 96..(bucket + 1) * 96];
        let mut os = self.out_b_i32[bucket];
        for j in 0..64 {
            os += orow[j] as i32 * h1_i16[j] as i32;
        }
        for j in 0..32 {
            os += orow[64 + j] as i32 * h2_i16[j] as i32;
        }

        let dis_cp = if self.has_dis {
            let drow = &self.dis_w_i16[bucket * 96..(bucket + 1) * 96];
            let mut ds = self.dis_b_i32[bucket];
            for j in 0..64 {
                ds += drow[j] as i32 * h1_i16[j] as i32;
            }
            for j in 0..32 {
                ds += drow[64 + j] as i32 * h2_i16[j] as i32;
            }
            let sh = 10 + self.sh_out;
            let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
            ((prod >> sh) as i32).clamp(0, 30000)
        } else {
            0
        };
        (os as f32 * self.inv_out_scale, dis_cp)
    }

    /// Guardrail #1: L1d-hot 11x11x16 i16 grid -> fused D4DW5 -> CReLU -> g0..g3 registers -> single-shot pool+dtab -> i16 MLP
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi2")]
    unsafe fn forward_avx2_kernel<const PF: usize>(&self, b: &Board) -> (f32, i32) {
        if self.width == 16 {
            self.forward_avx2_w16::<PF>(b)
        } else {
            self.forward_avx2_w32::<PF>(b)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi2")]
    unsafe fn forward_avx2_w16<const PF: usize>(&self, b: &Board) -> (f32, i32) {
        use std::arch::x86_64::*;
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4_bmi2(b.me(), b.opp(), &mut idx);
        let empties = b.empty().count_ones() as usize;
        let bucket = (empties * self.buckets / 50).min(self.buckets - 1);
        let (db_us, _, gi) = nnfeat::global_features_int(b);

        // Zero-padded 11x11x16 i16 grid (3.87 KB L1d-hot)
        let mut grid = [_mm256_setzero_si256(); 121];
        let lp = self.lut_i16.0.as_ptr();
        for r in 0..7usize {
            for c in 0..7usize {
                let sq = r * 7 + c;
                if PF > 0 && sq + PF < SQUARES {
                    let nidx = *idx.get_unchecked(sq + PF) as usize;
                    _mm_prefetch(lp.add(nidx * 16) as *const i8, _MM_HINT_T0);
                }
                let id = *idx.get_unchecked(sq) as usize;
                *grid.get_unchecked_mut((r + 2) * 11 + (c + 2)) =
                    _mm256_loadu_si256(lp.add(id * 16) as *const __m256i);
            }
        }

        let z = _mm256_setzero_si256();
        let top_y = _mm256_set1_epi16(1i16 << self.sh_y);
        let res_sh = _mm_cvtsi32_si128(15 - self.sh_dw as i32);
        let dwb = _mm256_loadu_si256(self.dw_b_i16.0.as_ptr() as *const __m256i);
        let wptr = self.dw_i16.0.as_ptr() as *const __m256i;
        let w0 = _mm256_loadu_si256(wptr);
        let w1 = _mm256_loadu_si256(wptr.add(1));
        let w2 = _mm256_loadu_si256(wptr.add(2));
        let w3 = _mm256_loadu_si256(wptr.add(3));
        let w4 = _mm256_loadu_si256(wptr.add(4));
        let w5 = _mm256_loadu_si256(wptr.add(5));

        let mut g0 = z;
        let mut g1 = z;
        let mut g2 = z;
        let mut g3 = z;
        let tab = pat3::tables();

        let mut sq = 0usize;
        for r in 2..9usize {
            for c in 2..9usize {
                let base = r * 11 + c;
                let sg = |a: isize, b: isize, d: isize, e: isize| -> __m256i {
                    _mm256_add_epi16(
                        _mm256_add_epi16(*grid.get_unchecked((base as isize + a) as usize), *grid.get_unchecked((base as isize + b) as usize)),
                        _mm256_add_epi16(*grid.get_unchecked((base as isize + d) as usize), *grid.get_unchecked((base as isize + e) as usize)),
                    )
                };
                let center = *grid.get_unchecked(base);
                let s1 = sg(-11, 11, -1, 1);
                let s2 = sg(-12, -10, 10, 12);
                let s3 = sg(-22, 22, -2, 2);
                let s4 = _mm256_add_epi16(sg(-23, -21, 21, 23), sg(-13, -9, 9, 13));
                let s5 = sg(-24, -20, 20, 24);

                let a0 = _mm256_add_epi16(_mm256_mulhrs_epi16(center, w0), _mm256_mulhrs_epi16(s1, w1));
                let a1 = _mm256_add_epi16(_mm256_mulhrs_epi16(s2, w2), _mm256_mulhrs_epi16(s3, w3));
                let a2 = _mm256_add_epi16(_mm256_mulhrs_epi16(s4, w4), _mm256_mulhrs_epi16(s5, w5));
                let mixed = _mm256_add_epi16(_mm256_add_epi16(a0, a1), a2);

                let c_res = _mm256_sra_epi16(center, res_sh);
                let act = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(_mm256_adds_epi16(c_res, dwb), mixed), z), top_y);
                match *tab.sq_pool_group.get_unchecked(sq) {
                    0 => g0 = _mm256_add_epi16(g0, act),
                    1 => g1 = _mm256_add_epi16(g1, act),
                    2 => g2 = _mm256_add_epi16(g2, act),
                    _ => g3 = _mm256_add_epi16(g3, act),
                }
                sq += 1;
            }
        }

        // Guardrail #2: single-shot rescale right before MLP (+ dtab_i16) -> 5 i16 YMMs directly!
        let glob = _mm256_add_epi16(_mm256_add_epi16(g0, g1), _mm256_add_epi16(g2, g3));
        let dp = self.dtab_i16.0.as_ptr().add(db_us * 80) as *const __m256i;
        let rnd4 = _mm256_set1_epi16(8);
        let rnd3 = _mm256_set1_epi16(4);
        let rnd2 = _mm256_set1_epi16(2);

        let pv0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(_mm256_srai_epi16::<4>(_mm256_adds_epi16(glob, rnd4)), _mm256_loadu_si256(dp)), z), top_y);
        let pv1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(_mm256_srai_epi16::<3>(_mm256_adds_epi16(g0, rnd3)), _mm256_loadu_si256(dp.add(1))), z), top_y);
        let pv2 = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(_mm256_srai_epi16::<3>(_mm256_adds_epi16(g1, rnd3)), _mm256_loadu_si256(dp.add(2))), z), top_y);
        let pv3 = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(_mm256_srai_epi16::<3>(_mm256_adds_epi16(g2, rnd3)), _mm256_loadu_si256(dp.add(3))), z), top_y);
        let pv4 = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(_mm256_srai_epi16::<2>(_mm256_adds_epi16(g3, rnd2)), _mm256_loadu_si256(dp.add(4))), z), top_y);

        // Strict-integer L1 (80 -> 64) via vpmaddwd (5 YMMs per row)
        let wp = self.l1_w_i16.0.as_ptr().add(bucket * 64 * 80) as *const __m256i;
        let l1bp = self.l1_b_i32.0.as_ptr().add(bucket * 64);
        let l1gp = self.l1_gw_i32.0.as_ptr().add(bucket * 64 * GLOBAL_K);

        let mut h1_raw = [0i32; 64];
        for o4 in (0..64).step_by(4) {
            let dot = |p: *const __m256i| -> __m256i {
                let d0 = _mm256_madd_epi16(pv0, _mm256_loadu_si256(p));
                let d1 = _mm256_madd_epi16(pv1, _mm256_loadu_si256(p.add(1)));
                let d2 = _mm256_madd_epi16(pv2, _mm256_loadu_si256(p.add(2)));
                let d3 = _mm256_madd_epi16(pv3, _mm256_loadu_si256(p.add(3)));
                let d4 = _mm256_madd_epi16(pv4, _mm256_loadu_si256(p.add(4)));
                _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3)), d4)
            };
            let h01 = _mm256_hadd_epi32(dot(wp.add(o4 * 5)), dot(wp.add((o4 + 1) * 5)));
            let h23 = _mm256_hadd_epi32(dot(wp.add((o4 + 2) * 5)), dot(wp.add((o4 + 3) * 5)));
            let h0123 = _mm256_hadd_epi32(h01, h23);
            let sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256::<1>(h0123));
            let sums = _mm_add_epi32(sum4, _mm_loadu_si128(l1bp.add(o4) as *const __m128i));

            let mut tmp = [0i32; 4];
            _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, sums);
            for j in 0..4 {
                let gr = l1gp.add((o4 + j) * GLOBAL_K);
                tmp[j] += *gr * gi[0]
                    + *gr.add(1) * gi[1]
                    + *gr.add(2) * gi[2]
                    + *gr.add(3) * gi[3]
                    + *gr.add(4) * gi[4]
                    + *gr.add(5) * gi[5];
            }
            _mm_storeu_si128(
                h1_raw.as_mut_ptr().add(o4) as *mut __m128i,
                _mm_loadu_si128(tmp.as_ptr() as *const __m128i),
            );
        }

        self.avx2_finish_head(&h1_raw, bucket, db_us)
    }

    /// Two-half 16-lane AVX2 frontend for width = 32 (B3-32-D4DW5), reusing one L1d-hot grid[121] to avoid register spills.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi2")]
    unsafe fn forward_avx2_w32<const PF: usize>(&self, b: &Board) -> (f32, i32) {
        use std::arch::x86_64::*;
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4_bmi2(b.me(), b.opp(), &mut idx);
        let empties = b.empty().count_ones() as usize;
        let bucket = (empties * self.buckets / 50).min(self.buckets - 1);
        let (db_us, _, gi) = nnfeat::global_features_int(b);

        let z = _mm256_setzero_si256();
        let top_y = _mm256_set1_epi16(1i16 << self.sh_y);
        let res_sh = _mm_cvtsi32_si128(15 - self.sh_dw as i32);
        let rnd4 = _mm256_set1_epi16(8);
        let rnd3 = _mm256_set1_epi16(4);
        let rnd2 = _mm256_set1_epi16(2);
        let lp = self.lut_i16.0.as_ptr();
        let tab = pat3::tables();
        let mut grid = [_mm256_setzero_si256(); 121];
        let mut pv_lo = [z; 5];
        let mut pv_hi = [z; 5];

        for h in 0..2usize {
            for r in 0..7usize {
                for c in 0..7usize {
                    let sq = r * 7 + c;
                    if PF > 0 && sq + PF < SQUARES {
                        let nidx = *idx.get_unchecked(sq + PF) as usize;
                        _mm_prefetch(lp.add(nidx * 32 + h * 16) as *const i8, _MM_HINT_T0);
                    }
                    let id = *idx.get_unchecked(sq) as usize;
                    *grid.get_unchecked_mut((r + 2) * 11 + (c + 2)) =
                        _mm256_loadu_si256(lp.add(id * 32 + h * 16) as *const __m256i);
                }
            }

            let dwb = _mm256_loadu_si256(self.dw_b_i16.0.as_ptr().add(h * 16) as *const __m256i);
            let wptr = self.dw_i16.0.as_ptr() as *const __m256i;
            let w0 = _mm256_loadu_si256(wptr.add(h));
            let w1 = _mm256_loadu_si256(wptr.add(2 + h));
            let w2 = _mm256_loadu_si256(wptr.add(4 + h));
            let w3 = _mm256_loadu_si256(wptr.add(6 + h));
            let w4 = _mm256_loadu_si256(wptr.add(8 + h));
            let w5 = _mm256_loadu_si256(wptr.add(10 + h));

            let mut g0 = z;
            let mut g1 = z;
            let mut g2 = z;
            let mut g3 = z;
            let mut sq = 0usize;
            for r in 2..9usize {
                for c in 2..9usize {
                    let base = r * 11 + c;
                    let sg = |a: isize, b: isize, d: isize, e: isize| -> __m256i {
                        _mm256_add_epi16(
                            _mm256_add_epi16(*grid.get_unchecked((base as isize + a) as usize), *grid.get_unchecked((base as isize + b) as usize)),
                            _mm256_add_epi16(*grid.get_unchecked((base as isize + d) as usize), *grid.get_unchecked((base as isize + e) as usize)),
                        )
                    };
                    let center = *grid.get_unchecked(base);
                    let s1 = sg(-11, 11, -1, 1);
                    let s2 = sg(-12, -10, 10, 12);
                    let s3 = sg(-22, 22, -2, 2);
                    let s4 = _mm256_add_epi16(sg(-23, -21, 21, 23), sg(-13, -9, 9, 13));
                    let s5 = sg(-24, -20, 20, 24);

                    let a0 = _mm256_add_epi16(_mm256_mulhrs_epi16(center, w0), _mm256_mulhrs_epi16(s1, w1));
                    let a1 = _mm256_add_epi16(_mm256_mulhrs_epi16(s2, w2), _mm256_mulhrs_epi16(s3, w3));
                    let a2 = _mm256_add_epi16(_mm256_mulhrs_epi16(s4, w4), _mm256_mulhrs_epi16(s5, w5));
                    let mixed = _mm256_add_epi16(_mm256_add_epi16(a0, a1), a2);

                    let c_res = _mm256_sra_epi16(center, res_sh);
                    let act = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(_mm256_adds_epi16(c_res, dwb), mixed), z), top_y);
                    match *tab.sq_pool_group.get_unchecked(sq) {
                        0 => g0 = _mm256_add_epi16(g0, act),
                        1 => g1 = _mm256_add_epi16(g1, act),
                        2 => g2 = _mm256_add_epi16(g2, act),
                        _ => g3 = _mm256_add_epi16(g3, act),
                    }
                    sq += 1;
                }
            }

            let glob = _mm256_add_epi16(_mm256_add_epi16(g0, g1), _mm256_add_epi16(g2, g3));
            let dp = self.dtab_i16.0.as_ptr().add(db_us * 160) as *const __m256i;
            let dst = if h == 0 { &mut pv_lo } else { &mut pv_hi };
            dst[0] = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(_mm256_srai_epi16::<4>(_mm256_adds_epi16(glob, rnd4)), _mm256_loadu_si256(dp.add(h))), z), top_y);
            dst[1] = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(_mm256_srai_epi16::<3>(_mm256_adds_epi16(g0, rnd3)), _mm256_loadu_si256(dp.add(2 + h))), z), top_y);
            dst[2] = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(_mm256_srai_epi16::<3>(_mm256_adds_epi16(g1, rnd3)), _mm256_loadu_si256(dp.add(4 + h))), z), top_y);
            dst[3] = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(_mm256_srai_epi16::<3>(_mm256_adds_epi16(g2, rnd3)), _mm256_loadu_si256(dp.add(6 + h))), z), top_y);
            dst[4] = _mm256_min_epi16(_mm256_max_epi16(_mm256_adds_epi16(_mm256_srai_epi16::<2>(_mm256_adds_epi16(g3, rnd2)), _mm256_loadu_si256(dp.add(8 + h))), z), top_y);
        }

        // Strict-integer L1 (160 -> 64) via vpmaddwd (10 YMMs per row: [reg0_lo, reg0_hi, ..., reg4_lo, reg4_hi])
        let wp = self.l1_w_i16.0.as_ptr().add(bucket * 64 * 160) as *const __m256i;
        let l1bp = self.l1_b_i32.0.as_ptr().add(bucket * 64);
        let l1gp = self.l1_gw_i32.0.as_ptr().add(bucket * 64 * GLOBAL_K);

        let mut h1_raw = [0i32; 64];
        for o4 in (0..64).step_by(4) {
            let dot = |p: *const __m256i| -> __m256i {
                let mut acc = z;
                for reg in 0..5usize {
                    let lo = _mm256_madd_epi16(pv_lo[reg], _mm256_loadu_si256(p.add(reg * 2)));
                    let hi = _mm256_madd_epi16(pv_hi[reg], _mm256_loadu_si256(p.add(reg * 2 + 1)));
                    acc = _mm256_add_epi32(acc, _mm256_add_epi32(lo, hi));
                }
                acc
            };
            let h01 = _mm256_hadd_epi32(dot(wp.add(o4 * 10)), dot(wp.add((o4 + 1) * 10)));
            let h23 = _mm256_hadd_epi32(dot(wp.add((o4 + 2) * 10)), dot(wp.add((o4 + 3) * 10)));
            let h0123 = _mm256_hadd_epi32(h01, h23);
            let sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256::<1>(h0123));
            let sums = _mm_add_epi32(sum4, _mm_loadu_si128(l1bp.add(o4) as *const __m128i));

            let mut tmp = [0i32; 4];
            _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, sums);
            for j in 0..4 {
                let gr = l1gp.add((o4 + j) * GLOBAL_K);
                tmp[j] += *gr * gi[0]
                    + *gr.add(1) * gi[1]
                    + *gr.add(2) * gi[2]
                    + *gr.add(3) * gi[3]
                    + *gr.add(4) * gi[4]
                    + *gr.add(5) * gi[5];
            }
            _mm_storeu_si128(
                h1_raw.as_mut_ptr().add(o4) as *mut __m128i,
                _mm_loadu_si128(tmp.as_ptr() as *const __m128i),
            );
        }

        self.avx2_finish_head(&h1_raw, bucket, db_us)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi2")]
    unsafe fn avx2_finish_head(&self, h1_raw: &[i32; 64], bucket: usize, db_us: usize) -> (f32, i32) {
        use std::arch::x86_64::*;
        let z = _mm256_setzero_si256();
        // Vectorized CReLU + FiLM on 64 lanes -> h1_i16[64] and h1_c[64] both at scale 2^10 = 1024
        let sh_hc = self.sh_y as i32 + self.sh_w1 as i32 - 10;
        let sh1 = _mm256_set1_epi32(sh_hc);
        let half1 = _mm256_set1_epi32(1i32 << (sh_hc - 1));
        let top1024_32 = _mm256_set1_epi32(1024);
        let top1024_16 = _mm256_set1_epi16(1024);
        let fg_off = (bucket * DELTA_BINS + db_us) * 64;
        let fgp = self.film_g_i32.0.as_ptr().add(fg_off) as *const __m256i;
        let fbp = self.film_b_i32.0.as_ptr().add(fg_off) as *const __m256i;
        let rnd128 = _mm256_set1_epi32(128);
        let lo_cap = _mm256_set1_epi32(-32766);
        let hi_cap = _mm256_set1_epi32(32766);

        let mut h1_i16 = [0i16; 64];
        let mut h1_c_arr = [_mm256_setzero_si256(); 4];
        for blk in 0..4 {
            let hp = h1_raw.as_ptr().add(blk * 16) as *const __m256i;
            let fp_g = fgp.add(blk * 2);
            let fp_b = fbp.add(blk * 2);

            let do_8 = |v: __m256i, fg: __m256i, fb: __m256i| -> __m256i {
                let hc = _mm256_min_epi32(_mm256_max_epi32(_mm256_srav_epi32(_mm256_add_epi32(v, half1), sh1), z), top1024_32);
                let fx = _mm256_srai_epi32::<8>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_slli_epi32::<8>(hc), _mm256_mullo_epi32(hc, fg)),
                    _mm256_add_epi32(fb, rnd128),
                ));
                _mm256_min_epi32(_mm256_max_epi32(fx, lo_cap), hi_cap)
            };
            let v_lo = do_8(_mm256_loadu_si256(hp), _mm256_loadu_si256(fp_g), _mm256_loadu_si256(fp_b));
            let v_hi = do_8(_mm256_loadu_si256(hp.add(1)), _mm256_loadu_si256(fp_g.add(1)), _mm256_loadu_si256(fp_b.add(1)));
            let pk16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(v_lo, v_hi));
            _mm256_storeu_si256(h1_i16.as_mut_ptr().add(blk * 16) as *mut __m256i, pk16);
            h1_c_arr[blk] = _mm256_min_epi16(_mm256_max_epi16(pk16, z), top1024_16);
        }

        // Strict-integer L2 (64 -> 32) directly on h1_c_arr[0..4] (i16 at 2^10)
        let w2p = self.l2_w_i16.0.as_ptr().add(bucket * 32 * 64) as *const __m256i;
        let b2p = self.l2_b_i32.0.as_ptr().add(bucket * 32);
        let sh2 = _mm256_set1_epi32(self.sh_w2 as i32);
        let half2 = _mm256_set1_epi32(1i32 << (self.sh_w2 - 1));
        let mut h2_i16 = [0i16; 32];
        let mut h2_raw = [0i32; 32];
        for o4 in (0..32).step_by(4) {
            let dot = |p: *const __m256i| -> __m256i {
                let d0 = _mm256_madd_epi16(h1_c_arr[0], _mm256_loadu_si256(p));
                let d1 = _mm256_madd_epi16(h1_c_arr[1], _mm256_loadu_si256(p.add(1)));
                let d2 = _mm256_madd_epi16(h1_c_arr[2], _mm256_loadu_si256(p.add(2)));
                let d3 = _mm256_madd_epi16(h1_c_arr[3], _mm256_loadu_si256(p.add(3)));
                _mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3))
            };
            let h01 = _mm256_hadd_epi32(dot(w2p.add(o4 * 4)), dot(w2p.add((o4 + 1) * 4)));
            let h23 = _mm256_hadd_epi32(dot(w2p.add((o4 + 2) * 4)), dot(w2p.add((o4 + 3) * 4)));
            let h0123 = _mm256_hadd_epi32(h01, h23);
            let s4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256::<1>(h0123));
            _mm_storeu_si128(
                h2_raw.as_mut_ptr().add(o4) as *mut __m128i,
                _mm_add_epi32(s4, _mm_loadu_si128(b2p.add(o4) as *const __m128i)),
            );
        }
        for blk in 0..2 {
            let v_lo = _mm256_min_epi32(
                _mm256_max_epi32(_mm256_srav_epi32(_mm256_add_epi32(_mm256_loadu_si256(h2_raw.as_ptr().add(blk * 16) as *const __m256i), half2), sh2), z),
                top1024_32,
            );
            let v_hi = _mm256_min_epi32(
                _mm256_max_epi32(_mm256_srav_epi32(_mm256_add_epi32(_mm256_loadu_si256(h2_raw.as_ptr().add(blk * 16 + 8) as *const __m256i), half2), sh2), z),
                top1024_32,
            );
            let pk16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(v_lo, v_hi));
            _mm256_storeu_si256(h2_i16.as_mut_ptr().add(blk * 16) as *mut __m256i, pk16);
        }

        // Final 96-dim dot products (h1_i16[64] || h2_i16[32])
        let h1p = h1_i16.as_ptr() as *const __m256i;
        let h2p = h2_i16.as_ptr() as *const __m256i;
        let op = self.out_w_i16.0.as_ptr().add(bucket * 96) as *const __m256i;
        let mut osum = _mm256_setzero_si256();
        for blk in 0..4 {
            osum = _mm256_add_epi32(osum, _mm256_madd_epi16(_mm256_loadu_si256(h1p.add(blk)), _mm256_loadu_si256(op.add(blk))));
        }
        for blk in 0..2 {
            osum = _mm256_add_epi32(osum, _mm256_madd_epi16(_mm256_loadu_si256(h2p.add(blk)), _mm256_loadu_si256(op.add(4 + blk))));
        }
        let o128 = _mm_add_epi32(_mm256_castsi256_si128(osum), _mm256_extracti128_si256::<1>(osum));
        let o64 = _mm_add_epi32(o128, _mm_shuffle_epi32::<0x4E>(o128));
        let o32 = _mm_add_epi32(o64, _mm_shuffle_epi32::<0xB1>(o64));
        let os = _mm_cvtsi128_si32(o32) + *self.out_b_i32.0.get_unchecked(bucket);

        let dis_cp = if self.has_dis {
            let dp = self.dis_w_i16.0.as_ptr().add(bucket * 96) as *const __m256i;
            let mut dsum = _mm256_setzero_si256();
            for blk in 0..4 {
                dsum = _mm256_add_epi32(dsum, _mm256_madd_epi16(_mm256_loadu_si256(h1p.add(blk)), _mm256_loadu_si256(dp.add(blk))));
            }
            for blk in 0..2 {
                dsum = _mm256_add_epi32(dsum, _mm256_madd_epi16(_mm256_loadu_si256(h2p.add(blk)), _mm256_loadu_si256(dp.add(4 + blk))));
            }
            let d128 = _mm_add_epi32(_mm256_castsi256_si128(dsum), _mm256_extracti128_si256::<1>(dsum));
            let d64 = _mm_add_epi32(d128, _mm_shuffle_epi32::<0x4E>(d128));
            let d32 = _mm_add_epi32(d64, _mm_shuffle_epi32::<0xB1>(d64));
            let ds = _mm_cvtsi128_si32(d32) + *self.dis_b_i32.0.get_unchecked(bucket);
            let sh = 10 + self.sh_out;
            let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
            ((prod >> sh) as i32).clamp(0, 30000)
        } else {
            0
        };
        (os as f32 * self.inv_out_scale, dis_cp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn det_f32(n: usize, scale: f32, seed: u32) -> Vec<f32> {
        let mut x = seed ^ 0x9E37_79B9;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                ((x as i32) as f32 / i32::MAX as f32) * scale
            })
            .collect()
    }

    fn rand_boards(n: usize) -> Vec<Board> {
        let mut s = 0x5555_AAAA_1111_9999u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        (0..n)
            .map(|i| {
                let o0 = (next() & ((1u64 << 49) - 1)) | 1;
                let o1 = ((next() & ((1u64 << 49) - 1)) & !o0) | (1 << 48);
                Board::from_occ(o0 & !o1, o1, 0, (i & 1) as u8)
            })
            .collect()
    }

    fn build_test_t5a_bytes(seed: u32) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(T5A_MAGIC);
        for v in [BORDER_D4_TOTAL as u32, 64, 16, 15, 1] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let push = |out: &mut Vec<u8>, v: &[f32]| {
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        };
        push(&mut out, &det_f32(BORDER_D4_TOTAL * 64, 1.9, seed));
        push(&mut out, &det_f32(64, 1.5, seed + 1));
        push(&mut out, &det_f32(DELTA_BINS * 64, 1.5, seed + 2));
        push(&mut out, &det_f32(15 * 16 * 64, 1.8, seed + 3));
        push(&mut out, &det_f32(15 * 16, 1.2, seed + 4));
        push(&mut out, &det_f32(15 * 16 * GLOBAL_K, 1.5, seed + 5));
        push(&mut out, &det_f32(15 * DELTA_BINS * 16, 1.9, seed + 6));
        push(&mut out, &det_f32(15 * DELTA_BINS * 16, 1.0, seed + 7));
        push(&mut out, &det_f32(15 * 16, 1.8, seed + 8));
        push(&mut out, &det_f32(15, 0.5, seed + 9));
        push(&mut out, &det_f32(15 * 16, 0.8, seed + 10));
        push(&mut out, &det_f32(15, 0.4, seed + 11));
        out
    }

    fn build_test_t5b_bytes_with_width(width: usize, seed: u32) -> Vec<u8> {
        let pdim = POOL_REGIONS * width;
        let mut out = Vec::new();
        out.extend_from_slice(T5B_MAGIC);
        for v in [BORDER_D4_TOTAL as u32, width as u32, 64, 32, 15, 1] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let push = |out: &mut Vec<u8>, v: &[f32]| {
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        };
        push(&mut out, &det_f32(BORDER_D4_TOTAL * width, 1.9, seed));
        push(&mut out, &det_f32(D4_RADII * width, 1.5, seed + 1));
        push(&mut out, &det_f32(width, 0.5, seed + 2));
        push(&mut out, &det_f32(DELTA_BINS * pdim, 1.2, seed + 3));
        push(&mut out, &det_f32(15 * 64 * pdim, 1.5, seed + 4));
        push(&mut out, &det_f32(15 * 64, 0.5, seed + 5));
        push(&mut out, &det_f32(15 * 64 * GLOBAL_K, 1.2, seed + 6));
        push(&mut out, &det_f32(15 * DELTA_BINS * 64, 1.5, seed + 7));
        push(&mut out, &det_f32(15 * DELTA_BINS * 64, 0.8, seed + 8));
        push(&mut out, &det_f32(15 * 32 * 64, 1.5, seed + 9));
        push(&mut out, &det_f32(15 * 32, 0.5, seed + 10));
        push(&mut out, &det_f32(15 * 96, 1.5, seed + 11));
        push(&mut out, &det_f32(15, 0.4, seed + 12));
        push(&mut out, &det_f32(15 * 96, 0.6, seed + 13));
        push(&mut out, &det_f32(15, 0.3, seed + 14));
        out
    }

    fn build_test_t5b_bytes(seed: u32) -> Vec<u8> {
        build_test_t5b_bytes_with_width(16, seed)
    }

    #[test]
    fn tnn5_t5a_and_t5b_int_avx2_match_f32_and_scalar() {
        let boards = rand_boards(128);
        let net_a = match Tnn5::parse(&build_test_t5a_bytes(101)).unwrap() {
            Tnn5::TrackA(a) => a,
            _ => unreachable!(),
        };
        let net_b = match Tnn5::parse(&build_test_t5b_bytes(202)).unwrap() {
            Tnn5::TrackB(b) => b,
            _ => unreachable!(),
        };

        let mut max_a_cp = 0.0f32;
        let mut max_b_cp = 0.0f32;
        for b in &boards {
            let fa = net_a.forward_f32(b);
            let (ia, da) = net_a.forward_with_dis(b);
            let (sa, dsa) = net_a.forward_int_scalar(b);
            assert!((ia - sa).abs() < 1e-5 && (da - dsa).abs() <= 1, "T5A AVX2 vs scalar: {ia} vs {sa}");
            max_a_cp = max_a_cp.max(400.0 * (fa - ia).abs());

            let fb = net_b.forward_f32(b);
            let (ib, db) = net_b.forward_with_dis(b);
            let (sb, dsb) = net_b.forward_int_scalar(b);
            assert!((ib - sb).abs() < 1e-4 && (db - dsb).abs() <= 2, "T5B AVX2 vs scalar: {ib} vs {sb}");
            max_b_cp = max_b_cp.max(400.0 * (fb - ib).abs());
        }
        assert!(max_a_cp < 80.0, "T5A quant diff too large: {max_a_cp}");
        assert!(max_b_cp < 80.0, "T5B quant diff too large: {max_b_cp}");
    }

    #[test]
    fn t5b32_int_and_avx2_match_f32() {
        let boards = rand_boards(128);
        let net_b32 = match Tnn5::parse(&build_test_t5b_bytes_with_width(32, 303)).unwrap() {
            Tnn5::TrackB(b) => b,
            _ => unreachable!(),
        };
        let mut max_diff = 0.0f32;
        for b in &boards {
            let fb = net_b32.forward_f32(b);
            let (ib, db) = net_b32.forward_with_dis(b);
            let (sb, dsb) = net_b32.forward_int_scalar(b);
            assert!((ib - sb).abs() < 1e-6 && db == dsb, "T5B32 AVX2 vs scalar mismatch: {ib}/{db} vs {sb}/{dsb}");
            max_diff = max_diff.max((fb - ib).abs());
        }
        assert!(max_diff < 0.15, "T5B32 quant diff too large: {max_diff}");
    }

    #[test]
    #[ignore]
    fn tnn5_haswell_prefetch_and_speed_bench() {
        use std::io::Read;
        let p = r"C:\gitProjects\titanium-ataxx\data\nnue\packed\val_v19tail.tdat";
        let mut raw = Vec::new();
        std::fs::File::open(p).unwrap().read_to_end(&mut raw).unwrap();
        let rows = raw.len() / 48;
        let mut non_proof = Vec::new();
        for i in 0..rows {
            if raw[i * 48 + 42] == 0 {
                non_proof.push(i * 48);
            }
        }
        let stride = (non_proof.len() / 10_000).max(1);
        let mut boards = Vec::with_capacity(10_000);
        for k in 0..10_000 {
            let off = non_proof[k * stride];
            let o0 = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap());
            let o1 = u64::from_le_bytes(raw[off + 8..off + 16].try_into().unwrap());
            boards.push(Board::from_occ(o0, o1, 0, raw[off + 40]));
        }

        let net_a = match Tnn5::parse(&build_test_t5a_bytes(101)).unwrap() { Tnn5::TrackA(a) => a, _ => unreachable!() };
        let net_b = match Tnn5::parse(&build_test_t5b_bytes(202)).unwrap() { Tnn5::TrackB(b) => b, _ => unreachable!() };

        let passes = 50usize;
        let n_evals = (boards.len() * passes) as f64;
        unsafe {
            for &pf in &[0usize, 4] {
                let mut fs = 0.0f64;
                let mut ds = 0i64;
                for b in &boards[..256] {
                    let (e, d) = if pf == 0 { net_a.forward_avx2_kernel::<0>(b) } else { net_a.forward_avx2_kernel::<4>(b) };
                    fs += e as f64; ds += d as i64;
                }
                let t0 = Instant::now();
                for _ in 0..passes {
                    for b in &boards {
                        let (e, d) = if pf == 0 { net_a.forward_avx2_kernel::<0>(b) } else { net_a.forward_avx2_kernel::<4>(b) };
                        fs += e as f64;
                        ds = ds.wrapping_add(d as i64);
                    }
                }
                let ns_a = t0.elapsed().as_nanos() as f64 / n_evals;

                let mut fsb = 0.0f64;
                let mut dsb = 0i64;
                let t1 = Instant::now();
                for _ in 0..passes {
                    for b in &boards {
                        let (e, d) = if pf == 0 { net_b.forward_avx2_kernel::<0>(b) } else { net_b.forward_avx2_kernel::<4>(b) };
                        fsb += e as f64;
                        dsb = dsb.wrapping_add(d as i64);
                    }
                }
                let ns_b = t1.elapsed().as_nanos() as f64 / n_evals;
                println!("PF={pf}: T5A={ns_a:.1} ns (chk={:016x}) | T5B={ns_b:.1} ns (chk={:016x})",
                    fs.to_bits() ^ (ds as u64), fsb.to_bits() ^ (dsb as u64));
            }
        }
    }
}
