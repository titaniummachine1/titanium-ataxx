//! `TNN5` non-incremental L2-hot NNUE inference (`T5A1` Speed-Demon `S-49-h64-i8-mlp16` and
//! `T5B1` Spatial Jump-Radius `B2-16-D4DW5`), built on stateless `BorderD4` 3x3 patterns + globals.
//! `T5C1` is the whole-net successor: 16 nets (buckets), one **whole** net (trunk+head) per
//! empty-count phase â€” see `docs/T5C_BUCKETS.md` for the definition and the disk/RAM/cache
//! residency contract. In T5B1 the same header field meant head-only buckets over a shared
//! trunk; never confuse the two formats.
//!
//! All production hot paths use strict integer AVX2/BMI2 arithmetic (`i16` LUT/L1/L2 + `vpmaddwd`
//! + single-shot rescaling, zero floats/divs/transcendentals in eval/FiLM/head paths; one final
//! `i32 as f32 * inv_out_scale` at return), plus an exact `f32` training-parity reference `forward_f32`.

use std::io;
use std::sync::{Arc, RwLock};

use crate::board::{Board, SQUARES};
use crate::nnfeat::{self, DELTA_BINS, GLOBAL_K};
use crate::pat3::{self, BORDER_D4_TOTAL, D4_RADII, POOL_REGIONS};

const GLOBAL_DIV: [f64; GLOBAL_K] = [49.0, 49.0, 12.0, 25.0, 40.0, 17.0];

pub const T5A_MAGIC: &[u8; 4] = b"T5A1";
pub const T5B_MAGIC: &[u8; 4] = b"T5B1";
/// T5C1: 16 whole nets (full trunk+head per empty-count net), lazily materialized per net.
pub const T5C_MAGIC: &[u8; 4] = b"T5C1";
/// T5B2: T5B1 layout plus header globals count (32-byte header); globals=26 adds
/// per-region empty-territory + jump-only + flip-potential features (see nnfeat::GLOBAL_K2).
pub const T5B2_MAGIC: &[u8; 4] = b"T5B2";
/// T5B3: T5B2 header/globals plus SCReLU pair activations at both hidden layers:
/// each neuron emits [clamp(z), clamp(z)^2] (l1/l2 fields count neurons, effective
/// widths are 2*l1 into L2 and 2*(l1+l2) into the output).
pub const T5B3_MAGIC: &[u8; 4] = b"T5B3";
pub const T5B4_MAGIC: &[u8; 4] = b"T5B4";

// Best empirical Haswell _mm_prefetch lookahead (updated by prefetch_bench verification).
const T5A_PREFETCH_K: usize = 4;
const T5B_PREFETCH_K: usize = 4;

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
    TrackC(Tnn5C),
}

pub struct Tnn5A {
    pub fingerprint: u64,
    pub entries: usize,
    pub width: usize, // 64
    pub l1: usize,    // 16
    pub nets: usize,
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
    l1_w_i16: Aligned<i16>,   // [nets][16][64]
    l1_b_i32: Aligned<i32>,   // scaled by 2^(10 + sh_w1)
    l1_gw_i32: Aligned<i32>,  // scaled by 2^(10 + sh_w1) / GLOBAL_DIV[k]
    l1_gw_t_i32: Aligned<i32>, // transposed [nets][GLOBAL_K][16] for vectorized head globals
    film_g_i32: Aligned<i32>, // scaled by 2^8
    film_b_i32: Aligned<i32>, // scaled by 2^18
    out_w_i16: Aligned<i16>,  // scaled by 2^sh_out
    out_b_i32: Aligned<i32>,  // scaled by 2^(10 + sh_out)
    dis_w_i16: Aligned<i16>,
    dis_b_i32: Aligned<i32>,
    inv_out_scale: f32,
    /// Lazily built packed dual-perspective LUT for incremental eval:
    /// [id][128] = [lut(id) | lut(swap_colors(id))] (absolute-color ids).
    incr_packed: std::sync::OnceLock<Vec<i16>>,
}

/// Per-ply lazy incremental state for T5A1 (absolute-color pattern ids + packed
/// dual accumulator). `acc` halves: [0..64] = White-view (White to move),
/// [64..128] = Black-view (Black to move); includes lut_b_i32 in both halves.
#[derive(Clone, Copy)]
pub struct T5aIncrState {
    pub ids: [u16; 49],
    pub acc: [i32; 128],
    pub occ0: u64,
    pub occ1: u64,
    pub turn: u8,
    pub computed: bool,
}

impl Default for T5aIncrState {
    fn default() -> Self {
        Self { ids: [0; 49], acc: [0; 128], occ0: 0, occ1: 0, turn: 0, computed: false }
    }
}

/// Dirty-popcount above which lazy incremental eval does a full refresh instead.
pub const T5A_INCR_MAX_DIRTY: usize = 24;

pub struct Tnn5B {
    pub fingerprint: u64,
    pub entries: usize,
    pub width: usize, // 16
    pub l1: usize,    // 64
    pub l2: usize,    // 32
    pub nets: usize,
    pub globals: usize, // GLOBAL_K (T5B1) or GLOBAL_K2 (T5B2/T5B3)
    pub pair: bool,     // T5B3: SCReLU pair activations at both hidden layers
    pub dw_pair: bool,  // T5B4: DW pooled pair (pool(clamp) || pool(clamp^2)), pdim x2 (w32 only)
    pub has_dis: bool,
    // f32 reference tensors
    lut: Vec<f32>,
    dw: Vec<f32>,   // [6][16]
    dw_b: Vec<f32>, // [16]
    dtab: Vec<f32>, // [25][80]
    l1_w: Vec<f32>, // [nets][64][80]
    l1_b: Vec<f32>,
    l1_gw: Vec<f32>,
    film_g: Vec<f32>,
    film_b: Vec<f32>,
    l2_w: Vec<f32>, // [nets][32][64]
    l2_b: Vec<f32>,
    out_w: Vec<f32>, // [nets][96]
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
    l1_w_i16: Aligned<i16>,   // [nets][64][80]
    l1_b_i32: Aligned<i32>,   // scaled by 2^(sh_y + sh_w1)
    l1_gw_i32: Aligned<i32>,  // scaled by 2^(sh_y + sh_w1) / GLOBAL_DIV[k]
    film_g_i32: Aligned<i32>, // scaled by 2^8
    film_b_i32: Aligned<i32>, // scaled by 2^18
    l2_w_i16: Aligned<i16>,   // [nets][32][64]
    // Transposed drafts for the generic (width=64) kernel: [net][in/2][out/8][8 out x 2 in interleaved]
    l1_wt_i16: Aligned<i16>,
    l2_wt_i16: Aligned<i16>,
    /// T5B2 only: transposed globals weights [nets][globals/2][l1/8][16] at 2^sh_w1
    /// (divisors folded into gi_mult), folded into the L1 dot by the generic kernel.
    l1_gw_t_i16: Aligned<i16>,
    gi_mult: [i32; 30],
    l2_b_i32: Aligned<i32>,   // scaled by 2^(10 + sh_w2)
    out_w_i16: Aligned<i16>,  // [nets][96]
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
        d.len() >= 4 && (&d[0..4] == T5A_MAGIC || &d[0..4] == T5B_MAGIC || &d[0..4] == T5C_MAGIC || &d[0..4] == T5B2_MAGIC || &d[0..4] == T5B3_MAGIC || &d[0..4] == T5B4_MAGIC)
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
            let nets = u(16) as usize;
            let flags = u(20);
            if entries != BORDER_D4_TOTAL || width != 64 || l1 != 16 || nets == 0 {
                return Err(bad(format!("T5A1 unsupported shape: entries={entries} w={width} l1={l1} b={nets}")));
            }
            let has_dis = (flags & 1) != 0;
            let mut p = 24usize;
            let lut = take_f32s(d, &mut p, entries * width)?;
            let lut_b = take_f32s(d, &mut p, width)?;
            let dtab = take_f32s(d, &mut p, DELTA_BINS * width)?;
            let l1_w = take_f32s(d, &mut p, nets * l1 * width)?;
            let l1_b = take_f32s(d, &mut p, nets * l1)?;
            let l1_gw = take_f32s(d, &mut p, nets * l1 * GLOBAL_K)?;
            let film_g = take_f32s(d, &mut p, nets * DELTA_BINS * l1)?;
            let film_b = take_f32s(d, &mut p, nets * DELTA_BINS * l1)?;
            let out_w = take_f32s(d, &mut p, nets * l1)?;
            let out_b = take_f32s(d, &mut p, nets)?;
            let dis_w = if has_dis { take_f32s(d, &mut p, nets * l1)? } else { vec![0.0; nets * l1] };
            let dis_b = if has_dis { take_f32s(d, &mut p, nets)? } else { vec![0.0; nets] };
            if p != d.len() {
                return Err(bad("T5A1 trailing bytes"));
            }
            Ok(Tnn5::TrackA(Tnn5A::build(
                crate::config::fingerprint(d),
                entries,
                width,
                l1,
                nets,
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
            let nets = u(20) as usize;
            let globals = GLOBAL_K;
            let flags = u(24);
            let ok_shape = ((width == 16 || width == 32) && l1 == 64 && l2 == 32)
                || (width == 64 && (l1 == 32 || l1 == 64) && (l2 == 32 || l2 == 64));
            if entries != BORDER_D4_TOTAL || !ok_shape || nets == 0 {
                return Err(bad(format!("T5B1 unsupported shape: entries={entries} w={width} l1={l1} l2={l2} b={nets}")));
            }
            let has_dis = (flags & 1) != 0;
            let mut p = 28usize;
            let lut = take_f32s(d, &mut p, entries * width)?;
            let dw = take_f32s(d, &mut p, D4_RADII * width)?;
            let dw_b = take_f32s(d, &mut p, width)?;
            let pool_dim = POOL_REGIONS * width; // 80
            let dtab = take_f32s(d, &mut p, DELTA_BINS * pool_dim)?;
            let l1_w = take_f32s(d, &mut p, nets * l1 * pool_dim)?;
            let l1_b = take_f32s(d, &mut p, nets * l1)?;
            let l1_gw = take_f32s(d, &mut p, nets * l1 * globals)?;
            let film_g = take_f32s(d, &mut p, nets * DELTA_BINS * l1)?;
            let film_b = take_f32s(d, &mut p, nets * DELTA_BINS * l1)?;
            let l2_w = take_f32s(d, &mut p, nets * l2 * l1)?;
            let l2_b = take_f32s(d, &mut p, nets * l2)?;
            let out_in = l1 + l2;
            let out_w = take_f32s(d, &mut p, nets * out_in)?;
            let out_b = take_f32s(d, &mut p, nets)?;
            let dis_w = if has_dis { take_f32s(d, &mut p, nets * out_in)? } else { vec![0.0; nets * out_in] };
            let dis_b = if has_dis { take_f32s(d, &mut p, nets)? } else { vec![0.0; nets] };
            if p != d.len() {
                return Err(bad("T5B1 trailing bytes"));
            }
            Ok(Tnn5::TrackB(Tnn5B::build(
                crate::config::fingerprint(d),
                entries,
                width,
                l1,
                l2,
                nets,
                globals,
                false,
                false,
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
        } else if &d[0..4] == T5B2_MAGIC {
            if d.len() < 32 {
                return Err(bad("T5B2 header too short"));
            }
            let entries = u(4) as usize;
            let width = u(8) as usize;
            let l1 = u(12) as usize;
            let l2 = u(16) as usize;
            let nets = u(20) as usize;
            let flags = u(24);
            let globals = u(28) as usize;
            let ok_shape = ((width == 16 || width == 32) && l1 == 64 && l2 == 32)
                || (width == 64 && (l1 == 32 || l1 == 64) && (l2 == 32 || l2 == 64));
            if entries != BORDER_D4_TOTAL || !ok_shape || nets == 0 || globals != nnfeat::GLOBAL_K2 {
                return Err(bad(format!("T5B2 unsupported shape: entries={entries} w={width} l1={l1} l2={l2} b={nets} g={globals}")));
            }
            let has_dis = (flags & 1) != 0;
            let mut p = 32usize;
            let lut = take_f32s(d, &mut p, entries * width)?;
            let dw = take_f32s(d, &mut p, D4_RADII * width)?;
            let dw_b = take_f32s(d, &mut p, width)?;
            let pool_dim = POOL_REGIONS * width;
            let dtab = take_f32s(d, &mut p, DELTA_BINS * pool_dim)?;
            let l1_w = take_f32s(d, &mut p, nets * l1 * pool_dim)?;
            let l1_b = take_f32s(d, &mut p, nets * l1)?;
            let l1_gw = take_f32s(d, &mut p, nets * l1 * globals)?;
            let film_g = take_f32s(d, &mut p, nets * DELTA_BINS * l1)?;
            let film_b = take_f32s(d, &mut p, nets * DELTA_BINS * l1)?;
            let l2_w = take_f32s(d, &mut p, nets * l2 * l1)?;
            let l2_b = take_f32s(d, &mut p, nets * l2)?;
            let out_in = l1 + l2;
            let out_w = take_f32s(d, &mut p, nets * out_in)?;
            let out_b = take_f32s(d, &mut p, nets)?;
            let dis_w = if has_dis { take_f32s(d, &mut p, nets * out_in)? } else { vec![0.0; nets * out_in] };
            let dis_b = if has_dis { take_f32s(d, &mut p, nets)? } else { vec![0.0; nets] };
            if p != d.len() {
                return Err(bad("T5B2 trailing bytes"));
            }
            Ok(Tnn5::TrackB(Tnn5B::build(
                crate::config::fingerprint(d),
                entries,
                width,
                l1,
                l2,
                nets,
                globals,
                false,
                false,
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
        } else if &d[0..4] == T5B3_MAGIC || &d[0..4] == T5B4_MAGIC {
            if d.len() < 32 {
                return Err(bad("T5B3 header too short"));
            }
            let entries = u(4) as usize;
            let width = u(8) as usize;
            let l1 = u(12) as usize;
            let l2 = u(16) as usize;
            let nets = u(20) as usize;
            let flags = u(24);
            let globals = u(28) as usize;
            let ok_shape = (width == 32 || width == 64) && (l1 == 32 || l1 == 64) && (l2 == 32 || l2 == 64);
            if entries != BORDER_D4_TOTAL || !ok_shape || nets == 0 || !(globals == nnfeat::GLOBAL_K2 || globals == nnfeat::GLOBAL_K3) {
                return Err(bad(format!("T5B3 unsupported shape: entries={entries} w={width} l1={l1} l2={l2} b={nets} g={globals}")));
            }
            let has_dis = (flags & 1) != 0;
            let dw_pair = &d[0..4] == T5B4_MAGIC;
            if dw_pair && width != 32 {
                return Err(bad(format!("T5B4 DW-pair supported at w32 only: w={width}")));
            }
            let mut p = 32usize;
            let lut = take_f32s(d, &mut p, entries * width)?;
            let dw = take_f32s(d, &mut p, D4_RADII * width)?;
            let dw_b = take_f32s(d, &mut p, width)?;
            let pool_dim = POOL_REGIONS * width;
            let pdim_file = if dw_pair { 2 * pool_dim } else { pool_dim };
            let dtab = take_f32s(d, &mut p, DELTA_BINS * pdim_file)?;
            let l1_w = take_f32s(d, &mut p, nets * l1 * pdim_file)?;
            let l1_b = take_f32s(d, &mut p, nets * l1)?;
            let l1_gw = take_f32s(d, &mut p, nets * l1 * globals)?;
            let film_g = take_f32s(d, &mut p, nets * DELTA_BINS * l1)?;
            let film_b = take_f32s(d, &mut p, nets * DELTA_BINS * l1)?;
            let l2_w = take_f32s(d, &mut p, nets * l2 * (2 * l1))?;
            let l2_b = take_f32s(d, &mut p, nets * l2)?;
            let out_in = 2 * (l1 + l2);
            let out_w = take_f32s(d, &mut p, nets * out_in)?;
            let out_b = take_f32s(d, &mut p, nets)?;
            let dis_w = if has_dis { take_f32s(d, &mut p, nets * out_in)? } else { vec![0.0; nets * out_in] };
            let dis_b = if has_dis { take_f32s(d, &mut p, nets)? } else { vec![0.0; nets] };
            if p != d.len() {
                return Err(bad("T5B3 trailing bytes"));
            }
            Ok(Tnn5::TrackB(Tnn5B::build(
                crate::config::fingerprint(d),
                entries,
                width,
                l1,
                l2,
                nets,
                globals,
                true,
                dw_pair,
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
        } else if &d[0..4] == T5C_MAGIC {
            if d.len() < 28 {
                return Err(bad("T5C1 header too short"));
            }
            let entries = u(4) as usize;
            let width = u(8) as usize;
            let l1 = u(12) as usize;
            let l2 = u(16) as usize;
            let nets = u(20) as usize;
            let flags = u(24);
            let ok_shape = (width == 16 || width == 32 || width == 64)
                && (l1 == 32 || l1 == 64)
                && (l2 == 32 || l2 == 64);
            if entries != BORDER_D4_TOTAL || !ok_shape || nets == 0 || nets > 64 {
                return Err(bad(format!("T5C1 unsupported shape: entries={entries} w={width} l1={l1} l2={l2} nets={nets}")));
            }
            if flags & 1 == 0 {
                return Err(bad("T5C1 requires the disagreement head (flags bit0)"));
            }
            let per_net = t5c_per_net_floats(entries, width, l1, l2);
            if d.len() != 28 + 4 * nets * per_net {
                return Err(bad(format!("T5C1 size mismatch: {} bytes, expected {}", d.len(), 28 + 4 * nets * per_net)));
            }
            Ok(Tnn5::TrackC(Tnn5C::new(
                crate::config::fingerprint(d),
                entries,
                width,
                l1,
                l2,
                nets,
                d.to_vec(),
            )))
        } else {
            Err(bad("unknown TNN5 magic"))
        }
    }

    pub fn fingerprint(&self) -> u64 {
        match self {
            Tnn5::TrackA(a) => a.fingerprint,
            Tnn5::TrackB(b) => b.fingerprint,
            Tnn5::TrackC(c) => c.fingerprint,
        }
    }
    pub fn nets(&self) -> usize {
        match self {
            Tnn5::TrackA(a) => a.nets,
            Tnn5::TrackB(b) => b.nets,
            Tnn5::TrackC(c) => c.nets,
        }
    }
    pub fn has_dis(&self) -> bool {
        match self {
            Tnn5::TrackA(a) => a.has_dis,
            Tnn5::TrackB(b) => b.has_dis,
            Tnn5::TrackC(_) => true,
        }
    }
    pub fn l1(&self) -> usize {
        match self {
            Tnn5::TrackA(a) => a.l1,
            Tnn5::TrackB(b) => b.l1,
            Tnn5::TrackC(c) => c.l1,
        }
    }
    pub fn l2(&self) -> usize {
        match self {
            Tnn5::TrackA(_) => 0,
            Tnn5::TrackB(b) => b.l2,
            Tnn5::TrackC(c) => c.l2,
        }
    }
    pub fn width(&self) -> usize {
        match self {
            Tnn5::TrackA(a) => a.width,
            Tnn5::TrackB(b) => b.width,
            Tnn5::TrackC(c) => c.width,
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
            Tnn5::TrackC(c) => c.drop_f32_reference(),
        }
    }

    #[inline]
    pub fn forward_with_dis(&self, b: &Board) -> (f32, i32) {
        match self {
            Tnn5::TrackA(a) => a.forward_with_dis(b),
            Tnn5::TrackB(tb) => tb.forward_with_dis(b),
            Tnn5::TrackC(c) => c.forward_with_dis(b),
        }
    }

    pub fn forward_f32(&self, b: &Board) -> f32 {
        match self {
            Tnn5::TrackA(a) => a.forward_f32(b),
            Tnn5::TrackB(tb) => tb.forward_f32(b),
            Tnn5::TrackC(c) => c.forward_f32(b),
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
        nets: usize,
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
        let mut l1_gw_t_i32 = vec![0i32; l1_gw_i32.len()];
        for bk in 0..nets {
            for j in 0..16 {
                for k in 0..GLOBAL_K {
                    l1_gw_t_i32[(bk * GLOBAL_K + k) * 16 + j] = l1_gw_i32[(bk * 16 + j) * GLOBAL_K + k];
                }
            }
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
            nets,
            has_dis,
            lut_i16: Aligned::from_vec(quantize_i16_vec(&lut, sh_lut)),
            lut_b_i32: Aligned::from_vec(lut_b_i32),
            dtab_i32: Aligned::from_vec(dtab_i32),
            l1_w_i16: Aligned::from_vec(quantize_i16_vec(&l1_w, sh_w1)),
            l1_b_i32: Aligned::from_vec(l1_b_i32),
            l1_gw_i32: Aligned::from_vec(l1_gw_i32),
            l1_gw_t_i32: Aligned::from_vec(l1_gw_t_i32),
            film_g_i32: Aligned::from_vec(film_g_i32),
            film_b_i32: Aligned::from_vec(film_b_i32),
            out_w_i16: Aligned::from_vec(quantize_i16_vec(&out_w, sh_out)),
            out_b_i32: Aligned::from_vec(out_b_i32),
            dis_w_i16: Aligned::from_vec(quantize_i16_vec(&dis_w, sh_out)),
            dis_b_i32: Aligned::from_vec(dis_b_i32),
            inv_out_scale: (1.0 / out_scale) as f32,
            incr_packed: std::sync::OnceLock::new(),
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
        let net = (empties * self.nets / 50).min(self.nets - 1);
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
        let fg_off = (net * DELTA_BINS + db_us) * 16;
        for j in 0..16 {
            let r = net * 16 + j;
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
        let orow = &self.out_w[net * 16..(net + 1) * 16];
        let mut o = self.out_b[net];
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
        let net = (empties * self.nets / 50).min(self.nets - 1);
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
        let fg_off = (net * DELTA_BINS + db_us) * 16;
        for j in 0..16 {
            let r = net * 16 + j;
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
        let orow = &self.out_w_i16[net * 16..(net + 1) * 16];
        let mut os = self.out_b_i32[net];
        for j in 0..16 {
            os += orow[j] as i32 * h1_i16[j] as i32;
        }
        let drow = &self.dis_w_i16[net * 16..(net + 1) * 16];
        let mut ds = self.dis_b_i32[net];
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

    fn incr_packed_lut(&self) -> &Vec<i16> {
        self.incr_packed.get_or_init(|| {
            let swap = crate::pat3::swap_color_table();
            let mut packed = vec![0i16; BORDER_D4_TOTAL * 128];
            for id in 0..BORDER_D4_TOTAL {
                packed[id * 128..id * 128 + 64].copy_from_slice(&self.lut_i16[id * 64..(id + 1) * 64]);
                let sw = swap[id] as usize;
                packed[id * 128 + 64..(id + 1) * 128].copy_from_slice(&self.lut_i16[sw * 64..(sw + 1) * 64]);
            }
            packed
        })
    }

    fn incr_full(&self, st: &mut T5aIncrState, b: &Board) {
        crate::pat3::extract_49_absolute(b.occ[1], b.occ[0], &mut st.ids);
        let packed = self.incr_packed_lut();
        for c in 0..64 {
            st.acc[c] = self.lut_b_i32[c];
            st.acc[64 + c] = self.lut_b_i32[c];
        }
        for &id in &st.ids {
            let id = id as usize;
            for c in 0..64 {
                st.acc[c] += packed[id * 128 + c] as i32;
                st.acc[64 + c] += packed[id * 128 + 64 + c] as i32;
            }
        }
        st.occ0 = b.occ[0];
        st.occ1 = b.occ[1];
        st.turn = b.turn;
        st.computed = true;
    }

    fn incr_patch(&self, st: &mut T5aIncrState, b: &Board) {
        let changed = (st.occ0 ^ b.occ[0]) | (st.occ1 ^ b.occ[1]);
        let dirty = nnfeat::dirty_mask(changed);
        let packed = self.incr_packed_lut();
        let mut bb = dirty;
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            let nid = incr_extract_one(b.occ[1], b.occ[0], sq);
            let oid = st.ids[sq];
            if nid != oid {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    unsafe { incr_patch128_avx2(&mut st.acc, packed, nid as usize, oid as usize) };
                } else {
                    for c in 0..128 {
                        st.acc[c] += packed[nid as usize * 128 + c] as i32 - packed[oid as usize * 128 + c] as i32;
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for c in 0..128 {
                    st.acc[c] += packed[nid as usize * 128 + c] as i32 - packed[oid as usize * 128 + c] as i32;
                }
                st.ids[sq] = nid;
            }
        }
        st.occ0 = b.occ[0];
        st.occ1 = b.occ[1];
        st.turn = b.turn;
        st.computed = true;
    }

    fn head_from_acc_scalar(&self, acc_half: &[i32; 64], b: &Board) -> (f32, i32) {
        let (db_us, _, gi) = nnfeat::global_features_int(b);
        let empties = b.empty().count_ones() as usize;
        let neti = (empties * self.nets / 50).min(self.nets - 1);
        let drow = &self.dtab_i32[db_us * 64..(db_us + 1) * 64];
        let sh_x = self.sh_lut - 10;
        let half_x = if sh_x > 0 { 1i32 << (sh_x - 1) } else { 0 };
        let mut x_i16 = [0i16; 64];
        for c in 0..64 {
            x_i16[c] = ((acc_half[c] + drow[c] + half_x) >> sh_x).clamp(0, 1024) as i16;
        }
        let mut h1_i16 = [0i16; 16];
        let sh_hc = self.sh_w1;
        let half1 = 1i32 << (sh_hc - 1);
        let fg_off = (neti * DELTA_BINS + db_us) * 16;
        for j in 0..16 {
            let r = neti * 16 + j;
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
        let orow = &self.out_w_i16[neti * 16..(neti + 1) * 16];
        let mut os = self.out_b_i32[neti];
        for j in 0..16 {
            os += orow[j] as i32 * h1_i16[j] as i32;
        }
        let drow2 = &self.dis_w_i16[neti * 16..(neti + 1) * 16];
        let mut ds = self.dis_b_i32[neti];
        if self.has_dis {
            for j in 0..16 {
                ds += drow2[j] as i32 * h1_i16[j] as i32;
            }
        }
        let dis_cp = if self.has_dis {
            let sh = 10 + self.sh_out;
            let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
            ((prod >> sh) as i32).clamp(0, 30000)
        } else {
            0
        };
        (os as f32 * self.inv_out_scale, dis_cp)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn head_from_acc_avx2(&self, acc_half: &[i32; 64], b: &Board) -> (f32, i32) {
        use std::arch::x86_64::*;
        let (db_us, _, gi) = nnfeat::global_features_int(b);
        let empties = b.empty().count_ones() as usize;
        let neti = (empties * self.nets / 50).min(self.nets - 1);
        let z = _mm256_setzero_si256();
        let top1024 = _mm256_set1_epi32(1024);
        let sh_x = self.sh_lut as i32 - 10;
        let sh_xv = _mm256_set1_epi32(sh_x);
        let half_x = _mm256_set1_epi32(if sh_x > 0 { 1i32 << (sh_x - 1) } else { 0 });
        let dp = self.dtab_i32.0.as_ptr().add(db_us * 64) as *const __m256i;
        let ap = acc_half.as_ptr() as *const __m256i;
        let cvt_x = |acc_v: __m256i, d_ptr: *const __m256i| -> __m256i {
            let s = _mm256_add_epi32(_mm256_add_epi32(acc_v, _mm256_loadu_si256(d_ptr)), half_x);
            _mm256_min_epi32(_mm256_max_epi32(_mm256_srav_epi32(s, sh_xv), z), top1024)
        };
        let x0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(
            cvt_x(_mm256_loadu_si256(ap), dp),
            cvt_x(_mm256_loadu_si256(ap.add(1)), dp.add(1)),
        ));
        let x1 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(
            cvt_x(_mm256_loadu_si256(ap.add(2)), dp.add(2)),
            cvt_x(_mm256_loadu_si256(ap.add(3)), dp.add(3)),
        ));
        let x2 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(
            cvt_x(_mm256_loadu_si256(ap.add(4)), dp.add(4)),
            cvt_x(_mm256_loadu_si256(ap.add(5)), dp.add(5)),
        ));
        let x3 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(
            cvt_x(_mm256_loadu_si256(ap.add(6)), dp.add(6)),
            cvt_x(_mm256_loadu_si256(ap.add(7)), dp.add(7)),
        ));
        let wp = self.l1_w_i16.0.as_ptr().add(neti * 16 * 64) as *const __m256i;
        let l1bp = self.l1_b_i32.0.as_ptr().add(neti * 16);
        let l1gp = self.l1_gw_i32.0.as_ptr().add(neti * 16 * GLOBAL_K);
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
                tmp[j] += *gr * gi[0] + *gr.add(1) * gi[1] + *gr.add(2) * gi[2] + *gr.add(3) * gi[3] + *gr.add(4) * gi[4] + *gr.add(5) * gi[5];
            }
            _mm_storeu_si128(hc_arr.as_mut_ptr().add(o4) as *mut __m128i, _mm_loadu_si128(tmp.as_ptr() as *const __m128i));
        }
        let sh_hc = self.sh_w1 as i32;
        let sh1v = _mm256_set1_epi32(sh_hc);
        let half1 = _mm256_set1_epi32(1i32 << (sh_hc - 1));
        let fg_off = (neti * DELTA_BINS + db_us) * 16;
        let fgp = self.film_g_i32.0.as_ptr().add(fg_off) as *const __m256i;
        let fbp = self.film_b_i32.0.as_ptr().add(fg_off) as *const __m256i;
        let rnd128 = _mm256_set1_epi32(128);
        let lo_cap = _mm256_set1_epi32(-32766);
        let hi_cap = _mm256_set1_epi32(32766);
        let film_chunk = |v_in: __m256i, fg: __m256i, fb: __m256i| -> __m256i {
            let hc = _mm256_min_epi32(_mm256_max_epi32(_mm256_srav_epi32(_mm256_add_epi32(v_in, half1), sh1v), z), top1024);
            let shifted = _mm256_slli_epi32::<8>(hc);
            let prod = _mm256_mullo_epi32(hc, fg);
            let fx = _mm256_srai_epi32::<8>(_mm256_add_epi32(_mm256_add_epi32(shifted, prod), _mm256_add_epi32(fb, rnd128)));
            _mm256_min_epi32(_mm256_max_epi32(fx, lo_cap), hi_cap)
        };
        let f_lo = film_chunk(_mm256_loadu_si256(hc_arr.as_ptr() as *const __m256i), _mm256_loadu_si256(fgp), _mm256_loadu_si256(fbp));
        let f_hi = film_chunk(_mm256_loadu_si256(hc_arr.as_ptr().add(8) as *const __m256i), _mm256_loadu_si256(fgp.add(1)), _mm256_loadu_si256(fbp.add(1)));
        let h1_i16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(f_lo, f_hi));
        let op = self.out_w_i16.0.as_ptr().add(neti * 16) as *const __m256i;
        let od = _mm256_madd_epi16(h1_i16, _mm256_loadu_si256(op));
        let o128 = _mm_add_epi32(_mm256_castsi256_si128(od), _mm256_extracti128_si256::<1>(od));
        let o64 = _mm_add_epi32(o128, _mm_shuffle_epi32::<0x4E>(o128));
        let o32 = _mm_add_epi32(o64, _mm_shuffle_epi32::<0xB1>(o64));
        let os = _mm_cvtsi128_si32(o32) + *self.out_b_i32.0.get_unchecked(neti);
        let dis_cp = if self.has_dis {
            let dp2 = self.dis_w_i16.0.as_ptr().add(neti * 16) as *const __m256i;
            let dd = _mm256_madd_epi16(h1_i16, _mm256_loadu_si256(dp2));
            let d128 = _mm_add_epi32(_mm256_castsi256_si128(dd), _mm256_extracti128_si256::<1>(dd));
            let d64 = _mm_add_epi32(d128, _mm_shuffle_epi32::<0x4E>(d128));
            let d32 = _mm_add_epi32(d64, _mm_shuffle_epi32::<0xB1>(d64));
            let ds = _mm_cvtsi128_si32(d32) + *self.dis_b_i32.0.get_unchecked(neti);
            let sh = 10 + self.sh_out;
            let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
            ((prod >> sh) as i32).clamp(0, 30000)
        } else {
            0
        };
        (os as f32 * self.inv_out_scale, dis_cp)
    }

    fn head_from_acc(&self, acc_half: &[i32; 64], b: &Board) -> (f32, i32) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { self.head_from_acc_avx2(acc_half, b) };
        }
        self.head_from_acc_scalar(acc_half, b)
    }

    /// Lazy incremental eval for TrackA: `stack[ply]` holds this ply's state;
    /// deeper slots are invalidated on entry (backtrack), the nearest computed
    /// ancestor at a lower ply is patched in one shot (dirty = box1(XOR mask))
    /// or fully refreshed when dirty exceeds T5A_INCR_MAX_DIRTY.
    /// Bit-exact vs `forward_int_scalar` (integer acc/path identical).
    pub fn eval_incr_into(&self, stack: &mut [Option<T5aIncrState>], ply: usize, b: &Board) -> (f32, i32) {
        assert!(ply < stack.len());
        for s in stack.iter_mut().skip(ply + 1) {
            *s = None;
        }
        if let Some(st) = &stack[ply] {
            if st.computed && st.occ0 == b.occ[0] && st.occ1 == b.occ[1] && st.turn == b.turn {
                let h = incr_half(st, b);
                return self.head_from_acc(&h, b);
            }
        }
        let anc = (0..ply).rev().find(|&k| stack[k].as_ref().map(|s| s.computed).unwrap_or(false));
        let mut st = match anc {
            Some(k) => {
                let anc_state = stack[k].as_ref().unwrap();
                let changed = (anc_state.occ0 ^ b.occ[0]) | (anc_state.occ1 ^ b.occ[1]);
                let mut s = anc_state.clone();
                if nnfeat::dirty_mask(changed).count_ones() as usize > T5A_INCR_MAX_DIRTY {
                    self.incr_full(&mut s, b);
                } else {
                    self.incr_patch(&mut s, b);
                }
                s
            }
            None => {
                let mut s = T5aIncrState::default();
                self.incr_full(&mut s, b);
                s
            }
        };
        let h = incr_half(&st, b);
        let r = self.head_from_acc(&h, b);
        st.computed = true;
        stack[ply] = Some(st);
        r
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi2")]
    unsafe fn forward_avx2_kernel<const PF: usize>(&self, b: &Board) -> (f32, i32) {
        use std::arch::x86_64::*;
        let prof = crate::search::eval_profile_on();
        let t0 = if prof { crate::search::prof_ticks() } else { 0 };
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4_bmi2(b.me(), b.opp(), &mut idx);
        let t1 = if prof { crate::search::prof_ticks() } else { 0 };
        { let lp0 = self.lut_i16.0.as_ptr(); for &id in &idx { _mm_prefetch(lp0.add(id as usize * 64) as *const i8, _MM_HINT_T0); } }
        let empties = b.empty().count_ones() as usize;
        let net = (empties * self.nets / 50).min(self.nets - 1);
        let (db_us, _, gi) = nnfeat::global_features_int(b);
        let t2 = if prof { crate::search::prof_ticks() } else { 0 };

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
        let t3 = if prof { crate::search::prof_ticks() } else { 0 };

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
        let wp = self.l1_w_i16.0.as_ptr().add(net * 16 * 64) as *const __m256i;
        let l1bp = self.l1_b_i32.0.as_ptr().add(net * 16);
        let gwtp = self.l1_gw_t_i32.0.as_ptr().add(net * GLOBAL_K * 16) as *const __m128i;
        let l1gp = self.l1_gw_i32.0.as_ptr().add(net * 16 * GLOBAL_K);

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

            let mut gacc = _mm_setzero_si128();
            for k in 0..GLOBAL_K {
                let gv = _mm_loadu_si128(gwtp.add(k * 4 + o4 / 4));
                gacc = _mm_add_epi32(gacc, _mm_mullo_epi32(gv, _mm_set1_epi32(gi[k])));
            }
            _mm_storeu_si128(
                hc_arr.as_mut_ptr().add(o4) as *mut __m128i,
                _mm_add_epi32(sums, gacc),
            );
        }

        // Vectorized CReLU + FiLM across 16 dims -> h1_i16 at 2^10 = 1024
        let sh_hc = self.sh_w1 as i32;
        let sh1v = _mm256_set1_epi32(sh_hc);
        let half1 = _mm256_set1_epi32(1i32 << (sh_hc - 1));
        let fg_off = (net * DELTA_BINS + db_us) * 16;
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
        let op = self.out_w_i16.0.as_ptr().add(net * 16) as *const __m256i;
        let od = _mm256_madd_epi16(h1_i16, _mm256_loadu_si256(op));
        let o128 = _mm_add_epi32(_mm256_castsi256_si128(od), _mm256_extracti128_si256::<1>(od));
        let o64 = _mm_add_epi32(o128, _mm_shuffle_epi32::<0x4E>(o128));
        let o32 = _mm_add_epi32(o64, _mm_shuffle_epi32::<0xB1>(o64));
        let os = _mm_cvtsi128_si32(o32) + *self.out_b_i32.0.get_unchecked(net);

        let dis_cp = if self.has_dis {
            let dp = self.dis_w_i16.0.as_ptr().add(net * 16) as *const __m256i;
            let dd = _mm256_madd_epi16(h1_i16, _mm256_loadu_si256(dp));
            let d128 = _mm_add_epi32(_mm256_castsi256_si128(dd), _mm256_extracti128_si256::<1>(dd));
            let d64 = _mm_add_epi32(d128, _mm_shuffle_epi32::<0x4E>(d128));
            let d32 = _mm_add_epi32(d64, _mm_shuffle_epi32::<0xB1>(d64));
            let ds = _mm_cvtsi128_si32(d32) + *self.dis_b_i32.0.get_unchecked(net);
            let sh = 10 + self.sh_out;
            let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
            ((prod >> sh) as i32).clamp(0, 30000)
        } else {
            0
        };
        let r = (os as f32 * self.inv_out_scale, dis_cp);
        if prof {
            let t4 = crate::search::prof_ticks();
            crate::search::prof_add(1, t1 - t0);
            crate::search::prof_add(2, t2 - t1);
            crate::search::prof_add(3, t3 - t2);
            crate::search::prof_add(4, t4 - t3);
        }
        r
    }
}

/// Transpose a quantized [nets][out][in] i16 matrix into the generic kernel's
/// [net][in/2][out/8][8 outputs x 2 inputs interleaved] layout for output-vectorized vpmaddwd.
fn transpose_w(src: &[i16], nets: usize, in_dim: usize, out_dim: usize) -> Vec<i16> {
    debug_assert!(in_dim % 2 == 0 && out_dim % 8 == 0 && src.len() == nets * out_dim * in_dim);
    let mut dst = vec![0i16; src.len()];
    for bk in 0..nets {
        for ob in 0..out_dim / 8 {
            for o in 0..8 {
                let out = ob * 8 + o;
                for ip in 0..in_dim / 2 {
                    let d = (((bk * (in_dim / 2) + ip) * (out_dim / 8) + ob) * 16) + o * 2;
                    let s = ((bk * out_dim) + out) * in_dim + 2 * ip;
                    dst[d] = src[s];
                    dst[d + 1] = src[s + 1];
                }
            }
        }
    }
    dst
}


/// Global features for a TrackB net: legacy 6 padded to 30, 26-feature T5B2 set
/// padded to 30, or the 30-feature dest-count set (T5B3).
fn globals_int_of(globals: usize, b: &Board) -> (usize, [i32; 30]) {
    if globals == nnfeat::GLOBAL_K3 {
        let (d, _, g) = nnfeat::global_features_int30(b);
        (d, g)
    } else if globals == nnfeat::GLOBAL_K2 {
        let (d, _, g26) = nnfeat::global_features_int28(b);
        let mut g = [0i32; 30];
        g[..26].copy_from_slice(&g26);
        (d, g)
    } else {
        let (d, _, g6) = nnfeat::global_features_int(b);
        let mut g = [0i32; 30];
        g[..6].copy_from_slice(&g6);
        (d, g)
    }
}

fn globals_f32_of(globals: usize, b: &Board) -> (usize, [f32; 30]) {
    if globals == nnfeat::GLOBAL_K3 {
        let (d, _, g) = nnfeat::global_features30(b);
        (d, g)
    } else if globals == nnfeat::GLOBAL_K2 {
        let (d, _, g26) = nnfeat::global_features28(b);
        let mut g = [0.0f32; 30];
        g[..26].copy_from_slice(&g26);
        (d, g)
    } else {
        let (d, _, g6) = nnfeat::global_features(b);
        let mut g = [0.0f32; 30];
        g[..6].copy_from_slice(&g6);
        (d, g)
    }
}

fn incr_class_dir() -> &'static ([u8; 49], [u8; 49]) {
    static CD: std::sync::OnceLock<([u8; 49], [u8; 49])> = std::sync::OnceLock::new();
    CD.get_or_init(|| {
        let tab = crate::pat3::tables();
        let mut class_of = [0u8; 49];
        let mut dir_of = [0u8; 49];
        for &(sq, dir) in &tab.edge_sqs {
            class_of[sq as usize] = 1;
            dir_of[sq as usize] = dir;
        }
        for &(sq, dir) in &tab.corner_sqs {
            class_of[sq as usize] = 2;
            dir_of[sq as usize] = dir;
        }
        (class_of, dir_of)
    })
}

fn incr_pext_sw(src: u64, mut mask: u64) -> usize {
    let mut r = 0usize;
    let mut bit = 0usize;
    while mask != 0 {
        let lsb = mask.trailing_zeros();
        r |= (((src >> lsb) & 1) as usize) << bit;
        bit += 1;
        mask &= mask - 1;
    }
    r
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn incr_pext_bmi2(src: u64, mask: u64) -> usize {
    std::arch::x86_64::_pext_u64(src, mask) as usize
}

/// Absolute-color pattern id of one square (White=1, Black=2 planes).
pub fn incr_extract_one(white: u64, black: u64, sq: usize) -> u16 {
    let tab = crate::pat3::tables();
    let (class_of, dir_of) = incr_class_dir();
    let mask = tab.mask3[sq];
    #[cfg(target_arch = "x86_64")]
    let bmi2 = std::arch::is_x86_feature_detected!("bmi2");
    #[cfg(not(target_arch = "x86_64"))]
    let bmi2 = false;
    let (u, e) = if bmi2 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            (incr_pext_bmi2(white, mask), incr_pext_bmi2(black, mask))
        }
        #[cfg(not(target_arch = "x86_64"))]
        (incr_pext_sw(white, mask), incr_pext_sw(black, mask))
    } else {
        (incr_pext_sw(white, mask), incr_pext_sw(black, mask))
    };
    match class_of[sq] {
        0 => tab.d4_interior_remap[tab.pext_pow3_int[u] as usize + 2 * tab.pext_pow3_int[e] as usize],
        1 => {
            let pt = &tab.edge_pext_pow3[dir_of[sq] as usize];
            tab.edge_canon_map[pt[u] as usize + 2 * pt[e] as usize]
        }
        _ => {
            let pt = &tab.corner_pext_pow3[dir_of[sq] as usize];
            tab.corner_canon_map[pt[u] as usize + 2 * pt[e] as usize]
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn incr_patch128_avx2(acc: &mut [i32; 128], packed: &[i16], nid: usize, oid: usize) {
    use std::arch::x86_64::*;
    let np = packed.as_ptr().add(nid * 128);
    let op = packed.as_ptr().add(oid * 128);
    for chunk in 0..8usize {
        let nv = _mm256_loadu_si256(np.add(chunk * 16) as *const __m256i);
        let ov = _mm256_loadu_si256(op.add(chunk * 16) as *const __m256i);
        let nlo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(nv));
        let nhi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(nv));
        let olo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(ov));
        let ohi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(ov));
        let ap = acc.as_mut_ptr().add(chunk * 16);
        let apv = ap as *const __m256i;
        let alo = _mm256_loadu_si256(apv);
        let ahi = _mm256_loadu_si256(apv.add(1));
        _mm256_storeu_si256(apv as *mut __m256i, _mm256_add_epi32(alo, _mm256_sub_epi32(nlo, olo)));
        _mm256_storeu_si256(apv.add(1) as *mut __m256i, _mm256_add_epi32(ahi, _mm256_sub_epi32(nhi, ohi)));
    }
}

fn incr_half(st: &T5aIncrState, b: &Board) -> [i32; 64] {
    let mut h = [0i32; 64];
    if b.turn == 0 {
        h.copy_from_slice(&st.acc[64..128]);
    } else {
        h.copy_from_slice(&st.acc[..64]);
    }
    h
}

impl Tnn5B {
    #[allow(clippy::too_many_arguments)]
    fn build(
        fingerprint: u64,
        entries: usize,
        width: usize,
        l1: usize,
        l2: usize,
        nets: usize,
        globals: usize,
        pair: bool,
        dw_pair: bool,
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
            let k = idx % globals;
            let div = if globals >= nnfeat::GLOBAL_K3 {
                nnfeat::GLOBAL_DIV3[k]
            } else {
                nnfeat::GLOBAL_DIV2[k]
            };
            l1_gw_i32.push(((w as f64 * q_l1_in) / div).round() as i32);
        }
        let film_g_i32: Vec<i32> = film_g.iter().map(|&x| (x * 256.0).round() as i32).collect();
        let film_b_i32: Vec<i32> = film_b.iter().map(|&x| (x * 262144.0).round() as i32).collect();

        let q_l2_in = (1u64 << (10 + sh_w2)) as f64;
        let l2_b_i32: Vec<i32> = l2_b.iter().map(|&x| (x as f64 * q_l2_in).round() as i32).collect();

        let out_scale = (1u64 << (10 + sh_out)) as f64;
        let out_b_i32: Vec<i32> = out_b.iter().map(|&x| (x as f64 * out_scale).round() as i32).collect();
        let dis_b_i32: Vec<i32> = dis_b.iter().map(|&x| (x as f64 * out_scale).round() as i32).collect();

        // Transposed drafts for the generic width=64 kernel: [net][in/2][out/8][8 outputs x 2 inputs].
        let l1q = quantize_i16_vec(&l1_w, sh_w1);
        let l2q = quantize_i16_vec(&l2_w, sh_w2);
        // Folded globals for T5B2: gw_i16 at 2^sh_w1 (divisors live in gi_mult), transposed like L1.
        let gw_i16: Vec<i16> = l1_gw
            .iter()
            .map(|&w| (w * (1u32 << sh_w1) as f32).round().clamp(-32766.0, 32766.0) as i16)
            .collect();
        let l1_gw_t_i16 = Aligned::from_vec(transpose_w(&gw_i16, nets, globals, l1));
        let mut gi_mult = [0i32; 30];
        for k in 0..30 {
            gi_mult[k] = (((1u32 << sh_y) as f64 * 256.0) / nnfeat::GLOBAL_DIV3[k]).round() as i32;
        }
        let pdim_eff = if dw_pair { 2 * POOL_REGIONS * width } else { POOL_REGIONS * width };
        let (l1_wt_i16, l2_wt_i16) = if width == 64 || width == 32 || width == 16 {
            (
                Aligned::from_vec(transpose_w(&l1q, nets, pdim_eff, l1)),
                Aligned::from_vec(transpose_w(&l2q, nets, if pair { 2 * l1 } else { l1 }, l2)),
            )
        } else {
            (Aligned::from_vec(Vec::new()), Aligned::from_vec(Vec::new()))
        };

        Self {
            fingerprint,
            entries,
            width,
            l1,
            l2,
            nets,
            globals,
            pair,
            dw_pair,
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
            l1_wt_i16,
            l2_wt_i16,
            l1_gw_t_i16,
            gi_mult,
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
        let net = (empties * self.nets / 50).min(self.nets - 1);
        let (db_us, glob) = globals_f32_of(self.globals, b);
        let w = self.width;
        let pdim = POOL_REGIONS * w;

        let mut x = [[0.0f32; 64]; SQUARES];
        for sq in 0..SQUARES {
            let id = idx[sq] as usize;
            x[sq][..w].copy_from_slice(&self.lut[id * w..(id + 1) * w]);
        }

        let mut pools = [[0.0f32; 64]; POOL_REGIONS];
        let mut pools2 = [[0.0f32; 64]; POOL_REGIONS];
        let tab = pat3::tables();
        for sq in 0..SQUARES {
            let r0 = (sq / 7) as i32;
            let c0 = (sq % 7) as i32;
            let mut rad_sum = [[0.0f32; 64]; D4_RADII];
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
                if self.dw_pair {
                    let y2 = y * y;
                    pools2[0][c] += y2 * (1.0 / 16.0);
                    pools2[1 + g][c] += y2 * gs;
                }
            }
        }

        let mut p_in = [0.0f32; 320];
        let pdim_eff = if self.dw_pair { 2 * pdim } else { pdim };
        let drow = &self.dtab[db_us * pdim_eff..(db_us + 1) * pdim_eff];
        for reg in 0..POOL_REGIONS {
            for c in 0..w {
                let k = reg * w + c;
                p_in[k] = (pools[reg][c] + drow[k]).clamp(0.0, 1.0);
            }
        }
        if self.dw_pair {
            for reg in 0..POOL_REGIONS {
                for c in 0..w {
                    let k = pdim + reg * w + c;
                    p_in[k] = (pools2[reg][c] + drow[k]).clamp(0.0, 1.0);
                }
            }
        }

        let mut h1 = [0.0f32; 64];
        let fg_off = (net * DELTA_BINS + db_us) * self.l1;
        for j in 0..self.l1 {
            let r = net * self.l1 + j;
            let row = &self.l1_w[r * pdim_eff..(r + 1) * pdim_eff];
            let mut s = self.l1_b[r];
            for k in 0..pdim_eff {
                s += row[k] * p_in[k];
            }
            let grow = &self.l1_gw[r * self.globals..(r + 1) * self.globals];
            for k in 0..self.globals {
                s += grow[k] * glob[k];
            }
            let hc = s.clamp(0.0, 1.0);
            h1[j] = hc + hc * self.film_g[fg_off + j] + self.film_b[fg_off + j];
        }

        let mut h1_c = [0.0f32; 64];
        for j in 0..self.l1 {
            h1_c[j] = h1[j].clamp(0.0, 1.0);
        }
        // Pair activations (T5B3): p1 = [clamp(h1) || clamp(h1)^2]; legacy: p1 = h1 (unclamped FiLM out).
        let in2 = if self.pair { 2 * self.l1 } else { self.l1 };
        let mut p1 = [0.0f32; 128];
        for j in 0..self.l1 {
            p1[j] = h1_c[j];
            if self.pair {
                p1[self.l1 + j] = h1_c[j] * h1_c[j];
            }
        }
        let mut h2 = [0.0f32; 64];
        for j in 0..self.l2 {
            let r = net * self.l2 + j;
            let row = &self.l2_w[r * in2..(r + 1) * in2];
            let mut s = self.l2_b[r];
            for k in 0..in2 {
                s += row[k] * p1[k];
            }
            h2[j] = s.clamp(0.0, 1.0);
        }
        let out2 = if self.pair { 2 * self.l2 } else { self.l2 };
        let mut p2 = [0.0f32; 128];
        for j in 0..self.l2 {
            p2[j] = h2[j];
            if self.pair {
                p2[self.l2 + j] = h2[j] * h2[j];
            }
        }

        if !self.pair {
            for j in 0..self.l1 {
                p1[j] = h1[j]; // legacy output reads the unclamped FiLM output
            }
        }
        let orow = &self.out_w[net * (in2 + out2)..(net + 1) * (in2 + out2)];
        let mut o = self.out_b[net];
        for j in 0..in2 {
            o += orow[j] * p1[j];
        }
        for j in 0..out2 {
            o += orow[in2 + j] * p2[j];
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
        let net = (empties * self.nets / 50).min(self.nets - 1);
        let (db_us, gi) = globals_int_of(self.globals, b);
        let w = self.width;
        let pdim = POOL_REGIONS * w;
        let pdim_eff = if self.dw_pair { 2 * pdim } else { pdim };

        let mut grid = [[0i16; 64]; 121];
        for r in 0..7usize {
            for c in 0..7usize {
                let id = idx[r * 7 + c] as usize;
                let row = &self.lut_i16[id * w..(id + 1) * w];
                grid[(r + 2) * 11 + (c + 2)][..w].copy_from_slice(row);
            }
        }
        let mut g = [[0i16; 64]; 4];
        let mut g2 = [[0i32; 64]; 4];
        let tab = pat3::tables();
        let top_y = 1i16 << self.sh_y;
        let res_shift = 15 - self.sh_dw as i32;
        let mut sq = 0usize;
        for r in 2..9usize {
            for c in 2..9usize {
                let base = r * 11 + c;
                let center = grid[base];
                let mut sums = [[0i16; 64]; 6];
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
                    let act = m.clamp(0, top_y as i32);
                    g[grp][ch] += act as i16;
                    if self.dw_pair {
                        g2[grp][ch] += (act * act) >> self.sh_y;
                    }
                }
                sq += 1;
            }
        }
        let drow = &self.dtab_i16[db_us * pdim_eff..(db_us + 1) * pdim_eff];
        let mut p_i16 = [0i16; 320];
        let shifts = [4i32, 3, 3, 3, 2];
        for ch in 0..w {
            let glob = g[0][ch] + g[1][ch] + g[2][ch] + g[3][ch];
            let vals = [glob, g[0][ch], g[1][ch], g[2][ch], g[3][ch]];
            for reg in 0..5 {
                let s = shifts[reg];
                let q = (vals[reg] + (1i16 << (s - 1))) >> s;
                p_i16[reg * w + ch] = q.saturating_add(drow[reg * w + ch]).clamp(0, top_y);
            }
            if self.dw_pair {
                let glob2 = g2[0][ch] + g2[1][ch] + g2[2][ch] + g2[3][ch];
                let vals2 = [glob2, g2[0][ch], g2[1][ch], g2[2][ch], g2[3][ch]];
                for reg in 0..5 {
                    let s = shifts[reg];
                    let q = (vals2[reg] + (1i32 << (s - 1))) >> s;
                    p_i16[pdim + reg * w + ch] =
                        (q + drow[pdim + reg * w + ch] as i32).clamp(0, top_y as i32) as i16;
                }
            }
        }

        let mut h1_i16 = [0i16; 64];
        let mut h1_c = [0i16; 64];
        let sh_hc = self.sh_y as i32 + self.sh_w1 as i32 - 10;
        let half1 = 1i32 << (sh_hc - 1);
        let fg_off = (net * DELTA_BINS + db_us) * self.l1;
        for j in 0..self.l1 {
            let r = net * self.l1 + j;
            let row = &self.l1_w_i16[r * pdim_eff..(r + 1) * pdim_eff];
            let mut s = self.l1_b_i32[r];
            for k in 0..pdim_eff {
                s += p_i16[k] as i32 * row[k] as i32;
            }
            let grow = &self.l1_gw_i32[r * self.globals..(r + 1) * self.globals];
            for k in 0..self.globals {
                s += grow[k] * gi[k];
            }
            let hc = ((s + half1) >> sh_hc).clamp(0, 1024);
            let fx = ((hc << 8) + hc * self.film_g_i32[fg_off + j] + self.film_b_i32[fg_off + j] + 128) >> 8;
            let h1v = fx.clamp(-32766, 32766) as i16;
            h1_i16[j] = h1v;
            h1_c[j] = h1v.clamp(0, 1024);
        }

        // Pair activations (T5B3): p1/p2 = [clamp || clamp^2 >> 10] at 2^10 scale.
        let in2 = if self.pair { 2 * self.l1 } else { self.l1 };
        let mut p1 = [0i16; 128];
        for j in 0..self.l1 {
            p1[j] = h1_c[j];
            if self.pair {
                let c = h1_c[j] as i32;
                p1[self.l1 + j] = ((c * c) >> 10) as i16;
            }
        }
        let mut h2_i16 = [0i16; 64];
        let half2 = 1i32 << (self.sh_w2 - 1);
        for j in 0..self.l2 {
            let r = net * self.l2 + j;
            let row = &self.l2_w_i16[r * in2..(r + 1) * in2];
            let mut s = self.l2_b_i32[r];
            for k in 0..in2 {
                s += p1[k] as i32 * row[k] as i32;
            }
            h2_i16[j] = ((s + half2) >> self.sh_w2).clamp(0, 1024) as i16;
        }
        let out2 = if self.pair { 2 * self.l2 } else { self.l2 };
        let mut p2 = [0i16; 128];
        for j in 0..self.l2 {
            p2[j] = h2_i16[j];
            if self.pair {
                let c = h2_i16[j] as i32;
                p2[self.l2 + j] = ((c * c) >> 10) as i16;
            }
        }

        if !self.pair {
            p1[..self.l1].copy_from_slice(&h1_i16[..self.l1]); // legacy output reads unclamped FiLM out
        }
        let orow = &self.out_w_i16[net * (in2 + out2)..(net + 1) * (in2 + out2)];
        let mut os = self.out_b_i32[net];
        for j in 0..in2 {
            os += orow[j] as i32 * p1[j] as i32;
        }
        for j in 0..out2 {
            os += orow[in2 + j] as i32 * p2[j] as i32;
        }

        let dis_cp = if self.has_dis {
            let drow = &self.dis_w_i16[net * (in2 + out2)..(net + 1) * (in2 + out2)];
            let mut ds = self.dis_b_i32[net];
            for j in 0..in2 {
                ds += drow[j] as i32 * p1[j] as i32;
            }
            for j in 0..out2 {
                ds += drow[in2 + j] as i32 * p2[j] as i32;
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
        if self.width == 64 || self.width == 32 {
            unsafe { self.forward_avx2_generic::<PF>(b) }
        } else if self.width == 16 {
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
        let net = (empties * self.nets / 50).min(self.nets - 1);
        let (db_us, gi) = globals_int_of(self.globals, b);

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
        let wp = self.l1_w_i16.0.as_ptr().add(net * 64 * 80) as *const __m256i;
        let l1bp = self.l1_b_i32.0.as_ptr().add(net * 64);
        let l1gp = self.l1_gw_i32.0.as_ptr().add(net * 64 * self.globals);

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
                let gr = l1gp.add((o4 + j) * self.globals);
                for k in 0..self.globals { tmp[j] += *gr.add(k) * gi[k]; }





            }
            _mm_storeu_si128(
                h1_raw.as_mut_ptr().add(o4) as *mut __m128i,
                _mm_loadu_si128(tmp.as_ptr() as *const __m128i),
            );
        }

        self.avx2_finish_head(&h1_raw, net, db_us)
    }

    /// Two-half 16-lane AVX2 frontend for width = 32 (B3-32-D4DW5), reusing one L1d-hot grid[121] to avoid register spills.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi2")]
    unsafe fn forward_avx2_w32<const PF: usize>(&self, b: &Board) -> (f32, i32) {
        use std::arch::x86_64::*;
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4_bmi2(b.me(), b.opp(), &mut idx);
        let empties = b.empty().count_ones() as usize;
        let net = (empties * self.nets / 50).min(self.nets - 1);
        let (db_us, gi) = globals_int_of(self.globals, b);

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
            let (mut gs0l, mut gs0h, mut gs1l, mut gs1h, mut gs2l, mut gs2h, mut gs3l, mut gs3h) =
                (z, z, z, z, z, z, z, z);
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
                    if self.dw_pair {
                        let a_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(act));
                        let a_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(act, 1));
                        let shv = _mm256_set1_epi32(self.sh_y as i32);
                        let s_lo = _mm256_srlv_epi32(_mm256_mullo_epi32(a_lo, a_lo), shv);
                        let s_hi = _mm256_srlv_epi32(_mm256_mullo_epi32(a_hi, a_hi), shv);
                        match *tab.sq_pool_group.get_unchecked(sq) {
                            0 => { gs0l = _mm256_add_epi32(gs0l, s_lo); gs0h = _mm256_add_epi32(gs0h, s_hi); }
                            1 => { gs1l = _mm256_add_epi32(gs1l, s_lo); gs1h = _mm256_add_epi32(gs1h, s_hi); }
                            2 => { gs2l = _mm256_add_epi32(gs2l, s_lo); gs2h = _mm256_add_epi32(gs2h, s_hi); }
                            _ => { gs3l = _mm256_add_epi32(gs3l, s_lo); gs3h = _mm256_add_epi32(gs3h, s_hi); }
                        }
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
        let wp = self.l1_w_i16.0.as_ptr().add(net * 64 * 160) as *const __m256i;
        let l1bp = self.l1_b_i32.0.as_ptr().add(net * 64);
        let l1gp = self.l1_gw_i32.0.as_ptr().add(net * 64 * self.globals);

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
                let gr = l1gp.add((o4 + j) * self.globals);
                for k in 0..self.globals { tmp[j] += *gr.add(k) * gi[k]; }





            }
            _mm_storeu_si128(
                h1_raw.as_mut_ptr().add(o4) as *mut __m128i,
                _mm_loadu_si128(tmp.as_ptr() as *const __m128i),
            );
        }

        self.avx2_finish_head(&h1_raw, net, db_us)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi2")]
    unsafe fn avx2_finish_head(&self, h1_raw: &[i32; 64], net: usize, db_us: usize) -> (f32, i32) {
        use std::arch::x86_64::*;
        let z = _mm256_setzero_si256();
        // Vectorized CReLU + FiLM on 64 lanes -> h1_i16[64] and h1_c[64] both at scale 2^10 = 1024
        let sh_hc = self.sh_y as i32 + self.sh_w1 as i32 - 10;
        let sh1 = _mm256_set1_epi32(sh_hc);
        let half1 = _mm256_set1_epi32(1i32 << (sh_hc - 1));
        let top1024_32 = _mm256_set1_epi32(1024);
        let top1024_16 = _mm256_set1_epi16(1024);
        let fg_off = (net * DELTA_BINS + db_us) * 64;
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
        let w2p = self.l2_w_i16.0.as_ptr().add(net * 32 * 64) as *const __m256i;
        let b2p = self.l2_b_i32.0.as_ptr().add(net * 32);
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
        let op = self.out_w_i16.0.as_ptr().add(net * 96) as *const __m256i;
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
        let os = _mm_cvtsi128_si32(o32) + *self.out_b_i32.0.get_unchecked(net);

        let dis_cp = if self.has_dis {
            let dp = self.dis_w_i16.0.as_ptr().add(net * 96) as *const __m256i;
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
            let ds = _mm_cvtsi128_si32(d32) + *self.dis_b_i32.0.get_unchecked(net);
            let sh = 10 + self.sh_out;
            let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
            ((prod >> sh) as i32).clamp(0, 30000)
        } else {
            0
        };
        (os as f32 * self.inv_out_scale, dis_cp)
    }

    /// Generic output-vectorized AVX2 kernel for width=64 shapes (l1 in {32,64}, l2 in {32,64}):
    /// the front-end streams 16-channel halves into an i16 pool array, and L1/L2 run on transposed
    /// weights (l1_wt_i16/l2_wt_i16) with broadcast input pairs â€” all outputs stay in <=8 i32
    /// accumulator registers and the pooled vector never pins registers (the w=32 kernel's
    /// pv_lo/pv_hi pattern would need 20 ymm at w=64 and spill on every output pass).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi2")]
    unsafe fn forward_avx2_generic<const PF: usize>(&self, b: &Board) -> (f32, i32) {
        use std::arch::x86_64::*;
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4_bmi2(b.me(), b.opp(), &mut idx);
        let empties = b.empty().count_ones() as usize;
        let net = (empties * self.nets / 50).min(self.nets - 1);
        let (db_us, gi) = globals_int_of(self.globals, b);
        let w = self.width;
        let halves = w / 16;
        let pdim = POOL_REGIONS * w;
        let pdim_eff = if self.dw_pair { 2 * pdim } else { pdim };
        let z = _mm256_setzero_si256();
        let top_y = _mm256_set1_epi16(1i16 << self.sh_y);
        let res_sh = _mm_cvtsi32_si128(15 - self.sh_dw as i32);
        let rnd4 = _mm256_set1_epi16(8);
        let rnd3 = _mm256_set1_epi16(4);
        let rnd2 = _mm256_set1_epi16(2);
        let lp = self.lut_i16.0.as_ptr();
        let tab = pat3::tables();
        let mut grid = [_mm256_setzero_si256(); 121];
        let mut p = [0i16; 320];
        let dp_base = self.dtab_i16.0.as_ptr().add(db_us * pdim_eff) as *const __m256i;

        for half in 0..halves {
            for r in 0..7usize {
                for c in 0..7usize {
                    let sq = r * 7 + c;
                    if PF > 0 && sq + PF < SQUARES {
                        let nidx = *idx.get_unchecked(sq + PF) as usize;
                        _mm_prefetch(lp.add(nidx * w + half * 16) as *const i8, _MM_HINT_T0);
                    }
                    let id = *idx.get_unchecked(sq) as usize;
                    *grid.get_unchecked_mut((r + 2) * 11 + (c + 2)) =
                        _mm256_loadu_si256(lp.add(id * w + half * 16) as *const __m256i);
                }
            }

            let dwb = _mm256_loadu_si256(self.dw_b_i16.0.as_ptr().add(half * 16) as *const __m256i);
            let wptr = self.dw_i16.0.as_ptr() as *const __m256i;
            let w0 = _mm256_loadu_si256(wptr.add(half));
            let w1 = _mm256_loadu_si256(wptr.add(halves + half));
            let w2 = _mm256_loadu_si256(wptr.add(2 * halves + half));
            let w3 = _mm256_loadu_si256(wptr.add(3 * halves + half));
            let w4 = _mm256_loadu_si256(wptr.add(4 * halves + half));
            let w5 = _mm256_loadu_si256(wptr.add(5 * halves + half));

            let mut g0 = z;
            let mut g1 = z;
            let mut g2 = z;
            let mut g3 = z;
            let (mut gs0l, mut gs0h, mut gs1l, mut gs1h, mut gs2l, mut gs2h, mut gs3l, mut gs3h) =
                (z, z, z, z, z, z, z, z);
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
                    if self.dw_pair {
                        let a_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(act));
                        let a_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(act, 1));
                        let shv = _mm256_set1_epi32(self.sh_y as i32);
                        let s_lo = _mm256_srlv_epi32(_mm256_mullo_epi32(a_lo, a_lo), shv);
                        let s_hi = _mm256_srlv_epi32(_mm256_mullo_epi32(a_hi, a_hi), shv);
                        match *tab.sq_pool_group.get_unchecked(sq) {
                            0 => { gs0l = _mm256_add_epi32(gs0l, s_lo); gs0h = _mm256_add_epi32(gs0h, s_hi); }
                            1 => { gs1l = _mm256_add_epi32(gs1l, s_lo); gs1h = _mm256_add_epi32(gs1h, s_hi); }
                            2 => { gs2l = _mm256_add_epi32(gs2l, s_lo); gs2h = _mm256_add_epi32(gs2h, s_hi); }
                            _ => { gs3l = _mm256_add_epi32(gs3l, s_lo); gs3h = _mm256_add_epi32(gs3h, s_hi); }
                        }
                    }
                    sq += 1;
                }
            }

            let glob = _mm256_add_epi16(_mm256_add_epi16(g0, g1), _mm256_add_epi16(g2, g3));
            let vals = [glob, g0, g1, g2, g3];
            for reg in 0..POOL_REGIONS {
                let v = match reg {
                    0 => _mm256_srai_epi16::<4>(_mm256_adds_epi16(glob, rnd4)),
                    4 => _mm256_srai_epi16::<2>(_mm256_adds_epi16(g3, rnd2)),
                    _ => _mm256_srai_epi16::<3>(_mm256_adds_epi16(vals[reg], rnd3)),
                };
                let outv = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_adds_epi16(v, _mm256_loadu_si256(dp_base.add(reg * halves + half))), z),
                    top_y,
                );
                _mm256_storeu_si256(p.as_mut_ptr().add(reg * w + half * 16) as *mut __m256i, outv);
            }
            if self.dw_pair {
                let gs_tot_l = _mm256_add_epi32(_mm256_add_epi32(gs0l, gs1l), _mm256_add_epi32(gs2l, gs3l));
                let gs_tot_h = _mm256_add_epi32(_mm256_add_epi32(gs0h, gs1h), _mm256_add_epi32(gs2h, gs3h));
                let gsp: [(__m256i, __m256i); 5] = [
                    (gs_tot_l, gs_tot_h),
                    (gs0l, gs0h),
                    (gs1l, gs1h),
                    (gs2l, gs2h),
                    (gs3l, gs3h),
                ];
                let offs2 = [4i32, 3, 3, 3, 2];
                let mut tmp = [0i32; 16];
                for reg in 0..POOL_REGIONS {
                    let s = offs2[reg];
                    let shv = _mm256_set1_epi32(s);
                    let rnd = _mm256_set1_epi32(1i32 << (s - 1));
                    let dp = dp_base.add(pdim / 16 + reg * halves + half);
                    let dvec = _mm256_loadu_si256(dp);
                    let d_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(dvec));
                    let d_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(dvec, 1));
                    let top32 = _mm256_set1_epi32(1i32 << self.sh_y);
                    let v_lo = _mm256_min_epi32(
                        _mm256_max_epi32(
                            _mm256_add_epi32(_mm256_srlv_epi32(_mm256_add_epi32(gsp[reg].0, rnd), shv), d_lo),
                            _mm256_setzero_si256(),
                        ),
                        top32,
                    );
                    let v_hi = _mm256_min_epi32(
                        _mm256_max_epi32(
                            _mm256_add_epi32(_mm256_srlv_epi32(_mm256_add_epi32(gsp[reg].1, rnd), shv), d_hi),
                            _mm256_setzero_si256(),
                        ),
                        top32,
                    );
                    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, v_lo);
                    _mm256_storeu_si256(tmp.as_mut_ptr().add(8) as *mut __m256i, v_hi);
                    for j in 0..16 {
                        p[pdim + reg * w + half * 16 + j] = tmp[j] as i16;
                    }
                }
            }
        }

        // L1 (pdim -> l1) output-vectorized on transposed weights: 8 outputs per i32 accumulator.
        let l1b = self.l1 / 8;
        let mut acc = [_mm256_setzero_si256(); 8];
        let wt = self.l1_wt_i16.0.as_ptr().add(net * (pdim_eff / 2) * l1b * 16) as *const __m256i;
        for ip in 0..pdim_eff / 2 {
            let pair = _mm256_set1_epi32((((p[2 * ip + 1] as u16 as u32) << 16) | (p[2 * ip] as u16 as u32)) as i32);
            for ob in 0..l1b {
                acc[ob] = _mm256_add_epi32(acc[ob], _mm256_madd_epi16(pair, _mm256_loadu_si256(wt.add(ip * l1b + ob))));
            }
        }
        // T5B2: fold globals into the L1 dot as extra broadcast pairs (divisors in gi_mult).
        if self.globals >= nnfeat::GLOBAL_K2 {
            let mut gi_s = [0i16; 30];
            for k in 0..self.globals {
                gi_s[k] = ((gi[k] * self.gi_mult[k]) >> 8).clamp(-32766, 32766) as i16;
            }
            let gwt = self.l1_gw_t_i16.0.as_ptr().add(net * (self.globals / 2) * l1b * 16) as *const __m256i;
            for kp in 0..self.globals / 2 {
                let pair = _mm256_set1_epi32((((gi_s[2 * kp + 1] as u16 as u32) << 16) | (gi_s[2 * kp] as u16 as u32)) as i32);
                for ob in 0..l1b {
                    acc[ob] = _mm256_add_epi32(acc[ob], _mm256_madd_epi16(pair, _mm256_loadu_si256(gwt.add(kp * l1b + ob))));
                }
            }
        }
        let mut h1_raw = [0i32; 64];
        let bptr = self.l1_b_i32.0.as_ptr().add(net * self.l1);
        for ob in 0..l1b {
            let a = _mm256_add_epi32(acc[ob], _mm256_loadu_si256(bptr.add(ob * 8) as *const __m256i));
            _mm256_storeu_si256(h1_raw.as_mut_ptr().add(ob * 8) as *mut __m256i, a);
        }
        if self.globals < nnfeat::GLOBAL_K2 {
            let gptr = self.l1_gw_i32.0.as_ptr().add(net * self.l1 * self.globals);
            for j in 0..self.l1 {
                let gr = gptr.add(j * self.globals);
                for k in 0..self.globals { h1_raw[j] += *gr.add(k) * gi[k]; }
            }
        }

        // CReLU + FiLM in 16-wide blocks.
        let sh_hc = self.sh_y as i32 + self.sh_w1 as i32 - 10;
        let sh1 = _mm256_set1_epi32(sh_hc);
        let half1 = _mm256_set1_epi32(1i32 << (sh_hc - 1));
        let top1024_32 = _mm256_set1_epi32(1024);
        let top1024_16 = _mm256_set1_epi16(1024);
        let fg_off = (net * DELTA_BINS + db_us) * self.l1;
        let fgp = self.film_g_i32.0.as_ptr().add(fg_off) as *const __m256i;
        let fbp = self.film_b_i32.0.as_ptr().add(fg_off) as *const __m256i;
        let rnd128 = _mm256_set1_epi32(128);
        let lo_cap = _mm256_set1_epi32(-32766);
        let hi_cap = _mm256_set1_epi32(32766);
        let mut h1_i16 = [0i16; 64];
        let mut h1_c = [0i16; 64];
        for blk in 0..self.l1 / 16 {
            let hp = h1_raw.as_ptr().add(blk * 16) as *const __m256i;
            let do_8 = |v: __m256i, fg: __m256i, fb: __m256i| -> __m256i {
                let hc = _mm256_min_epi32(_mm256_max_epi32(_mm256_srav_epi32(_mm256_add_epi32(v, half1), sh1), z), top1024_32);
                let fx = _mm256_srai_epi32::<8>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_slli_epi32::<8>(hc), _mm256_mullo_epi32(hc, fg)),
                    _mm256_add_epi32(fb, rnd128),
                ));
                _mm256_min_epi32(_mm256_max_epi32(fx, lo_cap), hi_cap)
            };
            let v_lo = do_8(_mm256_loadu_si256(hp), _mm256_loadu_si256(fgp.add(blk * 2)), _mm256_loadu_si256(fbp.add(blk * 2)));
            let v_hi = do_8(_mm256_loadu_si256(hp.add(1)), _mm256_loadu_si256(fgp.add(blk * 2 + 1)), _mm256_loadu_si256(fbp.add(blk * 2 + 1)));
            let pk16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(v_lo, v_hi));
            _mm256_storeu_si256(h1_i16.as_mut_ptr().add(blk * 16) as *mut __m256i, pk16);
            _mm256_storeu_si256(h1_c.as_mut_ptr().add(blk * 16) as *mut __m256i, _mm256_min_epi16(_mm256_max_epi16(pk16, z), top1024_16));
        }

        // Pair activations (T5B3): p1 = [clamp(h1) || clamp(h1)^2>>10]; legacy: p1 = h1_i16.
        let in2 = if self.pair { 2 * self.l1 } else { self.l1 };
        let mut p1 = [0i16; 128];
        if self.pair {
            p1[..self.l1].copy_from_slice(&h1_c[..self.l1]);
            for blk in 0..self.l1 / 16 {
                let v = _mm256_loadu_si256(h1_c.as_ptr().add(blk * 16) as *const __m256i);
                let lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v));
                let hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v));
                let sq_lo = _mm256_srai_epi32(_mm256_mullo_epi32(lo, lo), 10);
                let sq_hi = _mm256_srai_epi32(_mm256_mullo_epi32(hi, hi), 10);
                let pk = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(sq_lo, sq_hi));
                _mm256_storeu_si256(p1.as_mut_ptr().add(self.l1 + blk * 16) as *mut __m256i, pk);
            }
        } else {
            p1[..self.l1].copy_from_slice(&h1_c[..self.l1]);
        }

        // L2 (in2 -> l2) output-vectorized on transposed weights.
        let l2b = self.l2 / 8;
        let mut acc2 = [_mm256_setzero_si256(); 8];
        let wt2 = self.l2_wt_i16.0.as_ptr().add(net * (in2 / 2) * l2b * 16) as *const __m256i;
        for ip in 0..in2 / 2 {
            let pr = _mm256_set1_epi32((((p1[2 * ip + 1] as u16 as u32) << 16) | (p1[2 * ip] as u16 as u32)) as i32);
            for ob in 0..l2b {
                acc2[ob] = _mm256_add_epi32(acc2[ob], _mm256_madd_epi16(pr, _mm256_loadu_si256(wt2.add(ip * l2b + ob))));
            }
        }
        let mut h2_raw = [0i32; 64];
        let b2p = self.l2_b_i32.0.as_ptr().add(net * self.l2);
        for ob in 0..l2b {
            let a = _mm256_add_epi32(acc2[ob], _mm256_loadu_si256(b2p.add(ob * 8) as *const __m256i));
            _mm256_storeu_si256(h2_raw.as_mut_ptr().add(ob * 8) as *mut __m256i, a);
        }
        let sh2 = _mm256_set1_epi32(self.sh_w2 as i32);
        let half2 = _mm256_set1_epi32(1i32 << (self.sh_w2 - 1));
        let mut h2_i16 = [0i16; 64];
        for blk in 0..self.l2 / 16 {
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

        // Pair activations at L2 for the output read (T5B3): p2 = [clamp(h2) || clamp(h2)^2>>10].
        let out2 = if self.pair { 2 * self.l2 } else { self.l2 };
        let mut p2 = [0i16; 128];
        p2[..self.l2].copy_from_slice(&h2_i16[..self.l2]);
        if self.pair {
            for blk in 0..self.l2 / 16 {
                let v = _mm256_loadu_si256(h2_i16.as_ptr().add(blk * 16) as *const __m256i);
                let lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v));
                let hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v));
                let sq_lo = _mm256_srai_epi32(_mm256_mullo_epi32(lo, lo), 10);
                let sq_hi = _mm256_srai_epi32(_mm256_mullo_epi32(hi, hi), 10);
                let pk = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(sq_lo, sq_hi));
                _mm256_storeu_si256(p2.as_mut_ptr().add(self.l2 + blk * 16) as *mut __m256i, pk);
            }
        }

        // Output + disagreement over p1 || p2 in 16-wide blocks.
        // Legacy (non-pair) output reads the unclamped h1_i16, not the clamped L2 input.
        let total = in2 + out2;
        let (h1p, h2p) = if self.pair {
            (p1.as_ptr(), p2.as_ptr())
        } else {
            (h1_i16.as_ptr(), h2_i16.as_ptr())
        };
        let dot16 = |wptr: *const i16| -> i32 {
            let mut osum = _mm256_setzero_si256();
            for blk in 0..total / 16 {
                let src = if blk * 16 < in2 { h1p.add(blk * 16) } else { h2p.add(blk * 16 - in2) };
                osum = _mm256_add_epi32(osum, _mm256_madd_epi16(_mm256_loadu_si256(src as *const __m256i), _mm256_loadu_si256(wptr.add(blk * 16) as *const __m256i)));
            }
            let o128 = _mm_add_epi32(_mm256_castsi256_si128(osum), _mm256_extracti128_si256::<1>(osum));
            let o64 = _mm_add_epi32(o128, _mm_shuffle_epi32::<0x4E>(o128));
            let o32 = _mm_add_epi32(o64, _mm_shuffle_epi32::<0xB1>(o64));
            _mm_cvtsi128_si32(o32)
        };
        let os = dot16(self.out_w_i16.0.as_ptr().add(net * total)) + *self.out_b_i32.0.get_unchecked(net);
        let dis_cp = if self.has_dis {
            let ds = dot16(self.dis_w_i16.0.as_ptr().add(net * total)) + *self.dis_b_i32.0.get_unchecked(net);
            let sh = 10 + self.sh_out;
            let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
            ((prod >> sh) as i32).clamp(0, 30000)
        } else {
            0
        };
        (os as f32 * self.inv_out_scale, dis_cp)
    }
}

/// Floats in one T5C net slice: lut, dw, dw_b, dtab, l1_w, l1_b, l1_gw, film_g, film_b,
/// l2_w, l2_b, out_w, out_b, dis_w, dis_b (dis always present in T5C).
fn t5c_per_net_floats(entries: usize, width: usize, l1: usize, l2: usize) -> usize {
    let pdim = POOL_REGIONS * width;
    entries * width
        + D4_RADII * width
        + width
        + DELTA_BINS * pdim
        + l1 * pdim
        + l1
        + l1 * GLOBAL_K
        + 2 * DELTA_BINS * l1
        + l2 * l1
        + l2
        + (l1 + l2)
        + 1
        + (l1 + l2)
        + 1
}

struct F32C {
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
    out_b: f32,
    dis_w: Vec<f32>,
    dis_b: f32,
}

struct QuantC {
    sh_y: u8,
    sh_dw: u8,
    sh_w1: u8,
    sh_w2: u8,
    sh_out: u8,
    inv_out_scale: f32,
    lut_i16: Aligned<i16>,
    dw_i16: Aligned<i16>,
    dw_b_i16: Aligned<i16>,
    dtab_i16: Aligned<i16>,
    l1_w_i16: Aligned<i16>,
    l1_wt_i16: Aligned<i16>,
    l1_b_i32: Aligned<i32>,
    l1_gw_i32: Aligned<i32>,
    film_g_i32: Aligned<i32>,
    film_b_i32: Aligned<i32>,
    l2_w_i16: Aligned<i16>,
    l2_wt_i16: Aligned<i16>,
    l2_b_i32: Aligned<i32>,
    out_w_i16: Aligned<i16>,
    out_b_i32: i32,
    dis_w_i16: Aligned<i16>,
    dis_b_i32: i32,
}

struct NetC {
    f: Option<F32C>,
    q: QuantC,
}

/// T5C1: `nets` whole nets (full trunk+head per net), selected by empty count.
/// Disk tier: raw file bytes retained. RAM tier: quantized slices materialized
/// only for nets in the reachable range (see `ensure_range`); the rest never
/// leave disk. Eval touches one slice, which streams through L1/L2/L3 caches.
pub struct Tnn5C {
    pub fingerprint: u64,
    pub entries: usize,
    pub width: usize,
    pub l1: usize,
    pub l2: usize,
    pub nets: usize,
    raw: Vec<u8>,
    slots: Vec<RwLock<Option<Arc<NetC>>>>,
    drop_f32_on_load: std::sync::atomic::AtomicBool,
}

impl Tnn5C {
    fn new(fingerprint: u64, entries: usize, width: usize, l1: usize, l2: usize, nets: usize, raw: Vec<u8>) -> Self {
        Self {
            fingerprint,
            entries,
            width,
            l1,
            l2,
            nets,
            raw,
            slots: (0..nets).map(|_| RwLock::new(None)).collect(),
            drop_f32_on_load: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Net index for a position with `empties` empty squares (proportional ranges).
    pub fn net_of(&self, empties: usize) -> usize {
        (empties * self.nets / 50).min(self.nets - 1)
    }

    fn build_net(&self, net: usize) -> NetC {
        let (entries, width, l1, l2) = (self.entries, self.width, self.l1, self.l2);
        let pdim = POOL_REGIONS * width;
        let per = t5c_per_net_floats(entries, width, l1, l2);
        let mut p = 28 + 4 * per * net;
        let raw = &self.raw;
        let mut take = |n: usize| -> Vec<f32> {
            let v: Vec<f32> = raw[p..p + 4 * n]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            p += 4 * n;
            v
        };
        let lut = take(entries * width);
        let dw = take(D4_RADII * width);
        let dw_b = take(width);
        let dtab = take(DELTA_BINS * pdim);
        let l1_w = take(l1 * pdim);
        let l1_b = take(l1);
        let l1_gw = take(l1 * GLOBAL_K);
        let film_g = take(DELTA_BINS * l1);
        let film_b = take(DELTA_BINS * l1);
        let l2_w = take(l2 * l1);
        let l2_b = take(l2);
        let out_w = take(l1 + l2);
        let out_b = take(1)[0];
        let dis_w = take(l1 + l2);
        let dis_b = take(1)[0];

        let sh_dw = pick_pow2_i16(&dw, 10, 14);
        let ml = max_abs(&lut);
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

        let l1q = quantize_i16_vec(&l1_w, sh_w1);
        let l2q = quantize_i16_vec(&l2_w, sh_w2);
        let q = QuantC {
            sh_y,
            sh_dw,
            sh_w1,
            sh_w2,
            sh_out,
            inv_out_scale: (1.0 / out_scale) as f32,
            lut_i16: Aligned::from_vec(quantize_i16_vec(&lut, sh_grid)),
            dw_i16: Aligned::from_vec(quantize_i16_vec(&dw, sh_dw)),
            dw_b_i16: Aligned::from_vec(quantize_i16_vec(&dw_b, sh_y)),
            dtab_i16: Aligned::from_vec(quantize_i16_vec(&dtab, sh_y)),
            l1_wt_i16: Aligned::from_vec(transpose_w(&l1q, 1, pdim, l1)),
            l1_w_i16: Aligned::from_vec(l1q),
            l1_b_i32: Aligned::from_vec(l1_b_i32),
            l1_gw_i32: Aligned::from_vec(l1_gw_i32),
            film_g_i32: Aligned::from_vec(film_g_i32),
            film_b_i32: Aligned::from_vec(film_b_i32),
            l2_wt_i16: Aligned::from_vec(transpose_w(&l2q, 1, l1, l2)),
            l2_w_i16: Aligned::from_vec(l2q),
            l2_b_i32: Aligned::from_vec(l2_b_i32),
            out_w_i16: Aligned::from_vec(quantize_i16_vec(&out_w, sh_out)),
            out_b_i32: (out_b as f64 * out_scale).round() as i32,
            dis_w_i16: Aligned::from_vec(quantize_i16_vec(&dis_w, sh_out)),
            dis_b_i32: (dis_b as f64 * out_scale).round() as i32,
        };
        NetC {
            f: if self.drop_f32_on_load.load(std::sync::atomic::Ordering::Relaxed) {
                None
            } else {
                Some(F32C { lut, dw, dw_b, dtab, l1_w, l1_b, l1_gw, film_g, film_b, l2_w, l2_b, out_w, out_b, dis_w, dis_b })
            },
            q,
        }
    }

    fn with_net<R>(&self, net: usize, f: impl FnOnce(&NetC) -> R) -> R {
        {
            let g = self.slots[net].read().unwrap();
            if let Some(n) = &*g {
                return f(n);
            }
        }
        let built = Arc::new(self.build_net(net));
        {
            let mut w = self.slots[net].write().unwrap();
            if w.is_none() {
                *w = Some(Arc::clone(&built));
            }
        }
        let g = self.slots[net].read().unwrap();
        f(g.as_ref().unwrap())
    }

    /// Materialize nets in [lo, hi] (RAM tier) so search never faults them in mid-tree.
    pub fn ensure_range(&self, lo: usize, hi: usize) {
        for i in lo..=hi.min(self.nets - 1) {
            self.with_net(i, |_| ());
        }
    }

    /// Drop resident nets outside [lo, hi]: unreachable from the current root
    /// (empty counts only shrink), so they can never be evaluated this search/game.
    pub fn evict_outside(&self, lo: usize, hi: usize) {
        for (i, s) in self.slots.iter().enumerate() {
            if i < lo || i > hi {
                *s.write().unwrap() = None;
            }
        }
    }

    /// Indices of nets currently resident in RAM.
    pub fn resident_nets(&self) -> Vec<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.read().unwrap().is_some())
            .map(|(i, _)| i)
            .collect()
    }

    /// Approximate resident bytes (quantized tensors + retained f32 reference).
    pub fn resident_bytes(&self) -> usize {
        let mut total = 0usize;
        for s in &self.slots {
            let g = s.read().unwrap();
            if let Some(n) = &*g {
                let q = &n.q;
                total += (q.lut_i16.len() + q.dw_i16.len() + q.dw_b_i16.len() + q.dtab_i16.len() + q.l1_w_i16.len() + q.l1_wt_i16.len() + q.l2_w_i16.len() + q.l2_wt_i16.len() + q.out_w_i16.len() + q.dis_w_i16.len()) * 2;
                total += (q.l1_b_i32.len() + q.l1_gw_i32.len() + q.film_g_i32.len() + q.film_b_i32.len() + q.l2_b_i32.len()) * 4;
                if let Some(f) = &n.f {
                    total += (f.lut.len() + f.dw.len() + f.dw_b.len() + f.dtab.len() + f.l1_w.len() + f.l1_b.len() + f.l1_gw.len() + f.film_g.len() + f.film_b.len() + f.l2_w.len() + f.l2_b.len() + f.out_w.len() + f.dis_w.len()) * 4;
                }
            }
        }
        total
    }

    pub fn drop_f32_reference(&mut self) {
        self.drop_f32_on_load.store(true, std::sync::atomic::Ordering::Relaxed);
        for s in &self.slots {
            let mut g = s.write().unwrap();
            if let Some(arc) = g.as_mut() {
                if let Some(nc) = Arc::get_mut(arc) {
                    nc.f = None;
                }
            }
        }
    }

    fn net_idx(&self, b: &Board) -> usize {
        let empties = b.empty().count_ones() as usize;
        (empties * self.nets / 50).min(self.nets - 1)
    }

    pub fn forward_f32(&self, b: &Board) -> f32 {
        let net = self.net_idx(b);
        self.with_net(net, |n| {
            let f = n.f.as_ref().expect("T5C f32 reference dropped");
            let mut idx = [0u16; SQUARES];
            pat3::extract_49_border_d4(b.me(), b.opp(), &mut idx);
            let (db_us, _, glob) = nnfeat::global_features(b);
            let w = self.width;
            let pdim = POOL_REGIONS * w;
            let mut x = [[0.0f32; 64]; SQUARES];
            for sq in 0..SQUARES {
                let id = idx[sq] as usize;
                x[sq][..w].copy_from_slice(&f.lut[id * w..(id + 1) * w]);
            }
            let mut pools = [[0.0f32; 64]; POOL_REGIONS];
            let tab = pat3::tables();
            for sq in 0..SQUARES {
                let r0 = (sq / 7) as i32;
                let c0 = (sq % 7) as i32;
                let mut rad_sum = [[0.0f32; 64]; D4_RADII];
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
                    let mut m = x[sq][c] + f.dw_b[c];
                    for ri in 0..D4_RADII {
                        m += f.dw[ri * w + c] * rad_sum[ri][c];
                    }
                    let y = m.clamp(0.0, 1.0);
                    pools[0][c] += y * (1.0 / 16.0);
                    let gs = if g < 3 { 1.0 / 8.0 } else { 1.0 / 4.0 };
                    pools[1 + g][c] += y * gs;
                }
            }
            let mut p_in = [0.0f32; 320];
            let drow = &f.dtab[db_us * pdim..(db_us + 1) * pdim];
            for reg in 0..POOL_REGIONS {
                for c in 0..w {
                    let k = reg * w + c;
                    p_in[k] = (pools[reg][c] + drow[k]).clamp(0.0, 1.0);
                }
            }
            let fg_off = db_us * self.l1;
            let mut h1 = [0.0f32; 64];
            for j in 0..self.l1 {
                let row = &f.l1_w[j * pdim..(j + 1) * pdim];
                let mut s = f.l1_b[j];
                for k in 0..pdim {
                    s += row[k] * p_in[k];
                }
                let grow = &f.l1_gw[j * GLOBAL_K..(j + 1) * GLOBAL_K];
                for k in 0..GLOBAL_K {
                    s += grow[k] * glob[k];
                }
                let hc = s.clamp(0.0, 1.0);
                h1[j] = hc + hc * f.film_g[fg_off + j] + f.film_b[fg_off + j];
            }
            let mut h1_c = [0.0f32; 64];
            for j in 0..self.l1 {
                h1_c[j] = h1[j].clamp(0.0, 1.0);
            }
            let mut h2 = [0.0f32; 64];
            for j in 0..self.l2 {
                let row = &f.l2_w[j * self.l1..(j + 1) * self.l1];
                let mut s = f.l2_b[j];
                for k in 0..self.l1 {
                    s += row[k] * h1_c[k];
                }
                h2[j] = s.clamp(0.0, 1.0);
            }
            let mut o = f.out_b;
            for j in 0..self.l1 {
                o += f.out_w[j] * h1[j];
            }
            for j in 0..self.l2 {
                o += f.out_w[self.l1 + j] * h2[j];
            }
            o
        })
    }

    fn int_scalar_with(&self, b: &Board, q: &QuantC) -> (f32, i32) {
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4(b.me(), b.opp(), &mut idx);
        let (db_us, _, gi) = nnfeat::global_features_int(b);
        let w = self.width;
        let pdim = POOL_REGIONS * w;

        let mut grid = [[0i16; 64]; 121];
        for r in 0..7usize {
            for c in 0..7usize {
                let id = idx[r * 7 + c] as usize;
                let row = &q.lut_i16[id * w..(id + 1) * w];
                grid[(r + 2) * 11 + (c + 2)][..w].copy_from_slice(row);
            }
        }
        let mut g = [[0i16; 64]; 4];
        let tab = pat3::tables();
        let top_y = 1i16 << q.sh_y;
        let res_shift = 15 - q.sh_dw as i32;
        let mut sq = 0usize;
        for r in 2..9usize {
            for c in 2..9usize {
                let base = r * 11 + c;
                let center = grid[base];
                let mut sums = [[0i16; 64]; 6];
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
                    let mut m = (center[ch] >> res_shift) as i32 + q.dw_b_i16[ch] as i32;
                    for ri in 0..6 {
                        let prod = (sums[ri][ch] as i32 * q.dw_i16[ri * w + ch] as i32 + 16384) >> 15;
                        m += prod;
                    }
                    g[grp][ch] += (m.clamp(0, top_y as i32)) as i16;
                }
                sq += 1;
            }
        }
        let drow = &q.dtab_i16[db_us * pdim..(db_us + 1) * pdim];
        let mut p_i16 = [0i16; 320];
        let shifts = [4i32, 3, 3, 3, 2];
        for ch in 0..w {
            let glob = g[0][ch] + g[1][ch] + g[2][ch] + g[3][ch];
            let vals = [glob, g[0][ch], g[1][ch], g[2][ch], g[3][ch]];
            for reg in 0..5 {
                let s = shifts[reg];
                let qq = (vals[reg] + (1i16 << (s - 1))) >> s;
                p_i16[reg * w + ch] = qq.saturating_add(drow[reg * w + ch]).clamp(0, top_y);
            }
        }

        let mut h1_i16 = [0i16; 64];
        let mut h1_c = [0i16; 64];
        let sh_hc = q.sh_y as i32 + q.sh_w1 as i32 - 10;
        let half1 = 1i32 << (sh_hc - 1);
        let fg_off = db_us * self.l1;
        for j in 0..self.l1 {
            let row = &q.l1_w_i16[j * pdim..(j + 1) * pdim];
            let mut s = q.l1_b_i32[j];
            for k in 0..pdim {
                s += p_i16[k] as i32 * row[k] as i32;
            }
            let grow = &q.l1_gw_i32[j * GLOBAL_K..(j + 1) * GLOBAL_K];
            for k in 0..GLOBAL_K {
                s += grow[k] * gi[k];
            }
            let hc = ((s + half1) >> sh_hc).clamp(0, 1024);
            let fx = ((hc << 8) + hc * q.film_g_i32[fg_off + j] + q.film_b_i32[fg_off + j] + 128) >> 8;
            let h1v = fx.clamp(-32766, 32766) as i16;
            h1_i16[j] = h1v;
            h1_c[j] = h1v.clamp(0, 1024);
        }

        let mut h2_i16 = [0i16; 64];
        let half2 = 1i32 << (q.sh_w2 - 1);
        for j in 0..self.l2 {
            let row = &q.l2_w_i16[j * self.l1..(j + 1) * self.l1];
            let mut s = q.l2_b_i32[j];
            for k in 0..self.l1 {
                s += h1_c[k] as i32 * row[k] as i32;
            }
            h2_i16[j] = ((s + half2) >> q.sh_w2).clamp(0, 1024) as i16;
        }

        let mut os = q.out_b_i32;
        for j in 0..self.l1 {
            os += q.out_w_i16[j] as i32 * h1_i16[j] as i32;
        }
        for j in 0..self.l2 {
            os += q.out_w_i16[self.l1 + j] as i32 * h2_i16[j] as i32;
        }
        let mut ds = q.dis_b_i32;
        for j in 0..self.l1 {
            ds += q.dis_w_i16[j] as i32 * h1_i16[j] as i32;
        }
        for j in 0..self.l2 {
            ds += q.dis_w_i16[self.l1 + j] as i32 * h2_i16[j] as i32;
        }
        let sh = 10 + q.sh_out;
        let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
        let dis_cp = ((prod >> sh) as i32).clamp(0, 30000);
        (os as f32 * q.inv_out_scale, dis_cp)
    }

    pub fn forward_with_dis(&self, b: &Board) -> (f32, i32) {
        let net = self.net_idx(b);
        self.with_net(net, |n| {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2") {
                return unsafe { self.forward_avx2_c::<T5B_PREFETCH_K>(b, &n.q) };
            }
            self.int_scalar_with(b, &n.q)
        })
    }

    /// AVX2 output-vectorized kernel over one net's quantized slice (same math as
    /// `forward_avx2_generic`, tensors taken from the resident per-net slice).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi2")]
    unsafe fn forward_avx2_c<const PF: usize>(&self, b: &Board, q: &QuantC) -> (f32, i32) {
        use std::arch::x86_64::*;
        let mut idx = [0u16; SQUARES];
        pat3::extract_49_border_d4_bmi2(b.me(), b.opp(), &mut idx);
        let (db_us, _, gi) = nnfeat::global_features_int(b);
        let w = self.width;
        let halves = w / 16;
        let pdim = POOL_REGIONS * w;
        let z = _mm256_setzero_si256();
        let top_y = _mm256_set1_epi16(1i16 << q.sh_y);
        let res_sh = _mm_cvtsi32_si128(15 - q.sh_dw as i32);
        let rnd4 = _mm256_set1_epi16(8);
        let rnd3 = _mm256_set1_epi16(4);
        let rnd2 = _mm256_set1_epi16(2);
        let lp = q.lut_i16.0.as_ptr();
        let tab = pat3::tables();
        let mut grid = [_mm256_setzero_si256(); 121];
        let mut p = [0i16; 320];
        let dp_base = q.dtab_i16.0.as_ptr().add(db_us * pdim) as *const __m256i;

        for half in 0..halves {
            for r in 0..7usize {
                for c in 0..7usize {
                    let sq = r * 7 + c;
                    if PF > 0 && sq + PF < SQUARES {
                        let nidx = *idx.get_unchecked(sq + PF) as usize;
                        _mm_prefetch(lp.add(nidx * w + half * 16) as *const i8, _MM_HINT_T0);
                    }
                    let id = *idx.get_unchecked(sq) as usize;
                    *grid.get_unchecked_mut((r + 2) * 11 + (c + 2)) =
                        _mm256_loadu_si256(lp.add(id * w + half * 16) as *const __m256i);
                }
            }

            let dwb = _mm256_loadu_si256(q.dw_b_i16.0.as_ptr().add(half * 16) as *const __m256i);
            let wptr = q.dw_i16.0.as_ptr() as *const __m256i;
            let w0 = _mm256_loadu_si256(wptr.add(half));
            let w1 = _mm256_loadu_si256(wptr.add(halves + half));
            let w2 = _mm256_loadu_si256(wptr.add(2 * halves + half));
            let w3 = _mm256_loadu_si256(wptr.add(3 * halves + half));
            let w4 = _mm256_loadu_si256(wptr.add(4 * halves + half));
            let w5 = _mm256_loadu_si256(wptr.add(5 * halves + half));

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
            let vals = [glob, g0, g1, g2, g3];
            for reg in 0..POOL_REGIONS {
                let v = match reg {
                    0 => _mm256_srai_epi16::<4>(_mm256_adds_epi16(glob, rnd4)),
                    4 => _mm256_srai_epi16::<2>(_mm256_adds_epi16(g3, rnd2)),
                    _ => _mm256_srai_epi16::<3>(_mm256_adds_epi16(vals[reg], rnd3)),
                };
                let outv = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_adds_epi16(v, _mm256_loadu_si256(dp_base.add(reg * halves + half))), z),
                    top_y,
                );
                _mm256_storeu_si256(p.as_mut_ptr().add(reg * w + half * 16) as *mut __m256i, outv);
            }
        }

        let l1b = self.l1 / 8;
        let mut acc = [_mm256_setzero_si256(); 8];
        let wt = q.l1_wt_i16.0.as_ptr() as *const __m256i;
        for ip in 0..pdim / 2 {
            let pair = _mm256_set1_epi32((((p[2 * ip + 1] as u16 as u32) << 16) | (p[2 * ip] as u16 as u32)) as i32);
            for ob in 0..l1b {
                acc[ob] = _mm256_add_epi32(acc[ob], _mm256_madd_epi16(pair, _mm256_loadu_si256(wt.add(ip * l1b + ob))));
            }
        }
        let mut h1_raw = [0i32; 64];
        let bptr = q.l1_b_i32.0.as_ptr();
        for ob in 0..l1b {
            let a = _mm256_add_epi32(acc[ob], _mm256_loadu_si256(bptr.add(ob * 8) as *const __m256i));
            _mm256_storeu_si256(h1_raw.as_mut_ptr().add(ob * 8) as *mut __m256i, a);
        }
        let gptr = q.l1_gw_i32.0.as_ptr();
        for j in 0..self.l1 {
            let gr = gptr.add(j * GLOBAL_K);
            h1_raw[j] += *gr * gi[0] + *gr.add(1) * gi[1] + *gr.add(2) * gi[2] + *gr.add(3) * gi[3] + *gr.add(4) * gi[4] + *gr.add(5) * gi[5];
        }

        let sh_hc = q.sh_y as i32 + q.sh_w1 as i32 - 10;
        let sh1 = _mm256_set1_epi32(sh_hc);
        let half1 = _mm256_set1_epi32(1i32 << (sh_hc - 1));
        let top1024_32 = _mm256_set1_epi32(1024);
        let top1024_16 = _mm256_set1_epi16(1024);
        let fg_off = db_us * self.l1;
        let fgp = q.film_g_i32.0.as_ptr().add(fg_off) as *const __m256i;
        let fbp = q.film_b_i32.0.as_ptr().add(fg_off) as *const __m256i;
        let rnd128 = _mm256_set1_epi32(128);
        let lo_cap = _mm256_set1_epi32(-32766);
        let hi_cap = _mm256_set1_epi32(32766);
        let mut h1_i16 = [0i16; 64];
        let mut h1_c = [0i16; 64];
        for blk in 0..self.l1 / 16 {
            let hp = h1_raw.as_ptr().add(blk * 16) as *const __m256i;
            let do_8 = |v: __m256i, fg: __m256i, fb: __m256i| -> __m256i {
                let hc = _mm256_min_epi32(_mm256_max_epi32(_mm256_srav_epi32(_mm256_add_epi32(v, half1), sh1), z), top1024_32);
                let fx = _mm256_srai_epi32::<8>(_mm256_add_epi32(
                    _mm256_add_epi32(_mm256_slli_epi32::<8>(hc), _mm256_mullo_epi32(hc, fg)),
                    _mm256_add_epi32(fb, rnd128),
                ));
                _mm256_min_epi32(_mm256_max_epi32(fx, lo_cap), hi_cap)
            };
            let v_lo = do_8(_mm256_loadu_si256(hp), _mm256_loadu_si256(fgp.add(blk * 2)), _mm256_loadu_si256(fbp.add(blk * 2)));
            let v_hi = do_8(_mm256_loadu_si256(hp.add(1)), _mm256_loadu_si256(fgp.add(blk * 2 + 1)), _mm256_loadu_si256(fbp.add(blk * 2 + 1)));
            let pk16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(v_lo, v_hi));
            _mm256_storeu_si256(h1_i16.as_mut_ptr().add(blk * 16) as *mut __m256i, pk16);
            _mm256_storeu_si256(h1_c.as_mut_ptr().add(blk * 16) as *mut __m256i, _mm256_min_epi16(_mm256_max_epi16(pk16, z), top1024_16));
        }

        let l2b = self.l2 / 8;
        let mut acc2 = [_mm256_setzero_si256(); 8];
        let wt2 = q.l2_wt_i16.0.as_ptr() as *const __m256i;
        for ip in 0..self.l1 / 2 {
            let pair = _mm256_set1_epi32((((h1_c[2 * ip + 1] as u16 as u32) << 16) | (h1_c[2 * ip] as u16 as u32)) as i32);
            for ob in 0..l2b {
                acc2[ob] = _mm256_add_epi32(acc2[ob], _mm256_madd_epi16(pair, _mm256_loadu_si256(wt2.add(ip * l2b + ob))));
            }
        }
        let mut h2_raw = [0i32; 64];
        let b2p = q.l2_b_i32.0.as_ptr();
        for ob in 0..l2b {
            let a = _mm256_add_epi32(acc2[ob], _mm256_loadu_si256(b2p.add(ob * 8) as *const __m256i));
            _mm256_storeu_si256(h2_raw.as_mut_ptr().add(ob * 8) as *mut __m256i, a);
        }
        let sh2 = _mm256_set1_epi32(q.sh_w2 as i32);
        let half2 = _mm256_set1_epi32(1i32 << (q.sh_w2 - 1));
        let mut h2_i16 = [0i16; 64];
        for blk in 0..self.l2 / 16 {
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

        let total = self.l1 + self.l2;
        let h1p = h1_i16.as_ptr();
        let h2p = h2_i16.as_ptr();
        let dot16 = |wptr: *const i16| -> i32 {
            let mut osum = _mm256_setzero_si256();
            for blk in 0..total / 16 {
                let src = if blk * 16 < self.l1 { h1p.add(blk * 16) } else { h2p.add(blk * 16 - self.l1) };
                osum = _mm256_add_epi32(osum, _mm256_madd_epi16(_mm256_loadu_si256(src as *const __m256i), _mm256_loadu_si256(wptr.add(blk * 16) as *const __m256i)));
            }
            let o128 = _mm_add_epi32(_mm256_castsi256_si128(osum), _mm256_extracti128_si256::<1>(osum));
            let o64 = _mm_add_epi32(o128, _mm_shuffle_epi32::<0x4E>(o128));
            let o32 = _mm_add_epi32(o64, _mm_shuffle_epi32::<0xB1>(o64));
            _mm_cvtsi128_si32(o32)
        };
        let os = dot16(q.out_w_i16.0.as_ptr()) + q.out_b_i32;
        let ds = dot16(q.dis_w_i16.0.as_ptr()) + q.dis_b_i32;
        let sh = 10 + q.sh_out;
        let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
        let dis_cp = ((prod >> sh) as i32).clamp(0, 30000);
        (os as f32 * q.inv_out_scale, dis_cp)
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

    fn build_test_t5b_bytes_ab(width: usize, l1: usize, l2: usize, seed: u32) -> Vec<u8> {
        let pdim = POOL_REGIONS * width;
        let mut out = Vec::new();
        out.extend_from_slice(T5B_MAGIC);
        for v in [BORDER_D4_TOTAL as u32, width as u32, l1 as u32, l2 as u32, 15, 1] {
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
        push(&mut out, &det_f32(15 * l1 * pdim, 1.5, seed + 4));
        push(&mut out, &det_f32(15 * l1, 0.5, seed + 5));
        push(&mut out, &det_f32(15 * l1 * GLOBAL_K, 1.2, seed + 6));
        push(&mut out, &det_f32(15 * DELTA_BINS * l1, 1.5, seed + 7));
        push(&mut out, &det_f32(15 * DELTA_BINS * l1, 0.8, seed + 8));
        push(&mut out, &det_f32(15 * l2 * l1, 1.5, seed + 9));
        push(&mut out, &det_f32(15 * l2, 0.5, seed + 10));
        push(&mut out, &det_f32(15 * (l1 + l2), 1.5, seed + 11));
        push(&mut out, &det_f32(15, 0.4, seed + 12));
        push(&mut out, &det_f32(15 * (l1 + l2), 0.6, seed + 13));
        push(&mut out, &det_f32(15, 0.3, seed + 14));
        out
    }

    fn build_test_t5b_bytes_with_width(width: usize, seed: u32) -> Vec<u8> {
        build_test_t5b_bytes_ab(width, 64, 32, seed)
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
    fn t5b64_generic_shapes_match_scalar() {
        let boards = rand_boards(64);
        for (l1, l2) in [(32usize, 32usize), (32, 64), (64, 32), (64, 64)] {
            let net = match Tnn5::parse(&build_test_t5b_bytes_ab(64, l1, l2, 404)).unwrap() {
                Tnn5::TrackB(b) => b,
                _ => unreachable!(),
            };
            let mut max_diff = 0.0f32;
            for b in &boards {
                let fb = net.forward_f32(b);
                let (ib, db) = net.forward_with_dis(b);
                let (sb, dsb) = net.forward_int_scalar(b);
                assert!(
                    (ib - sb).abs() < 1e-4 && (db - dsb).abs() <= 2,
                    "T5B64 l1={l1} l2={l2} AVX2-generic vs scalar mismatch: {ib}/{db} vs {sb}/{dsb}"
                );
                max_diff = max_diff.max((fb - ib).abs());
            }
            assert!(max_diff < 0.2, "T5B64 l1={l1} l2={l2} quant diff too large: {max_diff}");
        }
    }

    fn build_test_t5c_bytes(width: usize, l1: usize, l2: usize, nets: usize, seed: u32) -> Vec<u8> {
        let pdim = POOL_REGIONS * width;
        let mut out = Vec::new();
        out.extend_from_slice(T5C_MAGIC);
        for v in [BORDER_D4_TOTAL as u32, width as u32, l1 as u32, l2 as u32, nets as u32, 1] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let push = |out: &mut Vec<u8>, v: &[f32]| {
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        };
        for n in 0..nets {
            let s = seed + 100 * n as u32;
            push(&mut out, &det_f32(BORDER_D4_TOTAL * width, 1.9, s));
            push(&mut out, &det_f32(D4_RADII * width, 1.5, s + 1));
            push(&mut out, &det_f32(width, 0.5, s + 2));
            push(&mut out, &det_f32(DELTA_BINS * pdim, 1.2, s + 3));
            push(&mut out, &det_f32(l1 * pdim, 1.5, s + 4));
            push(&mut out, &det_f32(l1, 0.5, s + 5));
            push(&mut out, &det_f32(l1 * GLOBAL_K, 1.2, s + 6));
            push(&mut out, &det_f32(DELTA_BINS * l1, 1.5, s + 7));
            push(&mut out, &det_f32(DELTA_BINS * l1, 0.8, s + 8));
            push(&mut out, &det_f32(l2 * l1, 1.5, s + 9));
            push(&mut out, &det_f32(l2, 0.5, s + 10));
            push(&mut out, &det_f32(l1 + l2, 1.5, s + 11));
            push(&mut out, &det_f32(1, 0.4, s + 12));
            push(&mut out, &det_f32(l1 + l2, 0.6, s + 13));
            push(&mut out, &det_f32(1, 0.3, s + 14));
        }
        out
    }

    fn board_with_empties(empties: usize, turn: u8) -> Board {
        let stones = 49 - empties;
        let a = (stones + 1) / 2;
        let o0: u64 = (1u64 << a) - 1;
        let o1: u64 = (((1u64 << (stones - a)) - 1) << a) | (1u64 << 48);
        Board::from_occ(o0 & !o1, o1, 0, turn)
    }

    #[test]
    fn t5c_whole_nets_parity_and_residency() {
        let bytes = build_test_t5c_bytes(64, 32, 32, 16, 777);
        let c = match Tnn5::parse(&bytes).unwrap() {
            Tnn5::TrackC(c) => c,
            _ => unreachable!(),
        };
        assert!(c.resident_nets().is_empty(), "no net resident right after parse (disk tier only)");
        // Parity across the full empties range (every net gets exercised).
        let mut max_diff = 0.0f32;
        for e in (0..=48usize).step_by(3) {
            let b = board_with_empties(e, (e % 2) as u8);
            let fb = c.forward_f32(&b);
            let (ia, da) = c.forward_with_dis(&b);
            let net = c.net_idx(&b);
            let (sa, dsa) = c.with_net(net, |n| c.int_scalar_with(&b, &n.q));
            assert!((ia - sa).abs() < 1e-4 && (da - dsa).abs() <= 2, "T5C empties={e} AVX2 vs scalar: {ia}/{da} vs {sa}/{dsa}");
            max_diff = max_diff.max((fb - ia).abs());
        }
        assert!(max_diff < 0.2, "T5C quant diff too large: {max_diff}");
        // Residency: preload a range, evict outside it, lazy-stream the rest on touch.
        c.evict_outside(20, 30);
        assert!(c.resident_nets().is_empty());
        c.ensure_range(3, 5);
        assert_eq!(c.resident_nets(), vec![3, 4, 5]);
        c.evict_outside(4, 9);
        assert_eq!(c.resident_nets(), vec![4, 5]);
        let b = board_with_empties(40, 0); // net = 40*16/50 = 12
        let _ = c.forward_with_dis(&b);
        assert!(c.resident_nets().contains(&12), "lazy stream-in of net 12 on first touch");
        assert!(c.resident_bytes() > 0);
    }

    fn build_test_t5b2_bytes(width: usize, l1: usize, l2: usize, nets: usize, seed: u32) -> Vec<u8> {
        let pdim = POOL_REGIONS * width;
        let g = nnfeat::GLOBAL_K2;
        let mut out = Vec::new();
        out.extend_from_slice(T5B2_MAGIC);
        for v in [BORDER_D4_TOTAL as u32, width as u32, l1 as u32, l2 as u32, nets as u32, 1, g as u32] {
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
        push(&mut out, &det_f32(nets * l1 * pdim, 1.5, seed + 4));
        push(&mut out, &det_f32(nets * l1, 0.5, seed + 5));
        push(&mut out, &det_f32(nets * l1 * g, 1.2, seed + 6));
        push(&mut out, &det_f32(nets * DELTA_BINS * l1, 1.5, seed + 7));
        push(&mut out, &det_f32(nets * DELTA_BINS * l1, 0.8, seed + 8));
        push(&mut out, &det_f32(nets * l2 * l1, 1.5, seed + 9));
        push(&mut out, &det_f32(nets * l2, 0.5, seed + 10));
        push(&mut out, &det_f32(nets * (l1 + l2), 1.5, seed + 11));
        push(&mut out, &det_f32(nets, 0.4, seed + 12));
        push(&mut out, &det_f32(nets * (l1 + l2), 0.6, seed + 13));
        push(&mut out, &det_f32(nets, 0.3, seed + 14));
        out
    }

    #[test]
    fn t5b2_globals26_match_f32_scalar_avx2() {
        let boards = rand_boards(96);
        let net = match Tnn5::parse(&build_test_t5b2_bytes(32, 64, 32, 15, 909)).unwrap() {
            Tnn5::TrackB(b) => b,
            _ => unreachable!(),
        };
        assert_eq!(net.globals, nnfeat::GLOBAL_K2);
        let mut max_diff = 0.0f32;
        for b in &boards {
            let fb = net.forward_f32(b);
            let (ia, da) = net.forward_with_dis(b);
            let (sa, dsa) = net.forward_int_scalar(b);
            assert!((ia - sa).abs() < 0.25 && (da - dsa).abs() <= 60, "T5B2 AVX2(folded gw) vs scalar mismatch: {ia}/{da} vs {sa}/{dsa}");
            max_diff = max_diff.max((fb - ia).abs());
        }
        assert!(max_diff < 0.2, "T5B2 quant diff too large: {max_diff}");
    }

    fn build_test_t5b3_bytes(width: usize, l1: usize, l2: usize, nets: usize, seed: u32) -> Vec<u8> {
        let pdim = POOL_REGIONS * width;
        let g = nnfeat::GLOBAL_K2;
        let mut out = Vec::new();
        out.extend_from_slice(T5B3_MAGIC);
        for v in [BORDER_D4_TOTAL as u32, width as u32, l1 as u32, l2 as u32, nets as u32, 1, g as u32] {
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
        push(&mut out, &det_f32(nets * l1 * pdim, 1.5, seed + 4));
        push(&mut out, &det_f32(nets * l1, 0.5, seed + 5));
        push(&mut out, &det_f32(nets * l1 * g, 1.2, seed + 6));
        push(&mut out, &det_f32(nets * DELTA_BINS * l1, 1.5, seed + 7));
        push(&mut out, &det_f32(nets * DELTA_BINS * l1, 0.8, seed + 8));
        push(&mut out, &det_f32(nets * l2 * (2 * l1), 1.5, seed + 9));
        push(&mut out, &det_f32(nets * l2, 0.5, seed + 10));
        push(&mut out, &det_f32(nets * 2 * (l1 + l2), 1.5, seed + 11));
        push(&mut out, &det_f32(nets, 0.4, seed + 12));
        push(&mut out, &det_f32(nets * 2 * (l1 + l2), 0.6, seed + 13));
        push(&mut out, &det_f32(nets, 0.3, seed + 14));
        out
    }

    #[test]
    fn t5b3_pair_activations_match_f32_scalar_avx2() {
        let boards = rand_boards(64);
        for (width, l1, l2) in [(32usize, 32usize, 32usize), (64, 32, 32), (32, 64, 32)] {
            let net = match Tnn5::parse(&build_test_t5b3_bytes(width, l1, l2, 15, 31337)).unwrap() {
                Tnn5::TrackB(b) => b,
                _ => unreachable!(),
            };
            assert!(net.pair && net.globals == nnfeat::GLOBAL_K2);
            let mut max_diff = 0.0f32;
            for b in &boards {
                let fb = net.forward_f32(b);
                let (ia, da) = net.forward_with_dis(b);
                let (sa, dsa) = net.forward_int_scalar(b);
                assert!(
                    (ia - sa).abs() < 0.25 && (da - dsa).abs() <= 60,
                    "T5B3 w={width} l1={l1} AVX2 vs scalar mismatch: {ia}/{da} vs {sa}/{dsa}"
                );
                max_diff = max_diff.max((fb - ia).abs());
            }
            assert!(max_diff < 0.2, "T5B3 w={width} l1={l1} quant diff too large: {max_diff}");
        }
    }

    fn build_test_t5b4_bytes(width: usize, l1: usize, l2: usize, nets: usize, seed: u32) -> Vec<u8> {
        let pdim = 2 * POOL_REGIONS * width;
        let g = nnfeat::GLOBAL_K3;
        let mut out = Vec::new();
        out.extend_from_slice(T5B4_MAGIC);
        for v in [BORDER_D4_TOTAL as u32, width as u32, l1 as u32, l2 as u32, nets as u32, 1, g as u32] {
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
        push(&mut out, &det_f32(nets * l1 * pdim, 1.5, seed + 4));
        push(&mut out, &det_f32(nets * l1, 0.5, seed + 5));
        push(&mut out, &det_f32(nets * l1 * g, 1.2, seed + 6));
        push(&mut out, &det_f32(nets * DELTA_BINS * l1, 1.5, seed + 7));
        push(&mut out, &det_f32(nets * DELTA_BINS * l1, 0.8, seed + 8));
        push(&mut out, &det_f32(nets * l2 * (2 * l1), 1.5, seed + 9));
        push(&mut out, &det_f32(nets * l2, 0.5, seed + 10));
        push(&mut out, &det_f32(nets * 2 * (l1 + l2), 1.5, seed + 11));
        push(&mut out, &det_f32(nets, 0.4, seed + 12));
        push(&mut out, &det_f32(nets * 2 * (l1 + l2), 0.6, seed + 13));
        push(&mut out, &det_f32(nets, 0.3, seed + 14));
        out
    }

    #[test]
    fn t5b4_dw_pair_matches_f32_scalar_avx2() {
        let boards = rand_boards(64);
        for (width, l1, l2) in [(32usize, 32usize, 32usize), (32, 64, 32)] {
            let net = match Tnn5::parse(&build_test_t5b4_bytes(width, l1, l2, 15, 424242)).unwrap() {
                Tnn5::TrackB(b) => b,
                _ => unreachable!(),
            };
            assert!(net.pair && net.dw_pair && net.globals == nnfeat::GLOBAL_K3);
            let mut max_diff = 0.0f32;
            for b in &boards {
                let fb = net.forward_f32(b);
                let (ia, da) = net.forward_with_dis(b);
                let (sa, dsa) = net.forward_int_scalar(b);
                assert!(
                    (ia - sa).abs() < 0.25 && (da - dsa).abs() <= 60,
                    "T5B4 w={width} l1={l1} AVX2 vs scalar mismatch: {ia}/{da} vs {sa}/{dsa}"
                );
                max_diff = max_diff.max((fb - ia).abs());
            }
            assert!(max_diff < 0.2, "T5B4 w={width} l1={l1} quant diff too large: {max_diff}");
        }
    }

    /// Lazy incremental 3x3-tuple bench for TrackA (T5A1): absolute-color patterns,
    /// ancestor-XOR dirty mask via one box1 flood, packed [id | swap(id)] LUT.
    /// Verifies bit-exactness vs stateless int path, then times replay + trace search.
    #[test]
    #[ignore]
    fn tnn5_lazy_incr_t5a_bench() {
        use crate::board::{box1, Board};
        use crate::nnfeat;
        use std::hint::black_box;
        use std::time::Instant;

        let net = match Tnn5::parse(&build_test_t5a_bytes(101)).unwrap() {
            Tnn5::TrackA(a) => a,
            _ => unreachable!(),
        };
        let has_simd = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2");
        println!("has_avx2_bmi2={has_simd}");
        let swap = crate::pat3::swap_color_table();
        let tab = crate::pat3::tables();
        // packed2[id] = [lut(id) | lut(swap(id))] contiguous 128 i16
        let mut packed2 = vec![0i16; BORDER_D4_TOTAL * 128];
        for id in 0..BORDER_D4_TOTAL {
            packed2[id * 128..id * 128 + 64].copy_from_slice(&net.lut_i16[id * 64..(id + 1) * 64]);
            let sw = swap[id] as usize;
            packed2[id * 128 + 64..(id + 1) * 128].copy_from_slice(&net.lut_i16[sw * 64..(sw + 1) * 64]);
        }
        // per-square class/dir for single-square extraction
        let mut class_of = [0u8; 49];
        let mut dir_of = [0u8; 49];
        for &(sq, dir) in &tab.edge_sqs {
            class_of[sq as usize] = 1;
            dir_of[sq as usize] = dir;
        }
        for &(sq, dir) in &tab.corner_sqs {
            class_of[sq as usize] = 2;
            dir_of[sq as usize] = dir;
        }
        fn pext_sw(src: u64, mut mask: u64) -> usize {
            let mut r = 0usize;
            let mut bit = 0usize;
            while mask != 0 {
                let lsb = mask.trailing_zeros();
                r |= (((src >> lsb) & 1) as usize) << bit;
                bit += 1;
                mask &= mask - 1;
            }
            r
        }
        fn extract_one(white: u64, black: u64, sq: usize, class_of: &[u8; 49], dir_of: &[u8; 49], tab: &crate::pat3::BorderD4Tables, bmi2: bool) -> u16 {
            let mask = tab.mask3[sq];
            #[target_feature(enable = "bmi2")]
            unsafe fn pext_bmi2(src: u64, mask: u64) -> usize {
                std::arch::x86_64::_pext_u64(src, mask) as usize
            }
            let (u, e) = if bmi2 {
                unsafe { (pext_bmi2(white, mask), pext_bmi2(black, mask)) }
            } else {
                (pext_sw(white, mask), pext_sw(black, mask))
            };
            match class_of[sq] {
                0 => tab.d4_interior_remap[tab.pext_pow3_int[u] as usize + 2 * tab.pext_pow3_int[e] as usize],
                1 => {
                    let pt = &tab.edge_pext_pow3[dir_of[sq] as usize];
                    tab.edge_canon_map[pt[u] as usize + 2 * pt[e] as usize]
                }
                _ => {
                    let pt = &tab.corner_pext_pow3[dir_of[sq] as usize];
                    tab.corner_canon_map[pt[u] as usize + 2 * pt[e] as usize]
                }
            }
        }
        // Head math copied from forward_int_scalar (acc half includes lut_b_i32).
        fn head_a(net: &Tnn5A, acc_half: &[i32; 64], b: &Board) -> (f32, i32) {
            let (db_us, _, gi) = nnfeat::global_features_int(b);
            let empties = b.empty().count_ones() as usize;
            let neti = (empties * net.nets / 50).min(net.nets - 1);
            let drow = &net.dtab_i32[db_us * 64..(db_us + 1) * 64];
            let sh_x = net.sh_lut - 10;
            let half_x = if sh_x > 0 { 1i32 << (sh_x - 1) } else { 0 };
            let mut x_i16 = [0i16; 64];
            for c in 0..64 {
                x_i16[c] = ((acc_half[c] + drow[c] + half_x) >> sh_x).clamp(0, 1024) as i16;
            }
            let mut h1_i16 = [0i16; 16];
            let sh_hc = net.sh_w1;
            let half1 = 1i32 << (sh_hc - 1);
            let fg_off = (neti * DELTA_BINS + db_us) * 16;
            for j in 0..16 {
                let r = neti * 16 + j;
                let row = &net.l1_w_i16[r * 64..(r + 1) * 64];
                let mut s = net.l1_b_i32[r];
                for k in 0..64 {
                    s += x_i16[k] as i32 * row[k] as i32;
                }
                let grow = &net.l1_gw_i32[r * GLOBAL_K..(r + 1) * GLOBAL_K];
                for k in 0..GLOBAL_K {
                    s += grow[k] * gi[k];
                }
                let hc = ((s + half1) >> sh_hc).clamp(0, 1024);
                let fx = ((hc << 8) + hc * net.film_g_i32[fg_off + j] + net.film_b_i32[fg_off + j] + 128) >> 8;
                h1_i16[j] = fx.clamp(-32766, 32766) as i16;
            }
            let orow = &net.out_w_i16[neti * 16..(neti + 1) * 16];
            let mut os = net.out_b_i32[neti];
            for j in 0..16 {
                os += orow[j] as i32 * h1_i16[j] as i32;
            }
            let drow2 = &net.dis_w_i16[neti * 16..(neti + 1) * 16];
            let mut ds = net.dis_b_i32[neti];
            if net.has_dis {
                for j in 0..16 {
                    ds += drow2[j] as i32 * h1_i16[j] as i32;
                }
            }
            let dis_cp = if net.has_dis {
                let sh = 10 + net.sh_out;
                let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
                ((prod >> sh) as i32).clamp(0, 30000)
            } else {
                0
            };
            (os as f32 * net.inv_out_scale, dis_cp)
        }

        // AVX2 head mirroring forward_avx2_kernel's post-accumulator math (acc includes lut_b_i32).
        #[target_feature(enable = "avx2")]
        unsafe fn head_a_avx2(net: &Tnn5A, acc_half: &[i32; 64], b: &Board) -> (f32, i32) {
            use std::arch::x86_64::*;
            let (db_us, _, gi) = nnfeat::global_features_int(b);
            let empties = b.empty().count_ones() as usize;
            let neti = (empties * net.nets / 50).min(net.nets - 1);
            let z = _mm256_setzero_si256();
            let top1024 = _mm256_set1_epi32(1024);
            let sh_x = net.sh_lut as i32 - 10;
            let sh_xv = _mm256_set1_epi32(sh_x);
            let half_x = _mm256_set1_epi32(if sh_x > 0 { 1i32 << (sh_x - 1) } else { 0 });
            let dp = net.dtab_i32.0.as_ptr().add(db_us * 64) as *const __m256i;
            let ap = acc_half.as_ptr() as *const __m256i;
            let cvt_x = |acc_v: __m256i, d_ptr: *const __m256i| -> __m256i {
                let s = _mm256_add_epi32(_mm256_add_epi32(acc_v, _mm256_loadu_si256(d_ptr)), half_x);
                _mm256_min_epi32(_mm256_max_epi32(_mm256_srav_epi32(s, sh_xv), z), top1024)
            };
            let x0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(
                cvt_x(_mm256_loadu_si256(ap), dp),
                cvt_x(_mm256_loadu_si256(ap.add(1)), dp.add(1)),
            ));
            let x1 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(
                cvt_x(_mm256_loadu_si256(ap.add(2)), dp.add(2)),
                cvt_x(_mm256_loadu_si256(ap.add(3)), dp.add(3)),
            ));
            let x2 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(
                cvt_x(_mm256_loadu_si256(ap.add(4)), dp.add(4)),
                cvt_x(_mm256_loadu_si256(ap.add(5)), dp.add(5)),
            ));
            let x3 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(
                cvt_x(_mm256_loadu_si256(ap.add(6)), dp.add(6)),
                cvt_x(_mm256_loadu_si256(ap.add(7)), dp.add(7)),
            ));
            let wp = net.l1_w_i16.0.as_ptr().add(neti * 16 * 64) as *const __m256i;
            let l1bp = net.l1_b_i32.0.as_ptr().add(neti * 16);
            let l1gp = net.l1_gw_i32.0.as_ptr().add(neti * 16 * GLOBAL_K);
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
                    tmp[j] += *gr * gi[0] + *gr.add(1) * gi[1] + *gr.add(2) * gi[2] + *gr.add(3) * gi[3] + *gr.add(4) * gi[4] + *gr.add(5) * gi[5];
                }
                _mm_storeu_si128(hc_arr.as_mut_ptr().add(o4) as *mut __m128i, _mm_loadu_si128(tmp.as_ptr() as *const __m128i));
            }
            let sh_hc = net.sh_w1 as i32;
            let sh1v = _mm256_set1_epi32(sh_hc);
            let half1 = _mm256_set1_epi32(1i32 << (sh_hc - 1));
            let fg_off = (neti * DELTA_BINS + db_us) * 16;
            let fgp = net.film_g_i32.0.as_ptr().add(fg_off) as *const __m256i;
            let fbp = net.film_b_i32.0.as_ptr().add(fg_off) as *const __m256i;
            let rnd128 = _mm256_set1_epi32(128);
            let lo_cap = _mm256_set1_epi32(-32766);
            let hi_cap = _mm256_set1_epi32(32766);
            let film_chunk = |v_in: __m256i, fg: __m256i, fb: __m256i| -> __m256i {
                let hc = _mm256_min_epi32(_mm256_max_epi32(_mm256_srav_epi32(_mm256_add_epi32(v_in, half1), sh1v), z), top1024);
                let shifted = _mm256_slli_epi32::<8>(hc);
                let prod = _mm256_mullo_epi32(hc, fg);
                let fx = _mm256_srai_epi32::<8>(_mm256_add_epi32(_mm256_add_epi32(shifted, prod), _mm256_add_epi32(fb, rnd128)));
                _mm256_min_epi32(_mm256_max_epi32(fx, lo_cap), hi_cap)
            };
            let f_lo = film_chunk(_mm256_loadu_si256(hc_arr.as_ptr() as *const __m256i), _mm256_loadu_si256(fgp), _mm256_loadu_si256(fbp));
            let f_hi = film_chunk(_mm256_loadu_si256(hc_arr.as_ptr().add(8) as *const __m256i), _mm256_loadu_si256(fgp.add(1)), _mm256_loadu_si256(fbp.add(1)));
            let h1_i16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(f_lo, f_hi));
            let op = net.out_w_i16.0.as_ptr().add(neti * 16) as *const __m256i;
            let od = _mm256_madd_epi16(h1_i16, _mm256_loadu_si256(op));
            let o128 = _mm_add_epi32(_mm256_castsi256_si128(od), _mm256_extracti128_si256::<1>(od));
            let o64 = _mm_add_epi32(o128, _mm_shuffle_epi32::<0x4E>(o128));
            let o32 = _mm_add_epi32(o64, _mm_shuffle_epi32::<0xB1>(o64));
            let os = _mm_cvtsi128_si32(o32) + *net.out_b_i32.0.get_unchecked(neti);
            let dis_cp = if net.has_dis {
                let dp2 = net.dis_w_i16.0.as_ptr().add(neti * 16) as *const __m256i;
                let dd = _mm256_madd_epi16(h1_i16, _mm256_loadu_si256(dp2));
                let d128 = _mm_add_epi32(_mm256_castsi256_si128(dd), _mm256_extracti128_si256::<1>(dd));
                let d64 = _mm_add_epi32(d128, _mm_shuffle_epi32::<0x4E>(d128));
                let d32 = _mm_add_epi32(d64, _mm_shuffle_epi32::<0xB1>(d64));
                let ds = _mm_cvtsi128_si32(d32) + *net.dis_b_i32.0.get_unchecked(neti);
                let sh = 10 + net.sh_out;
                let prod = ds.max(0) as i64 * 400 + (1i64 << (sh - 1));
                ((prod >> sh) as i32).clamp(0, 30000)
            } else {
                0
            };
            (os as f32 * net.inv_out_scale, dis_cp)
        }

        #[derive(Clone, Copy)]
        struct St {
            ids: [u16; 49],
            acc2: [i32; 128],
            acc1: [i32; 64],
            occ0: u64,
            occ1: u64,
            computed: bool,
        }
        fn full_build(st: &mut St, b: &Board, net: &Tnn5A, packed2: &[i16]) {
            crate::pat3::extract_49_absolute(b.occ[1], b.occ[0], &mut st.ids);
            for c in 0..64 {
                st.acc2[c] = net.lut_b_i32[c];
                st.acc2[64 + c] = net.lut_b_i32[c];
                st.acc1[c] = net.lut_b_i32[c];
            }
            for &id in &st.ids {
                let id = id as usize;
                for c in 0..64 {
                    st.acc2[c] += packed2[id * 128 + c] as i32;
                    st.acc2[64 + c] += packed2[id * 128 + 64 + c] as i32;
                    st.acc1[c] += net.lut_i16[id * 64 + c] as i32;
                }
            }
            st.occ0 = b.occ[0];
            st.occ1 = b.occ[1];
            st.computed = true;
        }
        // Returns (extract_ns, patch_ns) accumulated into acc counters (ns).
        #[target_feature(enable = "avx2")]
        unsafe fn patch128_avx2(acc: &mut [i32; 128], packed: &[i16], nid: usize, oid: usize) {
            use std::arch::x86_64::*;
            let np = packed.as_ptr().add(nid * 128);
            let op = packed.as_ptr().add(oid * 128);
            for chunk in 0..8usize {
                let nv = _mm256_loadu_si256(np.add(chunk * 16) as *const __m256i);
                let ov = _mm256_loadu_si256(op.add(chunk * 16) as *const __m256i);
                let nlo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(nv));
                let nhi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(nv));
                let olo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(ov));
                let ohi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(ov));
                let ap = acc.as_mut_ptr().add(chunk * 16);
                let alo = _mm256_loadu_si256(ap as *const __m256i);
                let ahi = _mm256_loadu_si256((ap as *const __m256i).add(1));
                _mm256_storeu_si256(ap as *mut __m256i, _mm256_add_epi32(alo, _mm256_sub_epi32(nlo, olo)));
                _mm256_storeu_si256((ap as *mut __m256i).add(1), _mm256_add_epi32(ahi, _mm256_sub_epi32(nhi, ohi)));
            }
        }

        #[target_feature(enable = "avx2")]
        unsafe fn patch64_avx2(acc: &mut [i32; 64], packed: &[i16], nid: usize, oid: usize) {
            use std::arch::x86_64::*;
            let np = packed.as_ptr().add(nid * 64);
            let op = packed.as_ptr().add(oid * 64);
            for chunk in 0..4usize {
                let nv = _mm256_loadu_si256(np.add(chunk * 16) as *const __m256i);
                let ov = _mm256_loadu_si256(op.add(chunk * 16) as *const __m256i);
                let nlo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(nv));
                let nhi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(nv));
                let olo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(ov));
                let ohi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(ov));
                let ap = acc.as_mut_ptr().add(chunk * 16);
                let alo = _mm256_loadu_si256(ap as *const __m256i);
                let ahi = _mm256_loadu_si256((ap as *const __m256i).add(1));
                _mm256_storeu_si256(ap as *mut __m256i, _mm256_add_epi32(alo, _mm256_sub_epi32(nlo, olo)));
                _mm256_storeu_si256((ap as *mut __m256i).add(1), _mm256_add_epi32(ahi, _mm256_sub_epi32(nhi, ohi)));
            }
        }

        fn patch(st: &mut St, b: &Board, net: &Tnn5A, packed2: &[i16], class_of: &[u8; 49], dir_of: &[u8; 49], tab: &crate::pat3::BorderD4Tables, max_dirty: usize, wide: bool, acc: &mut (u128, u128), simd: bool) {
            let changed = (st.occ0 ^ b.occ[0]) | (st.occ1 ^ b.occ[1]);
            let dirty = box1(changed);
            if !st.computed || dirty.count_ones() as usize > max_dirty {
                full_build(st, b, net, packed2);
                return;
            }
            let t0 = Instant::now();
            let mut news = [(0usize, 0u16); 49];
            let mut nn = 0usize;
            let mut bb = dirty;
            while bb != 0 {
                let sq = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                let nid = extract_one(b.occ[1], b.occ[0], sq, class_of, dir_of, tab, simd);
                if nid != st.ids[sq] {
                    news[nn] = (sq, nid);
                    nn += 1;
                }
            }
            let t1 = Instant::now();
            for &(sq, nid) in &news[..nn] {
                let oid = st.ids[sq] as usize;
                let nid = nid as usize;
                if simd {
                    unsafe {
                        if wide {
                            patch128_avx2(&mut st.acc2, packed2, nid, oid);
                        } else {
                            patch64_avx2(&mut st.acc1, &net.lut_i16, nid, oid);
                        }
                    }
                } else if wide {
                    for c in 0..128 {
                        st.acc2[c] += packed2[nid * 128 + c] as i32 - packed2[oid * 128 + c] as i32;
                    }
                } else {
                    for c in 0..64 {
                        st.acc1[c] += net.lut_i16[nid * 64 + c] as i32 - net.lut_i16[oid * 64 + c] as i32;
                    }
                }
                st.ids[sq] = nid as u16;
            }
            let t2 = Instant::now();
            acc.0 += t1.duration_since(t0).as_nanos();
            acc.1 += t2.duration_since(t1).as_nanos();
            st.occ0 = b.occ[0];
            st.occ1 = b.occ[1];
        }
        fn half2_of(st: &St, b: &Board) -> [i32; 64] {
            // turn 0 (black to move) -> swap half; turn 1 (white) -> absolute half
            let mut h = [0i32; 64];
            if b.turn == 0 {
                h.copy_from_slice(&st.acc2[64..128]);
            } else {
                h.copy_from_slice(&st.acc2[..64]);
            }
            h
        }

        // ---- generate real-game replays (random legal playouts)
        let mut rng: u64 = 0x1234_5678_9abc_def0;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut games: Vec<Vec<Board>> = Vec::new();
        let mut kinds: Vec<Vec<bool>> = Vec::new(); // true = clone
        let mut clone_dirty = 0u64;
        let mut clone_n = 0u64;
        let mut jump_dirty = 0u64;
        let mut jump_n = 0u64;
        let mut clone_changed = 0u64;
        let mut jump_changed = 0u64;
        for _ in 0..40 {
            let mut b = Board::start();
            let mut boards = Vec::new();
            let mut ks = Vec::new();
            loop {
                let ms = b.legal_moves();
                let n = ms.len();
                if n == 0 {
                    break;
                }
                let m = ms.iter().nth((next() as usize) % n).unwrap();
                if m.is_pass() {
                    break;
                }
                let prev = b;
                b = b.make(m);
                let ch = (prev.occ[0] ^ b.occ[0]) | (prev.occ[1] ^ b.occ[1]);
                let dy = box1(ch).count_ones() as u64;
                if m.is_clone() {
                    clone_changed += ch.count_ones() as u64;
                    clone_dirty += dy;
                    clone_n += 1;
                } else {
                    jump_changed += ch.count_ones() as u64;
                    jump_dirty += dy;
                    jump_n += 1;
                }
                boards.push(b);
                ks.push(m.is_clone());
                if boards.len() >= 200 {
                    break;
                }
            }
            games.push(boards);
            kinds.push(ks);
        }
        let flat: Vec<Board> = games.iter().flatten().copied().collect();
        println!(
            "popcount: clones n={clone_n} changed={:.2} dirty={:.2} | jumps n={jump_n} changed={:.2} dirty={:.2}",
            clone_changed as f64 / clone_n.max(1) as f64,
            clone_dirty as f64 / clone_n.max(1) as f64,
            jump_changed as f64 / jump_n.max(1) as f64,
            jump_dirty as f64 / jump_n.max(1) as f64,
        );

        // ---- parity: incremental 2x64 vs stateless int path, every ply games 0..3 + skip-3 lazy
        {
            let mut st = St { ids: [0; 49], acc2: [0; 128], acc1: [0; 64], occ0: 0, occ1: 0, computed: false };
            for (gi, boards) in games.iter().enumerate().take(3) {
                st.computed = false;
                for (pi, b) in boards.iter().enumerate() {
                    let mut acc = (0u128, 0u128);
                    patch(&mut st, b, &net, &packed2, &class_of, &dir_of, tab, 49, true, &mut acc, has_simd);
                    let h = half2_of(&st, b);
                    let (ia, da) = head_a(&net, &h, b);
                    let (sa, dsa) = net.forward_int_scalar(b);
                    assert_eq!(ia.to_bits(), sa.to_bits(), "parity game {gi} ply {pi}: {ia} vs {sa}");
                    assert_eq!(da, dsa, "parity dis game {gi} ply {pi}");
                    if has_simd {
                        let (ea, da2) = unsafe { head_a_avx2(&net, &h, b) };
                        assert_eq!(ea.to_bits(), sa.to_bits(), "AVX2 head parity game {gi} ply {pi}");
                        assert_eq!(da2, dsa, "AVX2 head dis parity game {gi} ply {pi}");
                    }
                    let _ = black_box(acc);
                }
            }
            // lazy skip-3: evaluate every 3rd ply, patch spans 3 moves in one shot
            let mut st3 = St { ids: [0; 49], acc2: [0; 128], acc1: [0; 64], occ0: 0, occ1: 0, computed: false };
            for boards in games.iter().take(3) {
                st3.computed = false;
                for (pi, b) in boards.iter().enumerate() {
                    if pi % 3 != 2 && pi + 1 != boards.len() {
                        continue;
                    }
                    let mut acc = (0u128, 0u128);
                    patch(&mut st3, b, &net, &packed2, &class_of, &dir_of, tab, 49, true, &mut acc, has_simd);
                    let h = half2_of(&st3, b);
                    let (ia, da) = head_a(&net, &h, b);
                    let (sa, dsa) = net.forward_int_scalar(b);
                    assert_eq!(ia.to_bits(), sa.to_bits(), "skip3 parity ply {pi}");
                    assert_eq!(da, dsa);
                    let _ = black_box(acc);
                }
            }
            println!("parity: 2x64 incremental == stateless int (games 0..3 every ply + skip-3 lazy) PASS");
        }

        // ---- timing: stateless vs incremental variants
        let reps = 3;
        let t0 = Instant::now();
        let mut chk = 0i64;
        for _ in 0..reps {
            for b in &flat {
                let (e, d) = net.forward_with_dis(b);
                chk += e.to_bits() as i64 + d as i64;
            }
        }
        let stateless_ns = t0.elapsed().as_nanos() as f64 / (flat.len() * reps) as f64;
        println!("stateless T5A1: {:.1} ns/eval (chk {chk})", stateless_ns);

        for wide in [true, false] {
            for &max_dirty in &[12usize, 18, 24, 30, 49] {
                let mut st = St { ids: [0; 49], acc2: [0; 128], acc1: [0; 64], occ0: 0, occ1: 0, computed: false };
                let t0 = Instant::now();
                let mut acc_t = (0u128, 0u128);
                let mut chk2 = 0i64;
                for _ in 0..2 {
                    for boards in &games {
                        st.computed = false;
                        for b in boards {
                            patch(&mut st, b, &net, &packed2, &class_of, &dir_of, tab, max_dirty, wide, &mut acc_t, has_simd);
                            let h = if wide { half2_of(&st, b) } else { st.acc1 };
                            let (e, d) = if has_simd {
                                unsafe { head_a_avx2(&net, &h, b) }
                            } else {
                                head_a(&net, &h, b)
                            };
                            chk2 += e.to_bits() as i64 + d as i64;
                        }
                    }
                }
                let total = t0.elapsed().as_nanos() as f64;
                let n = (flat.len() * 2) as f64;
                println!(
                    "incr {} max_dirty={max_dirty}: {:.1} ns/eval (chk {chk2}) extract={:.1}ns patch={:.1}ns head~{:.1}ns",
                    if wide { "2x64" } else { "1x64" },
                    total / n,
                    acc_t.0 as f64 / n,
                    acc_t.1 as f64 / n,
                    total / n - (acc_t.0 + acc_t.1) as f64 / n,
                );
                let _ = black_box(chk2);
            }
        }

        // ---- real alpha-beta trace: record stateless evals, replay incrementally (prev-eval ancestor, conservative)
        {
            use crate::search::{SearchLimits, Searcher};
            let path = std::env::temp_dir().join("t5a_dummy_bench.tnn");
            std::fs::write(&path, build_test_t5a_bytes(101)).unwrap();
            let nn = crate::nnue::Nnue::load(path.to_str().unwrap()).unwrap();
            let mut searcher = Searcher::with_tt_bits_unconfigured(20);
            searcher.set_nnue(Some(&nn));
            searcher.set_tuple(None);
            let suite: Vec<Board> = games.iter().take(6).map(|g| g[g.len().min(31)]).collect();
            crate::search::set_eval_trace(true);
            let mut nodes = 0u64;
            let tt0 = Instant::now();
            for b in &suite {
                let r = searcher.search(b, &SearchLimits { time: None, max_nodes: None, max_depth: 8 });
                nodes += r.nodes;
            }
            let search_ns = tt0.elapsed().as_nanos() as f64;
            let trace = crate::search::take_eval_trace();
            crate::search::set_eval_trace(false);
            println!("trace: {} evals recorded, search nodes={nodes} in {:.2}s ({:.3} Mnps stateless incl. trace overhead)", trace.len(), search_ns / 1e9, nodes as f64 / search_ns * 1e3);
            // stateless replay timing on recorded boards
            let t1 = Instant::now();
            let mut c1 = 0i64;
            for _ in 0..2 {
                for &(o0, o1, turn, _, _, _) in &trace {
                    let b = Board::from_occ(o0, o1, 0, turn);
                    let (e, d) = net.forward_with_dis(&b);
                    c1 += e.to_bits() as i64 + d as i64;
                }
            }
            let stateless_replay_ns = t1.elapsed().as_nanos() as f64;
            // incremental replay via production eval_incr_into with ply-stack ancestors
            // (nearest computed ancestor on the DFS path, truncated on backtrack).
            let mut stack: Vec<Option<T5aIncrState>> = vec![None; 256];
            let t2 = Instant::now();
            let mut mismatches = 0u32;
            for rep in 0..2 {
                for s in stack.iter_mut() {
                    *s = None;
                }
                for &(o0, o1, turn, ply, ev, dis) in &trace {
                    let b = Board::from_occ(o0, o1, 0, turn);
                    let (e, d) = net.eval_incr_into(&mut stack, ply as usize, &b);
                    let cp = (400.0 * e).round().clamp(-30000.0, 30000.0) as i32;
                    if rep == 0 && (cp != ev || d != dis) {
                        mismatches += 1;
                    }
                }
            }
            let incr_replay_ns = t2.elapsed().as_nanos() as f64;
            println!(
                "trace replay (ply-stack ancestors, prod eval_incr_into): stateless {:.1} ns/eval | incr2x64 {:.1} ns/eval | parity mismatches {mismatches}/{} | eval-time ratio {:.2}x",
                stateless_replay_ns / (trace.len() * 2) as f64,
                incr_replay_ns / (trace.len() * 2) as f64,
                trace.len(),
                stateless_replay_ns / incr_replay_ns,
            );
            let _ = black_box(c1);

            // Search-integrated A/B: identical positions/depth, fut_sn OFF both sides,
            // fresh Searcher per pass, interleaved order (off,on,on,off) vs thermals.
            crate::search::set_fut_sn(false);
            let mk = || {
                let mut s = Searcher::with_tt_bits_unconfigured(20);
                s.set_nnue(Some(&nn));
                s.set_tuple(None);
                s
            };
            let run_suite = |s: &mut Searcher| -> (u64, Vec<i32>, f64) {
                let t = Instant::now();
                let mut nn_ = 0u64;
                let mut scores = Vec::new();
                for b in &suite {
                    let r = s.search(b, &SearchLimits { time: None, max_nodes: None, max_depth: 8 });
                    nn_ += r.nodes;
                    scores.push(r.score);
                }
                (nn_, scores, t.elapsed().as_secs_f64())
            };
            std::env::remove_var("TI_T5A_INCR");
            let (n0, s0, t_off1) = run_suite(&mut mk());
            std::env::set_var("TI_T5A_INCR", "1");
            let (n1, s1, t_on1) = run_suite(&mut mk());
            let (n1b, s1b, t_on2) = run_suite(&mut mk());
            std::env::remove_var("TI_T5A_INCR");
            let (n0b, s0b, t_off2) = run_suite(&mut mk());
            crate::search::set_fut_sn(true);
            assert_eq!(n0, n1, "node counts differ stateless vs incr");
            assert_eq!(s0, s1, "scores differ stateless vs incr");
            assert_eq!(n0b, n1b, "node counts differ (rep2)");
            assert_eq!(s0b, s1b, "scores differ (rep2)");
            assert_eq!(n0, n0b);
            let ts = (t_off1 + t_off2) / 2.0;
            let ti = (t_on1 + t_on2) / 2.0;
            println!(
                "search A/B depth8 fut_sn=OFF: stateless {n0} nodes {ts:.3}s ({:.3} Mnps) | incr2x64-integrated {n1} nodes {ti:.3}s ({:.3} Mnps) | identical nodes+scores, speedup {:.2}x",
                n0 as f64 / ts / 1e6,
                n1 as f64 / ti / 1e6,
                ts / ti,
            );
        }
        println!("LAYOUT: 1x64 LUT {:.1} KB, per-ply acc {}B; 2x64 packed LUT {:.1} KB, per-ply acc {}B (+ids {}B)", 3321.0 * 64.0 * 2.0 / 1024.0, 128, 3321.0 * 128.0 * 2.0 / 1024.0, 256, 98);
    }

    #[test]
    #[ignore]
    fn tnn5_eval_profile_bench() {
        use crate::board::Board;
        use crate::search::{SearchLimits, Searcher};
        use std::time::Instant;

        // TSC calibration (cycles per ns over a 100ms sleep)
        let cyc_per_ns = {
            let t0 = Instant::now();
            let c0 = crate::search::prof_ticks();
            std::thread::sleep(std::time::Duration::from_millis(100));
            let c1 = crate::search::prof_ticks();
            (c1 - c0) as f64 / t0.elapsed().as_nanos() as f64
        };
        println!("tsc cycles/ns = {cyc_per_ns:.3}");

        let net_a = match Tnn5::parse(&build_test_t5a_bytes(101)).unwrap() {
            Tnn5::TrackA(a) => a,
            _ => unreachable!(),
        };
        let path = std::env::temp_dir().join("t5a_dummy_prof.tnn");
        std::fs::write(&path, build_test_t5a_bytes(101)).unwrap();
        let nn = crate::nnue::Nnue::load(path.to_str().unwrap()).unwrap();

        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut suite: Vec<Board> = Vec::new();
        let mut flat: Vec<Board> = Vec::new();
        for _ in 0..10 {
            let mut b = Board::start();
            for ply in 0..200 {
                let ms = b.legal_moves();
                if ms.len() == 0 {
                    break;
                }
                let m = ms.iter().nth((next() as usize) % ms.len()).unwrap();
                if m.is_pass() {
                    break;
                }
                b = b.make(m);
                flat.push(b);
                if ply == 29 && suite.len() < 6 {
                    suite.push(b);
                }
            }
        }
        for pf in [0usize, 4] {
            let t = Instant::now();
            let mut s = 0i64;
            for _ in 0..3 {
                for b in &flat {
                    let (e, d) = unsafe {
                        if pf == 0 {
                            net_a.forward_avx2_kernel::<0>(b)
                        } else {
                            net_a.forward_avx2_kernel::<4>(b)
                        }
                    };
                    s += e.to_bits() as i64 + d as i64;
                }
            }
            println!(
                "hot replay PF={pf}: {:.1} ns/eval chk={s}",
                t.elapsed().as_nanos() as f64 / (flat.len() * 3) as f64
            );
        }

        for fut in [false, true] {
            crate::search::set_fut_sn(fut);
            crate::search::set_eval_profile(true);
            let mut searcher = Searcher::with_tt_bits_unconfigured(20);
            searcher.set_nnue(Some(&nn));
            searcher.set_tuple(None);
            let t = Instant::now();
            let mut nodes = 0u64;
            for b in &suite {
                let r = searcher.search(b, &SearchLimits { time: None, max_nodes: None, max_depth: 8 });
                nodes += r.nodes;
            }
            let elapsed = t.elapsed().as_secs_f64();
            let prof = crate::search::prof_take();
            crate::search::set_eval_profile(false);
            let w = searcher.work_stats();
            let be = w.big_evals.max(1);
            let leaf = w.ec_lookups.max(1);
            let ns = |cyc: u64, per: u64| (cyc as f64 / cyc_per_ns) / per.max(1) as f64;
            println!(
                "fut_sn={fut}: nodes={nodes} elapsed={elapsed:.3}s Mnps={:.3} big_evals={} hand={} sn_bounds={} ec_lookups={} ec_hits={}",
                nodes as f64 / elapsed / 1e6,
                w.big_evals,
                w.hand_evals,
                w.sn_bounds,
                w.ec_lookups,
                w.ec_hits,
            );
            println!(
                "  ns/big-eval: ec_get={:.1} extract={:.1} globals={:.1} acc={:.1} head={:.1} sn_parent+hand={:.1} sn_child={:.1} ec_put={:.1}",
                ns(prof[0], leaf),
                ns(prof[1], be),
                ns(prof[2], be),
                ns(prof[3], be),
                ns(prof[4], be),
                ns(prof[5], w.sn_bounds.max(1)),
                ns(prof[6], w.sn_bounds.max(1)),
                ns(prof[7], leaf),
            );
            let leaf_cyc = prof[1] as f64 + prof[2] as f64 + prof[3] as f64 + prof[4] as f64
                + (prof[0] as f64 + prof[7] as f64) * (be as f64 / leaf as f64);
            let leaf_ns = leaf_cyc / cyc_per_ns / be as f64;
            let per_node_ns = elapsed * 1e9 / nodes as f64;
            println!(
                "  leaf_eval total {leaf_ns:.1} ns/big-eval = {:.1}% of {per_node_ns:.0} ns/node",
                100.0 * leaf_ns / per_node_ns
            );
        }
        crate::search::set_fut_sn(true);
    }

    #[test]
    #[ignore]
    fn tnn5_ecache_sweep_bench() {
        use crate::board::Board;
        use crate::search::{SearchLimits, Searcher};
        use std::time::Instant;

        let path = std::env::temp_dir().join("t5a_dummy_prof.tnn");
        std::fs::write(&path, build_test_t5a_bytes(101)).unwrap();
        let nn = crate::nnue::Nnue::load(path.to_str().unwrap()).unwrap();

        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut suite: Vec<Board> = Vec::new();
        for _ in 0..10 {
            let mut b = Board::start();
            for ply in 0..200 {
                let ms = b.legal_moves();
                if ms.len() == 0 {
                    break;
                }
                let m = ms.iter().nth((next() as usize) % ms.len()).unwrap();
                if m.is_pass() {
                    break;
                }
                b = b.make(m);
                if ply == 29 && suite.len() < 6 {
                    suite.push(b);
                }
            }
        }

        crate::search::set_fut_sn(false);
        let mut expect_nodes: Option<u64> = None;
        for bits in [22usize, 17, 15, 13, 10, 22] {
            crate::search::set_ecache_bits(bits);
            let mut searcher = Searcher::with_tt_bits_unconfigured(20);
            searcher.set_nnue(Some(&nn));
            searcher.set_tuple(None);
            let t = Instant::now();
            let mut nodes = 0u64;
            for b in &suite {
                let r = searcher.search(b, &SearchLimits { time: None, max_nodes: None, max_depth: 8 });
                nodes += r.nodes;
            }
            let elapsed = t.elapsed().as_secs_f64();
            let w = searcher.work_stats();
            match expect_nodes {
                None => expect_nodes = Some(nodes),
                Some(e) => assert_eq!(nodes, e, "ecache bits must not change search: {bits} vs 22"),
            }
            println!(
                "ecache_bits={bits}: nodes={nodes} elapsed={elapsed:.3}s Mnps={:.3} ec_hit={:.2}% big_evals={}",
                nodes as f64 / elapsed / 1e6,
                100.0 * w.ec_hits as f64 / w.ec_lookups.max(1) as f64,
                w.big_evals,
            );
        }
        crate::search::set_ecache_bits(22);
        crate::search::set_fut_sn(true);
    }

    #[test]
    #[ignore]
    fn tnn5_extract_ab_bench() {
        use crate::board::Board;
        use std::time::Instant;

        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut flat: Vec<Board> = Vec::new();
        for _ in 0..10 {
            let mut b = Board::start();
            for _ply in 0..200 {
                let ms = b.legal_moves();
                if ms.len() == 0 {
                    break;
                }
                let m = ms.iter().nth((next() as usize) % ms.len()).unwrap();
                if m.is_pass() {
                    break;
                }
                b = b.make(m);
                flat.push(b);
            }
        }
        println!("extract A/B boards={}", flat.len());

        // Correctness: all three variants must agree on every board.
        let mut chk = 0u64;
        let mut o_two = [0u16; 49];
        let mut o_single = [0u16; 49];
        let mut o_scalar = [0u16; 49];
        for b in &flat {
            unsafe {
                crate::pat3::extract_49_border_d4_bmi2(b.me(), b.opp(), &mut o_two);
                crate::pat3::extract_49_border_d4_bmi2_single(b.me(), b.opp(), &mut o_single);
            }
            crate::pat3::extract_49_border_d4_scalar(b.me(), b.opp(), &mut o_scalar);
            assert_eq!(o_two, o_single, "two-phase vs single mismatch");
            assert_eq!(o_two, o_scalar, "two-phase vs scalar mismatch");
            chk += o_two.iter().map(|&v| v as u64).sum::<u64>();
        }
        println!("extract variants identical on all boards, chk={chk}");

        let reps = 20usize;
        let mut times_two: Vec<f64> = Vec::new();
        let mut times_single: Vec<f64> = Vec::new();
        let mut times_scalar: Vec<f64> = Vec::new();
        let mut sink = 0u64;
        for round in 0..9 {
            // Alternate order per round to cancel thermal drift (interleaved A/B).
            let order: [u8; 3] = if round % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] };
            for v in order {
                let t = Instant::now();
                for _ in 0..reps {
                    for b in &flat {
                        match v {
                            0 => unsafe {
                                crate::pat3::extract_49_border_d4_bmi2(b.me(), b.opp(), &mut o_two)
                            },
                            1 => unsafe {
                                crate::pat3::extract_49_border_d4_bmi2_single(
                                    b.me(), b.opp(), &mut o_single,
                                )
                            },
                            _ => crate::pat3::extract_49_border_d4_scalar(b.me(), b.opp(), &mut o_scalar),
                        }
                    }
                }
                let ns = t.elapsed().as_nanos() as f64 / (flat.len() * reps) as f64;
                let out = match v {
                    0 => &o_two,
                    1 => &o_single,
                    _ => &o_scalar,
                };
                sink += std::hint::black_box(out[0]) as u64;
                match v {
                    0 => times_two.push(ns),
                    1 => times_single.push(ns),
                    _ => times_scalar.push(ns),
                }
            }
        }
        let med = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let (m_two, m_single, m_scalar) = (med(times_two), med(times_single), med(times_scalar));
        println!("extract two-phase : {m_two:.1} ns/eval (median of 9 interleaved)");
        println!("extract single    : {m_single:.1} ns/eval");
        println!("extract scalarSWAR: {m_scalar:.1} ns/eval");
        println!(
            "single vs two-phase: {:+.1}%",
            100.0 * (m_single - m_two) / m_two
        );
        std::hint::black_box(sink);

        // Globals stage record: int (6) vs int28 (26) vs int30 (30, +dest counts).
        let mut g_int: Vec<f64> = Vec::new();
        let mut g_28: Vec<f64> = Vec::new();
        let mut g_30: Vec<f64> = Vec::new();
        let mut gsink = 0i64;
        for round in 0..7 {
            let order: [u8; 3] = if round % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] };
            for v in order {
                let t = Instant::now();
                for _ in 0..reps {
                    for b in &flat {
                        match v {
                            0 => {
                                let (_, _, g) = crate::nnfeat::global_features_int(b);
                                gsink += std::hint::black_box(g).iter().map(|&x| x as i64).sum::<i64>();
                            }
                            1 => {
                                let (_, _, g) = crate::nnfeat::global_features_int28(b);
                                gsink += std::hint::black_box(g).iter().map(|&x| x as i64).sum::<i64>();
                            }
                            _ => {
                                let (_, _, g) = crate::nnfeat::global_features_int30(b);
                                gsink += std::hint::black_box(g).iter().map(|&x| x as i64).sum::<i64>();
                            }
                        }
                    }
                }
                let ns = t.elapsed().as_nanos() as f64 / (flat.len() * reps) as f64;
                match v {
                    0 => g_int.push(ns),
                    1 => g_28.push(ns),
                    _ => g_30.push(ns),
                }
            }
        }
        println!("globals int6 : {:.1} ns/call", med(g_int));
        println!("globals int26: {:.1} ns/call", med(g_28));
        println!("globals int30: {:.1} ns/call", med(g_30));
        std::hint::black_box(gsink);
    }

    /// Free ablations on the champion (569C7220): A. L1/L2/DW clamp-saturation
    /// histogram per bucket net; B. residual (label_cp â’ net_cp) ridge RÂ˛ per
    /// empties band for candidate feature groups the champion does NOT receive
    /// (int28 territory/flip slots 6..26, dest counts 26..29, dual-capture,
    /// enclosure). Reads phoenix_55m_train.tdat strided (champion never
    /// trained on phoenix bank â€” held-out for it). Replica forward is asserted
    /// bit-equal to TrackB::forward_f32 on every sampled row.
    #[test]
    #[ignore]
    fn tnn5_ablation_bench() {
        use crate::board::Board;
        use std::io::{Read, Seek, SeekFrom};

        let net_path = r"C:\gitProjects\mainpromo-ataxx\data\nnue\nnue_main.tnn";
        let bytes = std::fs::read(net_path).unwrap();
        let tb = match Tnn5::parse(&bytes).unwrap() {
            Tnn5::TrackB(b) => b,
            _ => panic!("champion must parse as TrackB"),
        };
        assert_eq!(tb.globals, nnfeat::GLOBAL_K, "champion globals=6 expected");
        println!("champion: w={} l1={} l2={} nets={} globals={}", tb.width, tb.l1, tb.l2, tb.nets, tb.globals);

        let data_path = r"C:\gitProjects\titanium-ataxx\data\gen_phoenix\phoenix_55m_train.tdat";
        let mut f = std::fs::File::open(data_path).unwrap();
        let total_rows = (f.metadata().unwrap().len() / 48) as usize;
        let target = 60_000usize;
        let stride = (total_rows / target).max(1);
        println!("data rows={total_rows} stride={stride} target={target}");

        // X columns: int28[6..26] (20) | dest30[26..30] (4) | dual (5) | encl (3) = 32
        const NCX: usize = 32;
        let mut hist_l1 = [[0u64; 5]; 16];
        let mut hist_l2 = [[0u64; 5]; 16];
        let mut hist_dw = [[0u64; 3]; 16];
        let mut hist_n = [0u64; 16];
        let mut xs: Vec<[f64; NCX]> = Vec::new();
        let mut ys: Vec<f64> = Vec::new();
        let mut band: Vec<usize> = Vec::new();
        let mut skipped = 0usize;

        let mut rec = [0u8; 48];
        let mut row_idx = 0usize;
        while (row_idx * stride) < total_rows && xs.len() < target {
            f.seek(SeekFrom::Start((row_idx * stride * 48) as u64)).unwrap();
            f.read_exact(&mut rec).unwrap();
            row_idx += 1;
            let occ0 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            let occ1 = u64::from_le_bytes(rec[8..16].try_into().unwrap());
            let cp = f32::from_le_bytes(rec[20..24].try_into().unwrap());
            let stm = rec[40];
            let proof_kind = rec[42];
            if proof_kind != 0 || !cp.is_finite() || cp.abs() >= 98_000.0 {
                skipped += 1;
                continue;
            }
            let b = Board::from_occ(occ0, occ1, 0, stm);
            let empties = b.empty().count_ones() as usize;
            let net = (empties * tb.nets / 50).min(tb.nets - 1);

            // --- replica forward (mirrors TrackB::forward_f32) + histograms
            let w = tb.width;
            let pdim = POOL_REGIONS * w;
            let mut idx = [0u16; SQUARES];
            crate::pat3::extract_49_border_d4(b.me(), b.opp(), &mut idx);
            let (db_us, glob) = {
                let (d, _, g) = nnfeat::global_features(&b);
                (d, g)
            };
            let mut x = [[0.0f32; 64]; SQUARES];
            for sq in 0..SQUARES {
                let id = idx[sq] as usize;
                x[sq][..w].copy_from_slice(&tb.lut[id * w..(id + 1) * w]);
            }
            let mut pools = [[0.0f32; 64]; POOL_REGIONS];
            let tab = crate::pat3::tables();
            for sq in 0..SQUARES {
                let r0 = (sq / 7) as i32;
                let c0 = (sq % 7) as i32;
                let mut rad_sum = [[0.0f32; 64]; D4_RADII];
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
                    let mut m = x[sq][c] + tb.dw_b[c];
                    for ri in 0..D4_RADII {
                        m += tb.dw[ri * w + c] * rad_sum[ri][c];
                    }
                    let bin = if m <= 0.0 {
                        0
                    } else if m >= 1.0 {
                        2
                    } else {
                        1
                    };
                    hist_dw[net][bin] += 1;
                    let y = m.clamp(0.0, 1.0);
                    pools[0][c] += y * (1.0 / 16.0);
                    let gs = if g < 3 { 1.0 / 8.0 } else { 1.0 / 4.0 };
                    pools[1 + g][c] += y * gs;
                }
            }
            let mut p_in = [0.0f32; 320];
            let drow = &tb.dtab[db_us * pdim..(db_us + 1) * pdim];
            for reg in 0..POOL_REGIONS {
                for c in 0..w {
                    let k = reg * w + c;
                    p_in[k] = (pools[reg][c] + drow[k]).clamp(0.0, 1.0);
                }
            }
            let bin5 = |s: f32| {
                if s <= 0.0 {
                    0
                } else if s <= 0.25 {
                    1
                } else if s <= 0.75 {
                    2
                } else if s < 1.0 {
                    3
                } else {
                    4
                }
            };
            let mut h1 = [0.0f32; 64];
            let fg_off = (net * DELTA_BINS + db_us) * tb.l1;
            for j in 0..tb.l1 {
                let r = net * tb.l1 + j;
                let row = &tb.l1_w[r * pdim..(r + 1) * pdim];
                let mut s = tb.l1_b[r];
                for k in 0..pdim {
                    s += row[k] * p_in[k];
                }
                let grow = &tb.l1_gw[r * tb.globals..(r + 1) * tb.globals];
                for k in 0..tb.globals {
                    s += grow[k] * glob[k];
                }
                hist_l1[net][bin5(s)] += 1;
                let hc = s.clamp(0.0, 1.0);
                h1[j] = hc + hc * tb.film_g[fg_off + j] + tb.film_b[fg_off + j];
            }
            let mut h1_c = [0.0f32; 64];
            for j in 0..tb.l1 {
                h1_c[j] = h1[j].clamp(0.0, 1.0);
            }
            let in2 = if tb.pair { 2 * tb.l1 } else { tb.l1 };
            let mut p1 = [0.0f32; 128];
            for j in 0..tb.l1 {
                p1[j] = h1_c[j];
                if tb.pair {
                    p1[tb.l1 + j] = h1_c[j] * h1_c[j];
                }
            }
            let mut h2 = [0.0f32; 64];
            for j in 0..tb.l2 {
                let r = net * tb.l2 + j;
                let row = &tb.l2_w[r * in2..(r + 1) * in2];
                let mut s = tb.l2_b[r];
                for k in 0..in2 {
                    s += row[k] * p1[k];
                }
                hist_l2[net][bin5(s)] += 1;
                h2[j] = s.clamp(0.0, 1.0);
            }
            if !tb.pair {
                for j in 0..tb.l1 {
                    p1[j] = h1[j]; // legacy: output reads unclamped FiLM out (L2 read clamped)
                }
            }
            let out2 = if tb.pair { 2 * tb.l2 } else { tb.l2 };
            let mut p2 = [0.0f32; 128];
            for j in 0..tb.l2 {
                p2[j] = h2[j];
                if tb.pair {
                    p2[tb.l2 + j] = h2[j] * h2[j];
                }
            }
            let orow = &tb.out_w[net * (in2 + out2)..(net + 1) * (in2 + out2)];
            let mut logit = tb.out_b[net];
            for j in 0..in2 {
                logit += orow[j] * p1[j];
            }
            for j in 0..out2 {
                logit += orow[in2 + j] * p2[j];
            }
            hist_n[net] += 1;

            let truth = tb.forward_f32(&b);
            assert!(
                (logit - truth).abs() < 1e-6,
                "replica mismatch at row {row_idx}: {logit} vs {truth}"
            );

            // --- residual + candidate features
            let net_cp = 400.0 * logit as f64;
            let y = (cp as f64).clamp(-1500.0, 1500.0) - net_cp;
            let (_, _, g26) = nnfeat::global_features_int28(&b);
            let (_, _, g30) = nnfeat::global_features_int30(&b);
            let dual = nnfeat::dual_capture(&b);
            let encl = nnfeat::enclosure(&b);
            let mut row = [0.0f64; NCX];
            for i in 0..20 {
                row[i] = g26[6 + i] as f64;
            }
            for i in 0..4 {
                row[20 + i] = g30[26 + i] as f64;
            }
            for i in 0..5 {
                row[24 + i] = dual[i] as f64;
            }
            for i in 0..3 {
                row[29 + i] = encl[i] as f64;
            }
            xs.push(row);
            ys.push(y);
            band.push((empties / 10).min(4));
        }
        println!("sampled {} rows kept, {skipped} skipped (proof/mate)", xs.len());

        // --- A. histogram
        println!("\nA. CLAMP SATURATION per bucket net (bins <=0 | 0-.25 | .25-.75 | .75-1 | >=1):");
        println!("  net     n   L1sat%    L1mid%   L2sat%    DWsat%");
        for n in 0..tb.nets {
            if hist_n[n] == 0 {
                continue;
            }
            let tot1: u64 = hist_l1[n].iter().sum();
            let sat1 = 100.0 * (hist_l1[n][0] + hist_l1[n][4]) as f64 / tot1.max(1) as f64;
            let mid1 = 100.0 * hist_l1[n][2] as f64 / tot1.max(1) as f64;
            let tot2: u64 = hist_l2[n].iter().sum();
            let sat2 = 100.0 * (hist_l2[n][0] + hist_l2[n][4]) as f64 / tot2.max(1) as f64;
            let totd: u64 = hist_dw[n].iter().sum();
            let satd = 100.0 * (hist_dw[n][0] + hist_dw[n][2]) as f64 / totd.max(1) as f64;
            println!(
                "  {:>3} {:>6} {:>7.1} {:>7.1} {:>7.1} {:>7.1}",
                n, hist_n[n], sat1, mid1, sat2, satd
            );
        }

        // --- B. residual ridge R2 per band
        fn solve_lin(mut a: Vec<Vec<f64>>, mut v: Vec<f64>) -> Vec<f64> {
            let k = v.len();
            for col in 0..k {
                let piv = (col..k)
                    .max_by(|&i, &j| a[i][col].abs().partial_cmp(&a[j][col].abs()).unwrap())
                    .unwrap();
                a.swap(col, piv);
                v.swap(col, piv);
                let d = a[col][col];
                if d.abs() < 1e-18 {
                    continue;
                }
                for i in 0..k {
                    if i != col {
                        let f = a[i][col] / d;
                        if f != 0.0 {
                            for j in col..k {
                                let av = a[col][j];
                                a[i][j] -= f * av;
                            }
                            let vv = v[col];
                            v[i] -= f * vv;
                        }
                    }
                }
            }
            (0..k)
                .map(|i| if a[i][i].abs() > 1e-18 { v[i] / a[i][i] } else { 0.0 })
                .collect()
        }
        let r2_of = |cols: &[usize], ids_tr: &[usize], ids_te: &[usize]| -> f64 {
            if ids_tr.len() < 200 || ids_te.len() < 200 || cols.is_empty() {
                return f64::NAN;
            }
            let k = cols.len();
            let mut mu = vec![0.0; k];
            let mut sd = vec![0.0; k];
            for (j, &c) in cols.iter().enumerate() {
                mu[j] = ids_tr.iter().map(|&i| xs[i][c]).sum::<f64>() / ids_tr.len() as f64;
                sd[j] = (ids_tr.iter().map(|&i| (xs[i][c] - mu[j]).powi(2)).sum::<f64>()
                    / ids_tr.len() as f64)
                    .sqrt()
                    .max(1e-9);
            }
            let ym = ids_tr.iter().map(|&i| ys[i]).sum::<f64>() / ids_tr.len() as f64;
            let mut a = vec![vec![0.0; k]; k];
            let mut v = vec![0.0; k];
            for &i in ids_tr {
                let z: Vec<f64> = (0..k).map(|j| (xs[i][cols[j]] - mu[j]) / sd[j]).collect();
                for p in 0..k {
                    v[p] += z[p] * (ys[i] - ym);
                    for q in 0..k {
                        a[p][q] += z[p] * z[q];
                    }
                }
            }
            for p in 0..k {
                a[p][p] += 1.0; // ridge lambda=1 on standardized features
            }
            let w = solve_lin(a, v);
            let (mut sse, mut sst) = (0.0, 0.0);
            for &i in ids_te {
                let pred = ym + (0..k).map(|j| w[j] * (xs[i][cols[j]] - mu[j]) / sd[j]).sum::<f64>();
                sse += (ys[i] - pred).powi(2);
                sst += (ys[i] - ym).powi(2);
            }
            1.0 - sse / sst.max(1e-18)
        };
        let groups: [(&str, Vec<usize>); 6] = [
            ("terr int28[6..22]", (0..16).collect()),
            ("flipval int28[22..26]", (16..20).collect()),
            ("dest int30[26..30]", (20..24).collect()),
            ("dual-capture(5)", (24..29).collect()),
            ("enclosure(3)", (29..32).collect()),
            ("ALL(32)", (0..32).collect()),
        ];
        println!("\nB. RESIDUAL held-out R2% (even rows train / odd rows test, per empties band):");
        print!("  {:<22}{:>8}", "group", "all");
        for bnd in 0..5 {
            print!("{:>8}", format!("e{}", bnd * 10));
        }
        println!();
        for (name, cols) in &groups {
            let all_idx: Vec<usize> = (0..xs.len()).collect();
            let tr: Vec<usize> = all_idx.iter().cloned().filter(|i| i % 2 == 0).collect();
            let te: Vec<usize> = all_idx.iter().cloned().filter(|i| i % 2 == 1).collect();
            print!("  {:<22}{:>7.2}%", name, 100.0 * r2_of(cols, &tr, &te));
            for bnd in 0..5 {
                let trb: Vec<usize> = tr.iter().cloned().filter(|&i| band[i] == bnd).collect();
                let teb: Vec<usize> = te.iter().cloned().filter(|&i| band[i] == bnd).collect();
                print!("{:>7.2}%", 100.0 * r2_of(cols, &trb, &teb));
            }
            println!();
        }
        println!("\n  band row counts (train half):");
        for bnd in 0..5 {
            let n = (0..xs.len()).filter(|&i| i % 2 == 0 && band[i] == bnd).count();
            println!("    empties {}..{}: {n}", bnd * 10, bnd * 10 + 9);
        }
    }

    /// Route-A warm-start converter proof: T5B1 (pair=false, globals=6) ->
    /// T5B3 pair with SAME l1/l2 (globals=30). l2_w/out_w/dis_w expand with
    /// zero square-parts (w_c=w_old, w_sq=0); l1_gw 6->30 cols zero-padded.
    /// Measures step-0 graft delta vs source on phoenix boards (the legacy
    /// unclamped-FiLM output read vs pair clamped read makes it approximate).
    #[test]
    #[ignore]
    fn tnn5_warmstart_convert_bench() {
        use crate::board::Board;
        use std::io::{Read, Seek, SeekFrom};

        let src_path = r"C:\gitProjects\titanium-ataxx\runs\t5b32_phx55m_dis2\t5b32_phx55m_dis2\best.tnn";
        let src_bytes = std::fs::read(src_path).unwrap();
        let s = match Tnn5::parse(&src_bytes).unwrap() {
            Tnn5::TrackB(b) => b,
            _ => panic!("source must parse as TrackB"),
        };
        assert!(!s.pair && s.globals == nnfeat::GLOBAL_K, "source T5B1 expected");
        println!(
            "source: w={} l1={} l2={} nets={} has_dis={}",
            s.width, s.l1, s.l2, s.nets, s.has_dis
        );

        let (w, l1, l2, nets) = (s.width, s.l1, s.l2, s.nets);
        let entries = BORDER_D4_TOTAL;
        assert_eq!(s.lut.len(), entries * w);
        let push_f32s = |buf: &mut Vec<u8>, v: &[f32]| {
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        };
        // l1_gw: 6 -> 30 cols (first 6 verbatim, rest zero)
        let mut l1_gw_new = vec![0.0f32; nets * l1 * nnfeat::GLOBAL_K3];
        for n in 0..nets * l1 {
            l1_gw_new[n * nnfeat::GLOBAL_K3..n * nnfeat::GLOBAL_K3 + nnfeat::GLOBAL_K]
                .copy_from_slice(&s.l1_gw[n * nnfeat::GLOBAL_K..(n + 1) * nnfeat::GLOBAL_K]);
        }
        // l2_w: input l1 -> 2*l1 ([c-part = old | sq-part = 0])
        let mut l2_w_new = vec![0.0f32; nets * l2 * 2 * l1];
        for r in 0..nets * l2 {
            l2_w_new[r * 2 * l1..r * 2 * l1 + l1].copy_from_slice(&s.l2_w[r * l1..(r + 1) * l1]);
        }
        // out/dis rows: [p1(l1) | p2(l2)] -> [p1c(l1) | p1sq(l1)=0 | p2c(l2) | p2sq(l2)=0]
        let expand_out = |old: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; nets * 2 * (l1 + l2)];
            for n in 0..nets {
                let o = n * (l1 + l2);
                let nw = n * 2 * (l1 + l2);
                out[nw..nw + l1].copy_from_slice(&old[o..o + l1]);
                out[nw + 2 * l1..nw + 2 * l1 + l2].copy_from_slice(&old[o + l1..o + l1 + l2]);
            }
            out
        };
        let out_w_new = expand_out(&s.out_w);
        // dis f32 tensors are not retained on Tnn5B (quantized only) â€” re-read
        // them raw from the source bytes at their T5B1 section offsets.
        let (dis_w_raw, dis_b_raw): (Vec<f32>, Vec<f32>) = if s.has_dis {
            let pdim0 = POOL_REGIONS * w;
            let mut p0 = 28usize;
            let skip = |p: &mut usize, n: usize| *p += n * 4;
            skip(&mut p0, entries * w); // lut
            skip(&mut p0, D4_RADII * w); // dw
            skip(&mut p0, w); // dw_b
            skip(&mut p0, DELTA_BINS * pdim0); // dtab
            skip(&mut p0, nets * l1 * pdim0); // l1_w
            skip(&mut p0, nets * l1); // l1_b
            skip(&mut p0, nets * l1 * nnfeat::GLOBAL_K); // l1_gw
            skip(&mut p0, nets * DELTA_BINS * l1); // film_g
            skip(&mut p0, nets * DELTA_BINS * l1); // film_b
            skip(&mut p0, nets * l2 * l1); // l2_w
            skip(&mut p0, nets * l2); // l2_b
            skip(&mut p0, nets * (l1 + l2)); // out_w
            skip(&mut p0, nets); // out_b
            let rd = |from: usize, n: usize| -> Vec<f32> {
                (0..n)
                    .map(|i| {
                        f32::from_le_bytes(
                            src_bytes[from + i * 4..from + i * 4 + 4].try_into().unwrap(),
                        )
                    })
                    .collect()
            };
            let dw_ = rd(p0, nets * (l1 + l2));
            let db_ = rd(p0 + nets * (l1 + l2) * 4, nets);
            (dw_, db_)
        } else {
            (Vec::new(), Vec::new())
        };
        let dis_w_new = if s.has_dis { expand_out(&dis_w_raw) } else { Vec::new() };

        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(T5B3_MAGIC);
        for v in [
            entries as u32,
            w as u32,
            l1 as u32,
            l2 as u32,
            nets as u32,
            if s.has_dis { 1 } else { 0 },
            nnfeat::GLOBAL_K3 as u32,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        push_f32s(&mut buf, &s.lut);
        push_f32s(&mut buf, &s.dw);
        push_f32s(&mut buf, &s.dw_b);
        push_f32s(&mut buf, &s.dtab);
        push_f32s(&mut buf, &s.l1_w);
        push_f32s(&mut buf, &s.l1_b);
        push_f32s(&mut buf, &l1_gw_new);
        push_f32s(&mut buf, &s.film_g);
        push_f32s(&mut buf, &s.film_b);
        push_f32s(&mut buf, &l2_w_new);
        push_f32s(&mut buf, &s.l2_b);
        push_f32s(&mut buf, &out_w_new);
        push_f32s(&mut buf, &s.out_b);
        if s.has_dis {
            push_f32s(&mut buf, &dis_w_new);
            push_f32s(&mut buf, &dis_b_raw);
        }
        let out_path = r"C:\gitProjects\titanium-ataxx\data\nnue\init_t5b3_pair64_dis2.tnn";
        std::fs::write(out_path, &buf).unwrap();
        println!("converted {} bytes -> {out_path}", buf.len());

        let d = match Tnn5::parse(&buf).unwrap() {
            Tnn5::TrackB(b) => b,
            _ => panic!("converted must parse as TrackB"),
        };
        assert!(d.pair && d.globals == nnfeat::GLOBAL_K3 && d.l1 == l1 && d.l2 == l2);
        println!("converted parses: pair={} globals={} l1={} l2={}", d.pair, d.globals, d.l1, d.l2);

        // Step-0 graft delta on strided phoenix boards.
        let data_path = r"C:\gitProjects\titanium-ataxx\data\gen_phoenix\phoenix_55m_train.tdat";
        let mut f = std::fs::File::open(data_path).unwrap();
        let total_rows = (f.metadata().unwrap().len() / 48) as usize;
        let target = 5_000usize;
        let stride = (total_rows / target).max(1);
        let (mut n, mut sum_d, mut sum_d2, mut max_d) = (0u64, 0.0f64, 0.0f64, 0.0f64);
        let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut close25 = 0u64;
        let mut rec = [0u8; 48];
        let mut row_idx = 0usize;
        while n < target as u64 && (row_idx * stride) < total_rows {
            f.seek(SeekFrom::Start((row_idx * stride * 48) as u64)).unwrap();
            f.read_exact(&mut rec).unwrap();
            row_idx += 1;
            let occ0 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            let occ1 = u64::from_le_bytes(rec[8..16].try_into().unwrap());
            if rec[42] != 0 {
                continue;
            }
            let b = Board::from_occ(occ0, occ1, 0, rec[40]);
            let a = s.forward_f32(&b) as f64;
            let bv = d.forward_f32(&b) as f64;
            let dd = bv - a;
            n += 1;
            sum_d += dd;
            sum_d2 += dd * dd;
            max_d = max_d.max(dd.abs());
            if (400.0 * dd).abs() < 25.0 {
                close25 += 1;
            }
            sa += a;
            sb += bv;
            saa += a * a;
            sbb += bv * bv;
            sab += a * bv;
        }
        let nf = n as f64;
        let rms = (sum_d2 / nf).sqrt();
        let cov = sab / nf - (sa / nf) * (sb / nf);
        let va = saa / nf - (sa / nf).powi(2);
        let vb = sbb / nf - (sb / nf).powi(2);
        let pearson = cov / (va.sqrt() * vb.sqrt()).max(1e-18);
        println!(
            "step0 graft over {n} boards: RMS dlogit={rms:.4} ({:.1} cp), mean={:.4}, max|d|={:.4} ({:.0} cp), pearson={pearson:.5}, |dcp|<25cp: {:.1}%",
            400.0 * rms,
            sum_d / nf,
            max_d,
            400.0 * max_d,
            100.0 * close25 as f64 / nf
        );
    }

    /// Parity dump for the hub mirror gate: engine f32 logit, AVX2 logit and
    /// int30 globals on strided phoenix rows (same stride rule as hub
    /// `parity5dump`: row i * (total/n)). TSV to stdout.
    #[test]
    #[ignore]
    fn tnn5_t5b3_parity_dump() {
        use crate::board::Board;
        use std::io::{Read, Seek, SeekFrom};
        let net_path = r"C:\gitProjects\titanium-ataxx\data\nnue\init_t5b3_pair64_dis2.tnn";
        let bytes = std::fs::read(net_path).unwrap();
        let tb = match Tnn5::parse(&bytes).unwrap() {
            Tnn5::TrackB(b) => b,
            _ => panic!("init net must parse as TrackB"),
        };
        assert!(tb.pair && tb.globals == nnfeat::GLOBAL_K3);
        let data_path = r"C:\gitProjects\titanium-ataxx\data\gen_phoenix\phoenix_55m_train.tdat";
        let mut f = std::fs::File::open(data_path).unwrap();
        let total = (f.metadata().unwrap().len() / 48) as usize;
        let n_req = 2048usize;
        let stride = (total / n_req).max(1);
        let mut out = String::from("idx\tf32\tavx2");
        for k in 0..30 {
            out.push_str(&format!("\tg{k}"));
        }
        out.push('\n');
        let mut rec = [0u8; 48];
        for done in 0..n_req {
            f.seek(SeekFrom::Start((done * stride * 48) as u64)).unwrap();
            f.read_exact(&mut rec).unwrap();
            let occ0 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            let occ1 = u64::from_le_bytes(rec[8..16].try_into().unwrap());
            let b = Board::from_occ(occ0, occ1, 0, rec[40]);
            let f32l = tb.forward_f32(&b);
            let avx2l = tb.forward_with_dis(&b).0;
            let (_, _, g) = nnfeat::global_features_int30(&b);
            out.push_str(&format!("{done}\t{f32l:.9}\t{avx2l:.9}"));
            for v in g {
                out.push_str(&format!("\t{v}"));
            }
            out.push('\n');
        }
        print!("{out}");
    }

    /// Live depth-8 profile of the converted T5B3 init net at the ecache
    /// 15-bit candidate config (fresh Searcher, TT 20-bit held).
    #[test]
    #[ignore]
    fn tnn5_t5b3_profile_bench() {
        use crate::board::Board;
        use crate::search::{SearchLimits, Searcher};
        use std::time::Instant;
        let cyc_per_ns = {
            let t0 = Instant::now();
            let c0 = crate::search::prof_ticks();
            std::thread::sleep(std::time::Duration::from_millis(100));
            let c1 = crate::search::prof_ticks();
            (c1 - c0) as f64 / t0.elapsed().as_nanos() as f64
        };
        let nn = crate::nnue::Nnue::load(
            r"C:\gitProjects\titanium-ataxx\data\nnue\init_t5b3_pair64_dis2.tnn",
        )
        .unwrap();
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut suite: Vec<Board> = Vec::new();
        for _ in 0..10 {
            let mut b = Board::start();
            for ply in 0..200 {
                let ms = b.legal_moves();
                if ms.len() == 0 {
                    break;
                }
                let m = ms.iter().nth((next() as usize) % ms.len()).unwrap();
                if m.is_pass() {
                    break;
                }
                b = b.make(m);
                if ply == 29 && suite.len() < 6 {
                    suite.push(b);
                }
            }
        }
        crate::search::set_ecache_bits(15);
        for fut in [false, true] {
            crate::search::set_fut_sn(fut);
            crate::search::set_eval_profile(true);
            let mut searcher = Searcher::with_tt_bits_unconfigured(20);
            searcher.set_nnue(Some(&nn));
            searcher.set_tuple(None);
            let t = Instant::now();
            let mut nodes = 0u64;
            for b in &suite {
                let r = searcher.search(b, &SearchLimits { time: None, max_nodes: None, max_depth: 8 });
                nodes += r.nodes;
            }
            let elapsed = t.elapsed().as_secs_f64();
            let prof = crate::search::prof_take();
            crate::search::set_eval_profile(false);
            let w = searcher.work_stats();
            let be = w.big_evals.max(1);
            let leaf = w.ec_lookups.max(1);
            let ns = |cyc: u64, per: u64| (cyc as f64 / cyc_per_ns) / per.max(1) as f64;
            println!(
                "t5b3 fut_sn={fut} ecache15: nodes={nodes} elapsed={elapsed:.3}s Mnps={:.3} big_evals={} ec_hits={}/{}",
                nodes as f64 / elapsed / 1e6,
                w.big_evals,
                w.ec_hits,
                w.ec_lookups,
            );
            println!(
                "  ns/big-eval: ec_get={:.1} extract={:.1} globals={:.1} acc={:.1} head={:.1} ec_put={:.1}",
                ns(prof[0], leaf),
                ns(prof[1], be),
                ns(prof[2], be),
                ns(prof[3], be),
                ns(prof[4], be),
                ns(prof[7], leaf),
            );
        }
        crate::search::set_ecache_bits(22);
        crate::search::set_fut_sn(true);
    }

    /// Hot-replay kernel latency: converted T5B3 init vs champion T5B1
    /// (AVX2 forward_with_dis), interleaved rounds on identical boards.
    #[test]
    #[ignore]
    fn tnn5_t5b3_speed_bench() {
        use crate::board::Board;
        use std::time::Instant;
        let load = |p: &str| match Tnn5::parse(&std::fs::read(p).unwrap()).unwrap() {
            Tnn5::TrackB(b) => b,
            _ => panic!("expected TrackB"),
        };
        let t5b3 = load(r"C:\gitProjects\titanium-ataxx\data\nnue\init_t5b3_pair64_dis2.tnn");
        let champ = load(r"C:\gitProjects\mainpromo-ataxx\data\nnue\nnue_main.tnn");
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut flat: Vec<Board> = Vec::new();
        for _ in 0..10 {
            let mut b = Board::start();
            for _ply in 0..200 {
                let ms = b.legal_moves();
                if ms.len() == 0 {
                    break;
                }
                let m = ms.iter().nth((next() as usize) % ms.len()).unwrap();
                if m.is_pass() {
                    break;
                }
                b = b.make(m);
                flat.push(b);
            }
        }
        let reps = 30usize;
        let mut t3: Vec<f64> = Vec::new();
        let mut tc: Vec<f64> = Vec::new();
        let mut sink = 0f64;
        for round in 0..9 {
            let order: [u8; 2] = if round % 2 == 0 { [0, 1] } else { [1, 0] };
            for v in order {
                let t = Instant::now();
                for _ in 0..reps {
                    for b in &flat {
                        sink += if v == 0 {
                            t5b3.forward_with_dis(b).0 as f64
                        } else {
                            champ.forward_with_dis(b).0 as f64
                        };
                    }
                }
                let ns = t.elapsed().as_nanos() as f64 / (flat.len() * reps) as f64;
                if v == 0 {
                    t3.push(ns);
                } else {
                    tc.push(ns);
                }
            }
        }
        let med = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let (m3, mc) = (med(t3), med(tc));
        println!("boards={} sink={sink:.3}", flat.len());
        println!("T5B3 pair64 K30 AVX2: {m3:.1} ns/eval");
        println!("T5B1 champion    AVX2: {mc:.1} ns/eval");
        println!("ratio T5B3/T5B1: {:.3}x", m3 / mc);
    }

    /// Did the new capacity train? Compare graft init vs Route A best:
    /// norms of the formerly-zero parts (l2_w sq fan-in, out_w sq parts,
    /// l1_gw cols 6..30) + RMS delta of the verbatim parts.
    #[test]
    #[ignore]
    fn tnn5_routea1_weights_bench() {
        let load = |p: &str| match Tnn5::parse(&std::fs::read(p).unwrap()).unwrap() {
            Tnn5::TrackB(b) => b,
            _ => panic!("expected TrackB"),
        };
        let init = load(r"C:\gitProjects\titanium-ataxx\data\nnue\init_t5b3_pair64_dis2.tnn");
        let best = load(r"C:\gitProjects\titanium-ataxx\runs\t5b3p_routea1\best.tnn");
        let (nets, l1, l2) = (init.nets, init.l1, init.l2);
        let rms = |a: &[f32], b: &[f32]| -> f64 {
            (a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>()
                / a.len().max(1) as f64)
                .sqrt()
        };
        let norm = |v: &[f32]| -> f64 { v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt() };
        // l2_w sq fan-in part: cols l1..2*l1 per row
        let mut sq_l2 = Vec::new();
        let mut c_l2 = Vec::new();
        for r in 0..nets * l2 {
            sq_l2.extend_from_slice(&best.l2_w[r * 2 * l1 + l1..(r + 1) * 2 * l1]);
            c_l2.extend_from_slice(&best.l2_w[r * 2 * l1..r * 2 * l1 + l1]);
        }
        // out_w sq parts: [l1..2l1] and [2l1+l2..2(l1+l2)] per net row
        let mut sq_out = Vec::new();
        let oi = 2 * (l1 + l2);
        for n in 0..nets {
            sq_out.extend_from_slice(&best.out_w[n * oi + l1..n * oi + 2 * l1]);
            sq_out.extend_from_slice(&best.out_w[n * oi + 2 * l1 + l2..(n + 1) * oi]);
        }
        // l1_gw new cols 6..30
        let mut gw_new = Vec::new();
        for r in 0..nets * l1 {
            gw_new.extend_from_slice(&best.l1_gw[r * 30 + 6..(r + 1) * 30]);
        }
        let mut c_l2_init = Vec::new();
        for r in 0..nets * l2 {
            c_l2_init.extend_from_slice(&init.l2_w[r * 2 * l1..r * 2 * l1 + l1]);
        }
        println!("routea1 weights init->best:");
        println!("  l2_w c-part  delta-rms {:.5} (norm {:.3})", rms(&c_l2_init, &c_l2), norm(&c_l2));
        println!("  l2_w sq-part learned norm {:.4} rms {:.5} maxabs {:.4}", norm(&sq_l2), norm(&sq_l2) / (sq_l2.len() as f64).sqrt(), sq_l2.iter().fold(0f32, |m, &x| m.max(x.abs())));
        println!("  out_w sq-part learned norm {:.4} rms {:.5} maxabs {:.4}", norm(&sq_out), norm(&sq_out) / (sq_out.len() as f64).sqrt(), sq_out.iter().fold(0f32, |m, &x| m.max(x.abs())));
        println!("  gw cols6..30 learned norm {:.4} rms {:.5} maxabs {:.4}", norm(&gw_new), norm(&gw_new) / (gw_new.len() as f64).sqrt(), gw_new.iter().fold(0f32, |m, &x| m.max(x.abs())));
        println!("  lut delta-rms {:.5}   dw delta-rms {:.5}", rms(&init.lut, &best.lut), rms(&init.dw, &best.dw));
    }

    /// Replica of TrackB::forward_f32 with an explicit glob vector (knockout
    /// ablations zero feature groups). Mirrors the pair path; asserted equal
    /// to tb.forward_f32 by callers on a sample.
    fn replica_fwd(tb: &Tnn5B, b: &crate::board::Board, glob: &[f32; 30]) -> f32 {
        let mut idx = [0u16; SQUARES];
        crate::pat3::extract_49_border_d4(b.me(), b.opp(), &mut idx);
        let empties = b.empty().count_ones() as usize;
        let net = (empties * tb.nets / 50).min(tb.nets - 1);
        let (db_us, _, _) = nnfeat::global_features_int30(b);
        let w = tb.width;
        let pdim = POOL_REGIONS * w;
        let mut x = [[0.0f32; 64]; SQUARES];
        for sq in 0..SQUARES {
            let id = idx[sq] as usize;
            x[sq][..w].copy_from_slice(&tb.lut[id * w..(id + 1) * w]);
        }
        let mut pools = [[0.0f32; 64]; POOL_REGIONS];
        let tab = crate::pat3::tables();
        for sq in 0..SQUARES {
            let r0 = (sq / 7) as i32;
            let c0 = (sq % 7) as i32;
            let mut rad_sum = [[0.0f32; 64]; D4_RADII];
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
                let mut m = x[sq][c] + tb.dw_b[c];
                for ri in 0..D4_RADII {
                    m += tb.dw[ri * w + c] * rad_sum[ri][c];
                }
                let y = m.clamp(0.0, 1.0);
                pools[0][c] += y * (1.0 / 16.0);
                let gs = if g < 3 { 1.0 / 8.0 } else { 1.0 / 4.0 };
                pools[1 + g][c] += y * gs;
            }
        }
        let mut p_in = [0.0f32; 320];
        let drow = &tb.dtab[db_us * pdim..(db_us + 1) * pdim];
        for reg in 0..POOL_REGIONS {
            for c in 0..w {
                let k = reg * w + c;
                p_in[k] = (pools[reg][c] + drow[k]).clamp(0.0, 1.0);
            }
        }
        let mut h1 = [0.0f32; 64];
        let fg_off = (net * DELTA_BINS + db_us) * tb.l1;
        for j in 0..tb.l1 {
            let r = net * tb.l1 + j;
            let row = &tb.l1_w[r * pdim..(r + 1) * pdim];
            let mut s = tb.l1_b[r];
            for k in 0..pdim {
                s += row[k] * p_in[k];
            }
            let grow = &tb.l1_gw[r * tb.globals..(r + 1) * tb.globals];
            for k in 0..tb.globals {
                s += grow[k] * glob[k];
            }
            let hc = s.clamp(0.0, 1.0);
            h1[j] = hc + hc * tb.film_g[fg_off + j] + tb.film_b[fg_off + j];
        }
        let mut h1_c = [0.0f32; 64];
        for j in 0..tb.l1 {
            h1_c[j] = h1[j].clamp(0.0, 1.0);
        }
        let in2 = if tb.pair { 2 * tb.l1 } else { tb.l1 };
        let mut p1 = [0.0f32; 128];
        for j in 0..tb.l1 {
            p1[j] = h1_c[j];
            if tb.pair {
                p1[tb.l1 + j] = h1_c[j] * h1_c[j];
            }
        }
        let mut h2 = [0.0f32; 64];
        for j in 0..tb.l2 {
            let r = net * tb.l2 + j;
            let row = &tb.l2_w[r * in2..(r + 1) * in2];
            let mut s = tb.l2_b[r];
            for k in 0..in2 {
                s += row[k] * p1[k];
            }
            h2[j] = s.clamp(0.0, 1.0);
        }
        if !tb.pair {
            for j in 0..tb.l1 {
                p1[j] = h1[j];
            }
        }
        let out2 = if tb.pair { 2 * tb.l2 } else { tb.l2 };
        let mut p2 = [0.0f32; 128];
        for j in 0..tb.l2 {
            p2[j] = h2[j];
            if tb.pair {
                p2[tb.l2 + j] = h2[j] * h2[j];
            }
        }
        let orow = &tb.out_w[net * (in2 + out2)..(net + 1) * (in2 + out2)];
        let mut o = tb.out_b[net];
        for j in 0..in2 {
            o += orow[j] * p1[j];
        }
        for j in 0..out2 {
            o += orow[in2 + j] * p2[j];
        }
        o
    }

    /// Â§4.5 knockout ablation on the trained t5b3p_routea1 net: zero each
    /// globals group at eval, measure Î”MSE (cp) vs label per empties band.
    /// ~0 cost group = dead input weight (remove/repurpose candidates).
    #[test]
    #[ignore]
    fn tnn5_knockout_bench() {
        use crate::board::Board;
        use std::io::{Read, Seek, SeekFrom};
        let bytes = std::fs::read(r"C:\gitProjects\titanium-ataxx\data\nnue\t5b3p_routea1.tnn").unwrap();
        let tb = match Tnn5::parse(&bytes).unwrap() {
            Tnn5::TrackB(b) => b,
            _ => panic!("expected TrackB"),
        };
        assert!(tb.pair && tb.globals == nnfeat::GLOBAL_K3);
        // (name, zeroed slots)
        let groups: [(&str, &[usize]); 7] = [
            ("mob_diff[4]", &[4]),
            ("reach_diff[3]", &[3]),
            ("dest[26..30]", &[26, 27, 28, 29]),
            ("territory[6..22]", &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]),
            ("flipval[22..26]", &[22, 23, 24, 25]),
            ("legacy[0..6]", &[0, 1, 2, 3, 4, 5]),
            ("all30", &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]),
        ];
        let mut f = std::fs::File::open(r"C:\gitProjects\titanium-ataxx\data\gen_phoenix\phoenix_55m_train.tdat").unwrap();
        let total = (f.metadata().unwrap().len() / 48) as usize;
        let target = 60_000usize;
        let stride = (total / target).max(1);
        // err[band][variant] sums; variant 0 = base, 1..=7 groups; band 5 = ALL
        let mut err = [[0f64; 8]; 6];
        let mut cnt = [0u64; 6];
        let mut rec = [0u8; 48];
        let (mut done, mut idx) = (0usize, 0usize);
        while done < target && idx * stride < total {
            f.seek(SeekFrom::Start((idx * stride * 48) as u64)).unwrap();
            f.read_exact(&mut rec).unwrap();
            idx += 1;
            let label = f32::from_le_bytes(rec[20..24].try_into().unwrap());
            if !label.is_finite() || label.abs() >= 98_000.0 {
                continue;
            }
            let occ0 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            let occ1 = u64::from_le_bytes(rec[8..16].try_into().unwrap());
            let b = Board::from_occ(occ0, occ1, 0, rec[40]);
            let (_, _, glob) = nnfeat::global_features30(&b);
            let band = (b.empty().count_ones() as usize / 10).min(4);
            let y = label as f64;
            let base = replica_fwd(&tb, &b, &glob);
            if done < 200 {
                let truth = tb.forward_f32(&b);
                assert!((base - truth).abs() < 1e-6, "replica mismatch row {idx}: {base} vs {truth}");
            }
            let e0 = (400.0 * base as f64 - y).powi(2);
            err[band][0] += e0;
            err[5][0] += e0;
            for (gi, (_, slots)) in groups.iter().enumerate() {
                let mut g2 = glob;
                for &s in *slots {
                    g2[s] = 0.0;
                }
                let v = replica_fwd(&tb, &b, &g2);
                let e = (400.0 * v as f64 - y).powi(2);
                err[band][gi + 1] += e;
                err[5][gi + 1] += e;
            }
            cnt[band] += 1;
            cnt[5] += 1;
            done += 1;
        }
        println!("knockout rows={done} (replica asserted vs forward_f32 on first 200)");
        let names = ["base", "mob_diff[4]", "reach_diff[3]", "dest[26..30]", "territory[6..22]", "flipval[22..26]", "legacy[0..6]", "all30"];
        print!("  {:<18}", "group (dMSE cp^2)");
        for bnd in 0..5 {
            print!("{:>12}", format!("e{}", bnd * 10));
        }
        println!("{:>12}", "ALL");
        for (gi, name) in names.iter().enumerate().skip(1) {
            print!("  {:<18}", name);
            for bnd in 0..6 {
                let base_mse = err[bnd][0] / cnt[bnd].max(1) as f64;
                let v_mse = err[bnd][gi] / cnt[bnd].max(1) as f64;
                print!("{:>12.1}", v_mse - base_mse);
            }
            println!();
        }
        print!("  {:<18}", "base MSE");
        for bnd in 0..6 {
            print!("{:>12.0}", err[bnd][0] / cnt[bnd].max(1) as f64);
        }
        println!();
        println!("band counts: {:?}", cnt);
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
