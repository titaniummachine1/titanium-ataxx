//! exp/nnue: float32 inference of the net trained by training/train_nnue.py (features = crate::nnfeat).
//! Correctness first: plain f32 (auto-vectorised under x86-64-v3); int16/int8 quantisation comes after the net is
//! proven by games. Layout must match training/export_nnue.py:
//!   magic "TNN1", then u32 LE: num_feats, width, l1, l2, nets, groups mask; then f32 LE arrays in this order:
//!   ft[num_feats][width], ftb[width], psqt[num_feats][nets], l1_w[nets*l1][2*width], l1_b[nets*l1],
//!   l2_w[nets*l2][l1], l2_b[nets*l2], out_w[nets][l2], out_b[nets].
//!   magic "TNN2" (v2, D65): the same header plus u32 pairwise flag; arrays as above except
//!   l1_w[nets*l1][din] (din = width if pairwise else 2*width), out_w[nets][l1 + l2] (the output reads both
//!   hidden layers), then s57w[nets]: the S57 tuple eval (cp / 400, side to move) times s57w[net] is added.
//! Output: cp from the side to move's view = 400 * y (training: win prob = sigmoid(y)).

use crate::board::Board;
use crate::nnfeat::{self, MAX_ACTIVE};

/// The main branch's strongest big NNUE. It is compiled into every native and Botzone build.
pub const BUNDLED_NNUE: &[u8] = include_bytes!("../../../data/nnue/nnue_main.tnn");

/// exp/nnue-fast: the feature transformer runs in int16 with weights and bias scaled by QA (measured on the ep4 net:
/// |w| <= 1.05, |acc| <= 11.4 over 40k val perspectives -> max ~11.7k of i16 32767). Plain integer loops: the compiler
/// vectorises them with AVX2 under x86-64-v3 and with SSE2 on a baseline x86-64 build (no intrinsics, no CPU
/// detection, nothing to fail on older CPUs). Hidden layers stay f32; L1 skips the ~86% zero activations (sparse,
/// transposed weights). `forward_f32` keeps the exact training-parity path as the reference.
pub const QA: i32 = 1024;
const MAX_W: usize = 1024;
const MAX_H: usize = 64;

/// Immutable slice with a 64-byte aligned start (a plain Vec only guarantees the element alignment, so every 512 B
/// feature row and 64 B L1 column straddled one extra cache line). Deref gives the same indexing as a Vec.
struct Aligned<T: Copy> {
    ptr: *mut T,
    len: usize,
}
unsafe impl<T: Copy + Send> Send for Aligned<T> {}
unsafe impl<T: Copy + Sync> Sync for Aligned<T> {}
impl<T: Copy> Aligned<T> {
    fn empty() -> Self {
        Aligned { ptr: std::ptr::NonNull::dangling().as_ptr(), len: 0 }
    }
    fn from_vec(v: Vec<T>) -> Self {
        if v.is_empty() {
            return Self::empty();
        }
        let layout = std::alloc::Layout::from_size_align(v.len() * std::mem::size_of::<T>(), 64).unwrap();
        // SAFETY: non-zero size; the copy fills the whole allocation
        unsafe {
            let ptr = std::alloc::alloc(layout) as *mut T;
            assert!(!ptr.is_null(), "out of memory");
            std::ptr::copy_nonoverlapping(v.as_ptr(), ptr, v.len());
            Aligned { ptr, len: v.len() }
        }
    }
}
impl<T: Copy> std::ops::Deref for Aligned<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: ptr/len describe the live allocation (or a dangling empty slice)
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}
impl<T: Copy> Drop for Aligned<T> {
    fn drop(&mut self) {
        if self.len != 0 {
            let layout = std::alloc::Layout::from_size_align(self.len * std::mem::size_of::<T>(), 64).unwrap();
            // SAFETY: allocated in from_vec with this layout
            unsafe { std::alloc::dealloc(self.ptr as *mut u8, layout) };
        }
    }
}

/// For each byte mask, the positions of its set bits in ascending order (rest 0): lets the activation scan store 8
/// candidate indices at once and advance by the popcount instead of looping over bits with a mispredicted exit.
#[cfg(target_arch = "x86_64")]
const fn bit_pos_table() -> [[u8; 8]; 256] {
    let mut t = [[0u8; 8]; 256];
    let mut b = 0;
    while b < 256 {
        let mut n = 0;
        let mut j = 0;
        while j < 8 {
            if (b >> j) & 1 != 0 {
                t[b][n] = j as u8;
                n += 1;
            }
            j += 1;
        }
        b += 1;
    }
    t
}
#[cfg(target_arch = "x86_64")]
static BIT_POS: [[u8; 8]; 256] = bit_pos_table();

#[derive(Clone, Copy, PartialEq, Eq)]
enum SimdTier {
    Scalar,
    Avx2,
    Avx512,
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn simd_tier() -> SimdTier {
    if cfg!(target_feature = "avx512f")
        && cfg!(target_feature = "avx512bw")
        && cfg!(target_feature = "avx512vl")
        && cfg!(target_feature = "fma")
    {
        return SimdTier::Avx512;
    }
    static TIER: std::sync::OnceLock<SimdTier> = std::sync::OnceLock::new();
    *TIER.get_or_init(|| {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("fma")
        {
            SimdTier::Avx512
        } else if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            SimdTier::Avx2
        } else {
            SimdTier::Scalar
        }
    })
}

pub struct Nnue {
    /// cheap identity of the net file (config::fingerprint); the bundled policy head only applies to the bundled net
    pub fingerprint: u64,
    pub num_feats: usize,
    pub width: usize,
    pub l1: usize,
    pub l2: usize,
    pub nets: usize,
    pub groups: u32,
    /// v2 (TNN2): pairwise product, output over both hidden layers, S57 skip term.
    pub v2: bool,
    pub pairwise: bool,
    /// v3 (TNN3): zero-cost auxiliary Disagreement Head (dis_w, dis_b) over h1 || h2.
    pub has_dis: bool,
    ft: Vec<f32>,
    ftb: Vec<f32>,
    psqt: Vec<f32>,
    l1_w: Vec<f32>,
    l1_b: Vec<f32>,
    l2_w: Vec<f32>,
    l2_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
    s57w: Vec<f32>,
    dis_w: Vec<f32>,
    dis_b: Vec<f32>,
    ftq: Aligned<i16>,
    ftbq: Vec<i16>,
    /// bias + the three always-active G6 rows pre-summed for every (phase, net, net, parity) key (1,600 rows):
    /// wrapping i16 adds commute, so starting the accumulator from this row is bit-identical and saves two row loads
    g6tab: Option<Aligned<i16>>,
    /// l1 weights transposed per net: [net][din][l1] (one contiguous l1 column per input, for sparse L1)
    l1_wt: Aligned<f32>,
    /// l2 weights transposed per net: [net][l1 input][l2 output] (so 8 outputs can be summed side by side)
    l2_wt: Aligned<f32>,
    /// psqt transposed: [net][feature] (one net's column is contiguous: ~105 KB, stays in L2)
    psqt_t: Aligned<f32>,
    /// v5 (`T5A1` / `T5B1`): stateless L2-hot 3x3 BorderD4 NNUE (if present, handles forward/eval).
    tnn5: Option<crate::tnn5::Tnn5>,
}

impl Nnue {
    pub fn load(path: &str) -> std::io::Result<Nnue> {
        let d = std::fs::read(path)?;
        Self::parse(&d).map_err(|e| std::io::Error::new(e.kind(), format!("{path}: {e}")))
    }

    /// Load the strongest network tracked by this engine revision.
    pub fn bundled() -> Nnue {
        Self::parse(BUNDLED_NNUE).expect("the bundled main NNUE is malformed")
    }

    pub fn bundled_fingerprint() -> u64 {
        static F: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *F.get_or_init(|| crate::config::fingerprint(BUNDLED_NNUE))
    }

    /// Shared production instance for one-shot engine APIs (drops unused 30.8 MB raw f32 reference arrays).
    pub fn bundled_static() -> &'static Nnue {
        static NET: std::sync::OnceLock<Nnue> = std::sync::OnceLock::new();
        NET.get_or_init(|| {
            let mut n = Self::bundled();
            n.drop_f32_reference();
            n
        })
    }

    fn parse(d: &[u8]) -> std::io::Result<Nnue> {
        if crate::tnn5::Tnn5::is_tnn5_magic(d) {
            let t5 = crate::tnn5::Tnn5::parse(d)?;
            return Ok(Nnue {
                fingerprint: t5.fingerprint(),
                num_feats: nnfeat::NUM_FEATS,
                width: t5.width(),
                l1: t5.l1(),
                l2: t5.l2(),
                nets: t5.nets(),
                groups: nnfeat::ALL_GROUPS,
                v2: false,
                pairwise: false,
                has_dis: t5.has_dis(),
                ft: Vec::new(),
                ftb: Vec::new(),
                psqt: Vec::new(),
                l1_w: Vec::new(),
                l1_b: Vec::new(),
                l2_w: Vec::new(),
                l2_b: Vec::new(),
                out_w: Vec::new(),
                out_b: Vec::new(),
                s57w: Vec::new(),
                dis_w: Vec::new(),
                dis_b: Vec::new(),
                ftq: Aligned::empty(),
                ftbq: Vec::new(),
                g6tab: None,
                l1_wt: Aligned::empty(),
                l2_wt: Aligned::empty(),
                psqt_t: Aligned::empty(),
                tnn5: Some(t5),
            });
        }
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        let has_dis = d.len() >= 4 && &d[..4] == b"TNN3";
        let v2 = d.len() >= 4 && &d[..4] == b"TNN2";
        if d.len() < 28 || (&d[..4] != b"TNN1" && !v2 && !has_dis) {
            return Err(bad("not a TNN1/TNN2 file"));
        }
        let u = |i: usize| u32::from_le_bytes(d[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (num_feats, width, l1, l2, nets, groups) =
            (u(0), u(1), u(2), u(3), u(4), u(5) as u32);
        let pairwise = (v2 || has_dis) && u(6) != 0;
        if num_feats != nnfeat::NUM_FEATS {
            return Err(bad("feature count differs from this engine's nnfeat"));
        }
        if pairwise && width % 2 != 0 {
            return Err(bad("pairwise needs an even width"));
        }
        let din = if pairwise { width } else { 2 * width };
        let out_in = if v2 { l1 + l2 } else { l2 };
        let mut p = if v2 || has_dis { 32 } else { 28 };
        let mut take = |n: usize| -> Vec<f32> {
            let v = d[p..p + 4 * n]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            p += 4 * n;
            v
        };
        let net = Nnue {
            fingerprint: crate::config::fingerprint(d),
            ft: take(num_feats * width),
            ftb: take(width),
            psqt: take(num_feats * nets),
            l1_w: take(nets * l1 * din),
            l1_b: take(nets * l1),
            l2_w: take(nets * l2 * l1),
            l2_b: take(nets * l2),
            out_w: take(nets * out_in),
            out_b: take(nets),
            s57w: if v2 { take(nets) } else { Vec::new() },
            dis_w: if has_dis { take(nets * (l1 + l2)) } else { Vec::new() },
            dis_b: if has_dis { take(nets) } else { Vec::new() },
            ftq: Aligned::empty(),
            ftbq: Vec::new(),
            g6tab: None,
            l1_wt: Aligned::empty(),
            l2_wt: Aligned::empty(),
            psqt_t: Aligned::empty(),
            tnn5: None,
            num_feats,
            width,
            l1,
            l2,
            nets,
            groups,
            v2,
            pairwise,
            has_dis,
        };
        if p != d.len() {
            return Err(bad("trailing or missing bytes"));
        }
        let mut net = net;
        if net.width > MAX_W || net.l1 > MAX_H || net.l2 > MAX_H {
            return Err(bad("width / hidden sizes above the fast path's limits"));
        }
        let q = |x: &f32| -> Option<i16> {
            let v = (x * QA as f32).round();
            if v.abs() < 32767.0 {
                Some(v as i16)
            } else {
                None
            }
        };
        net.ftq = Aligned::from_vec(net
            .ft
            .iter()
            .map(q)
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| bad("ft weight overflows int16 at QA"))?);
        net.ftbq = net
            .ftb
            .iter()
            .map(q)
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| bad("ft bias overflows int16 at QA"))?;
        if net.groups & nnfeat::G6 != 0 && net.width % 128 == 0 && net.num_feats == nnfeat::NUM_FEATS {
            let w = net.width;
            let mut tab = vec![0i16; 1600 * w];
            for f1 in 0..80usize {
                let phase = f1 / 10;
                for bb in 0..10usize {
                    for par in 0..2usize {
                        let key = (f1 * 10 + bb) * 2 + par;
                        let r1 = nnfeat::G6_OFF + f1;
                        let r2 = nnfeat::G6_OFF + 80 + phase * 10 + bb;
                        let r3 = nnfeat::G6_PAR_OFF + phase * 2 + par;
                        for j in 0..w {
                            tab[key * w + j] = net.ftbq[j]
                                .wrapping_add(net.ftq[r1 * w + j])
                                .wrapping_add(net.ftq[r2 * w + j])
                                .wrapping_add(net.ftq[r3 * w + j]);
                        }
                    }
                }
            }
            net.g6tab = Some(Aligned::from_vec(tab));
        }
        let din = if net.pairwise {
            net.width
        } else {
            2 * net.width
        };
        let mut t = vec![0f32; net.nets * din * net.l1];
        for bk in 0..net.nets {
            for j in 0..net.l1 {
                for i in 0..din {
                    t[(bk * din + i) * net.l1 + j] = net.l1_w[(bk * net.l1 + j) * din + i];
                }
            }
        }
        net.l1_wt = Aligned::from_vec(t);
        let mut t2 = vec![0f32; net.nets * net.l1 * net.l2];
        for bk in 0..net.nets {
            for j in 0..net.l2 {
                for k in 0..net.l1 {
                    t2[(bk * net.l1 + k) * net.l2 + j] = net.l2_w[(bk * net.l2 + j) * net.l1 + k];
                }
            }
        }
        net.l2_wt = Aligned::from_vec(t2);
        let mut pt = vec![0f32; net.nets * net.num_feats];
        for f in 0..net.num_feats {
            for bk in 0..net.nets {
                pt[bk * net.num_feats + f] = net.psqt[f * net.nets + bk];
            }
        }
        net.psqt_t = Aligned::from_vec(pt);
        Ok(net)
    }

    /// Fast path (int16 feature transformer, allocation-free, sparse L1); differs from `forward_f32` only by the
    /// QA rounding of the first layer (measured by `nneval`).
    /// Automatically dispatches to 512-bit AVX-512 (`vpaddw zmm`, 8 ops per 256-wide row) on AVX-512 hosts
    /// (such as Botzone's Xeon/EPYC servers) and 256-bit AVX-2 (`vpaddw ymm`, 16 ops per 256-wide row) on AVX-2 PCs.
    /// T5C whole-net residency: preload the nets this search is expected to reach
    /// (root empties minus expected depth, the optimistic all-clone bound) and evict
    /// nets above the root net (empty counts only shrink, so those can never be
    /// evaluated again). Nets deeper than the estimate stream in lazily on first use.
    /// No-op for non-T5C nets.
    pub fn ensure_nets_for(&self, root_empties: usize, max_depth: u8) {
        if let Some(crate::tnn5::Tnn5::TrackC(c)) = self.tnn5.as_ref() {
            let depth_est = if max_depth == 0 || max_depth == u8::MAX { 24 } else { max_depth as usize };
            let lo_e = root_empties.saturating_sub(depth_est);
            let lo = c.net_of(lo_e);
            let hi = c.net_of(root_empties);
            c.ensure_range(lo, hi);
            c.evict_outside(lo, hi);
        }
    }

    /// Resident T5C nets as (indices, approximate bytes); empty for non-T5C nets.
    pub fn resident_nets_info(&self) -> (Vec<usize>, usize) {
        match self.tnn5.as_ref() {
            Some(crate::tnn5::Tnn5::TrackC(c)) => (c.resident_nets(), c.resident_bytes()),
            _ => (Vec::new(), 0),
        }
    }

    pub fn forward(&self, b: &Board, s57: f32) -> f32 {
        self.forward_with_dis(b, s57).0
    }

    /// Fast path returning both `(eval_logit, dis_cp)` from a single shared accumulator + hidden pass.
    pub fn forward_with_dis(&self, b: &Board, s57: f32) -> (f32, i32) {
        if let Some(ref t5) = self.tnn5 {
            return t5.forward_with_dis(b);
        }
        #[cfg(target_arch = "x86_64")]
        {
            match simd_tier() {
                // SAFETY: AVX-512F/BW/VL and FMA support verified at runtime above.
                SimdTier::Avx512 => return unsafe { self.forward_with_dis_avx512(b, s57) },
                // SAFETY: AVX-2 and FMA support verified at runtime above.
                SimdTier::Avx2 => return unsafe { self.forward_with_dis_avx2(b, s57) },
                SimdTier::Scalar => {}
            }
        }
        self.forward_with_dis_inner::<0>(b, s57)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
    unsafe fn forward_with_dis_avx512(&self, b: &Board, s57: f32) -> (f32, i32) {
        self.forward_with_dis_inner::<2>(b, s57)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward_with_dis_avx2(&self, b: &Board, s57: f32) -> (f32, i32) {
        self.forward_with_dis_inner::<1>(b, s57)
    }

    #[inline(always)]
    fn forward_with_dis_inner<const SIMD: u8>(&self, b: &Board, s57: f32) -> (f32, i32) {
        let mut us = [0u32; nnfeat::MAX_ACTIVE];
        let mut them = [0u32; nnfeat::MAX_ACTIVE];
        let (nu, nt) = nnfeat::both_into(b, self.groups, &mut us, &mut them);
        let w = self.width;
        let empties = b.empty().count_ones() as usize;
        let net = (empties * self.nets / 50).min(self.nets - 1);
        let pst = &self.psqt_t[net * self.num_feats..(net + 1) * self.num_feats];
        // both halves live back to back in one uninitialised scratch (every lane is written by ft_sum before it is read):
        // no 4 KB zero-fill per eval and half the stack lines touched
        let mut acc_buf = std::mem::MaybeUninit::<[i16; 2 * MAX_W]>::uninit();
        let accp = acc_buf.as_mut_ptr() as *mut i16;
        for (half, (idx, n)) in [(&us, nu), (&them, nt)].into_iter().enumerate() {
            let idx = &idx[..n];
            // the last three entries are the G6 rows (G6 is the last group): replace them and the bias by one pre-summed row
            let (init, rows) = match &self.g6tab {
                Some(tab) if n >= 3 => {
                    let f1 = idx[n - 3] as usize - nnfeat::G6_OFF;
                    let bb = (idx[n - 2] as usize - nnfeat::G6_OFF) % 10;
                    let par = (idx[n - 1] as usize - nnfeat::G6_PAR_OFF) & 1;
                    let key = (f1 * 10 + bb) * 2 + par;
                    (&tab[key * w..(key + 1) * w], &idx[..n - 3])
                }
                _ => (&self.ftbq[..w], idx),
            };
            // SAFETY: half * w + w <= 2 * MAX_W; ft_sum initialises all w lanes of this half
            unsafe { self.ft_sum::<SIMD>(accp.add(half * w), w, rows, init) };
        }
        // SAFETY: both halves (2 * w lanes) were just fully written
        let acc: &[i16] = unsafe { std::slice::from_raw_parts(accp, 2 * w) };
        // the two sides' position-weight sums are independent float chains: run them side by side (each keeps its order)
        let (iu, it) = (&us[..nu], &them[..nt]);
        let m = nu.min(nt);
        let (mut p0, mut p1) = (0f32, 0f32);
        for k in 0..m {
            p0 += pst[iu[k] as usize];
            p1 += pst[it[k] as usize];
        }
        for &f in &iu[m..] {
            p0 += pst[f as usize];
        }
        for &f in &it[m..] {
            p1 += pst[f as usize];
        }
        let ps = [p0, p1];
        self.head_with_dis::<SIMD>(acc, net, ps, s57)
    }

    /// a = bias + sum of the active rows (wrapping i16, so any order is bit-identical). The accumulator is kept in
    /// registers one CH-lane block at a time: each row costs one load+add per vector instead of load/add/store.
    #[inline(always)]
    unsafe fn ft_sum<const SIMD: u8>(&self, out: *mut i16, w: usize, idx: &[u32], init: &[i16]) {
        #[cfg(target_arch = "x86_64")]
        {
            if SIMD == 2 && w % 128 == 0 {
                unsafe { self.ft_sum_avx512(out, w, idx, init) };
                return;
            }
            if SIMD == 1 && w % 128 == 0 {
                unsafe { self.ft_sum_avx2(out, w, idx, init) };
                return;
            }
        }
        const CH: usize = 128;
        if w % CH != 0 {
            std::ptr::copy_nonoverlapping(init.as_ptr(), out, w);
            let a = std::slice::from_raw_parts_mut(out, w);
            for &f in idx {
                let row = &self.ftq[f as usize * w..(f as usize + 1) * w];
                for (x, r) in a.iter_mut().zip(row) {
                    *x = x.wrapping_add(*r);
                }
            }
            return;
        }
        let n = idx.len();
        for c in (0..w).step_by(CH) {
            let mut r = [0i16; CH];
            r.copy_from_slice(&init[c..c + CH]);
            for k in 0..n {
                let f = idx[k] as usize;
                let row = &self.ftq[f * w + c..f * w + c + CH];
                for j in 0..CH {
                    r[j] = r[j].wrapping_add(row[j]);
                }
            }
            std::ptr::copy_nonoverlapping(r.as_ptr(), out.add(c), CH);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
    #[inline]
    unsafe fn ft_sum_avx512(&self, out: *mut i16, w: usize, idx: &[u32], init: &[i16]) {
        use std::arch::x86_64::*;
        const CH: usize = 128;
        let base = self.ftq.as_ptr();
        for c in (0..w).step_by(CH) {
            let ip = unsafe { init.as_ptr().add(c) as *const __m512i };
            let mut r0 = unsafe { _mm512_loadu_si512(ip) };
            let mut r1 = unsafe { _mm512_loadu_si512(ip.add(1)) };
            let mut r2 = unsafe { _mm512_loadu_si512(ip.add(2)) };
            let mut r3 = unsafe { _mm512_loadu_si512(ip.add(3)) };
            for &f in idx {
                let rp = unsafe { base.add(f as usize * w + c) as *const __m512i };
                r0 = _mm512_add_epi16(r0, unsafe { _mm512_loadu_si512(rp) });
                r1 = _mm512_add_epi16(r1, unsafe { _mm512_loadu_si512(rp.add(1)) });
                r2 = _mm512_add_epi16(r2, unsafe { _mm512_loadu_si512(rp.add(2)) });
                r3 = _mm512_add_epi16(r3, unsafe { _mm512_loadu_si512(rp.add(3)) });
            }
            let op = unsafe { out.add(c) as *mut __m512i };
            unsafe {
                _mm512_storeu_si512(op, r0);
                _mm512_storeu_si512(op.add(1), r1);
                _mm512_storeu_si512(op.add(2), r2);
                _mm512_storeu_si512(op.add(3), r3);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn ft_sum_avx2(&self, out: *mut i16, w: usize, idx: &[u32], init: &[i16]) {
        use std::arch::x86_64::*;
        let base = self.ftq.as_ptr();
        if w == 256 {
            let ip = init.as_ptr() as *const __m256i;
            let mut r0 = unsafe { _mm256_loadu_si256(ip) };
            let mut r1 = unsafe { _mm256_loadu_si256(ip.add(1)) };
            let mut r2 = unsafe { _mm256_loadu_si256(ip.add(2)) };
            let mut r3 = unsafe { _mm256_loadu_si256(ip.add(3)) };
            let mut r4 = unsafe { _mm256_loadu_si256(ip.add(4)) };
            let mut r5 = unsafe { _mm256_loadu_si256(ip.add(5)) };
            let mut r6 = unsafe { _mm256_loadu_si256(ip.add(6)) };
            let mut r7 = unsafe { _mm256_loadu_si256(ip.add(7)) };
            let mut r8 = unsafe { _mm256_loadu_si256(ip.add(8)) };
            let mut r9 = unsafe { _mm256_loadu_si256(ip.add(9)) };
            let mut r10 = unsafe { _mm256_loadu_si256(ip.add(10)) };
            let mut r11 = unsafe { _mm256_loadu_si256(ip.add(11)) };
            let mut r12 = unsafe { _mm256_loadu_si256(ip.add(12)) };
            let mut r13 = unsafe { _mm256_loadu_si256(ip.add(13)) };
            let mut r14 = unsafe { _mm256_loadu_si256(ip.add(14)) };
            let mut r15 = unsafe { _mm256_loadu_si256(ip.add(15)) };
            for &f in idx {
                let rp = unsafe { base.add((f as usize) << 8) as *const __m256i };
                r0 = _mm256_add_epi16(r0, unsafe { _mm256_loadu_si256(rp) });
                r1 = _mm256_add_epi16(r1, unsafe { _mm256_loadu_si256(rp.add(1)) });
                r2 = _mm256_add_epi16(r2, unsafe { _mm256_loadu_si256(rp.add(2)) });
                r3 = _mm256_add_epi16(r3, unsafe { _mm256_loadu_si256(rp.add(3)) });
                r4 = _mm256_add_epi16(r4, unsafe { _mm256_loadu_si256(rp.add(4)) });
                r5 = _mm256_add_epi16(r5, unsafe { _mm256_loadu_si256(rp.add(5)) });
                r6 = _mm256_add_epi16(r6, unsafe { _mm256_loadu_si256(rp.add(6)) });
                r7 = _mm256_add_epi16(r7, unsafe { _mm256_loadu_si256(rp.add(7)) });
                r8 = _mm256_add_epi16(r8, unsafe { _mm256_loadu_si256(rp.add(8)) });
                r9 = _mm256_add_epi16(r9, unsafe { _mm256_loadu_si256(rp.add(9)) });
                r10 = _mm256_add_epi16(r10, unsafe { _mm256_loadu_si256(rp.add(10)) });
                r11 = _mm256_add_epi16(r11, unsafe { _mm256_loadu_si256(rp.add(11)) });
                r12 = _mm256_add_epi16(r12, unsafe { _mm256_loadu_si256(rp.add(12)) });
                r13 = _mm256_add_epi16(r13, unsafe { _mm256_loadu_si256(rp.add(13)) });
                r14 = _mm256_add_epi16(r14, unsafe { _mm256_loadu_si256(rp.add(14)) });
                r15 = _mm256_add_epi16(r15, unsafe { _mm256_loadu_si256(rp.add(15)) });
            }
            let op = out as *mut __m256i;
            unsafe {
                _mm256_storeu_si256(op, r0);
                _mm256_storeu_si256(op.add(1), r1);
                _mm256_storeu_si256(op.add(2), r2);
                _mm256_storeu_si256(op.add(3), r3);
                _mm256_storeu_si256(op.add(4), r4);
                _mm256_storeu_si256(op.add(5), r5);
                _mm256_storeu_si256(op.add(6), r6);
                _mm256_storeu_si256(op.add(7), r7);
                _mm256_storeu_si256(op.add(8), r8);
                _mm256_storeu_si256(op.add(9), r9);
                _mm256_storeu_si256(op.add(10), r10);
                _mm256_storeu_si256(op.add(11), r11);
                _mm256_storeu_si256(op.add(12), r12);
                _mm256_storeu_si256(op.add(13), r13);
                _mm256_storeu_si256(op.add(14), r14);
                _mm256_storeu_si256(op.add(15), r15);
            }
            return;
        }
        const CH: usize = 128;
        for c in (0..w).step_by(CH) {
            let ip = unsafe { init.as_ptr().add(c) as *const __m256i };
            let mut r0 = unsafe { _mm256_loadu_si256(ip) };
            let mut r1 = unsafe { _mm256_loadu_si256(ip.add(1)) };
            let mut r2 = unsafe { _mm256_loadu_si256(ip.add(2)) };
            let mut r3 = unsafe { _mm256_loadu_si256(ip.add(3)) };
            let mut r4 = unsafe { _mm256_loadu_si256(ip.add(4)) };
            let mut r5 = unsafe { _mm256_loadu_si256(ip.add(5)) };
            let mut r6 = unsafe { _mm256_loadu_si256(ip.add(6)) };
            let mut r7 = unsafe { _mm256_loadu_si256(ip.add(7)) };
            for &f in idx {
                let rp = unsafe { base.add(f as usize * w + c) as *const __m256i };
                r0 = _mm256_add_epi16(r0, unsafe { _mm256_loadu_si256(rp) });
                r1 = _mm256_add_epi16(r1, unsafe { _mm256_loadu_si256(rp.add(1)) });
                r2 = _mm256_add_epi16(r2, unsafe { _mm256_loadu_si256(rp.add(2)) });
                r3 = _mm256_add_epi16(r3, unsafe { _mm256_loadu_si256(rp.add(3)) });
                r4 = _mm256_add_epi16(r4, unsafe { _mm256_loadu_si256(rp.add(4)) });
                r5 = _mm256_add_epi16(r5, unsafe { _mm256_loadu_si256(rp.add(5)) });
                r6 = _mm256_add_epi16(r6, unsafe { _mm256_loadu_si256(rp.add(6)) });
                r7 = _mm256_add_epi16(r7, unsafe { _mm256_loadu_si256(rp.add(7)) });
            }
            let op = unsafe { out.add(c) as *mut __m256i };
            unsafe {
                _mm256_storeu_si256(op, r0);
                _mm256_storeu_si256(op.add(1), r1);
                _mm256_storeu_si256(op.add(2), r2);
                _mm256_storeu_si256(op.add(3), r3);
                _mm256_storeu_si256(op.add(4), r4);
                _mm256_storeu_si256(op.add(5), r5);
                _mm256_storeu_si256(op.add(6), r6);
                _mm256_storeu_si256(op.add(7), r7);
            }
        }
    }

    pub fn bench_ft(&self, b: &Board) -> i32 {
        if self.tnn5.is_some() {
            return 0; // TNN5 has no feature-transformer accumulator to time
        }
        #[cfg(target_arch = "x86_64")]
        match simd_tier() {
            SimdTier::Avx512 => return unsafe { self.bench_ft_avx512(b) },
            SimdTier::Avx2 => return unsafe { self.bench_ft_avx2(b) },
            SimdTier::Scalar => {}
        }
        self.bench_ft_inner::<0>(b)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
    unsafe fn bench_ft_avx512(&self, b: &Board) -> i32 {
        self.bench_ft_inner::<2>(b)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn bench_ft_avx2(&self, b: &Board) -> i32 {
        self.bench_ft_inner::<1>(b)
    }

    #[inline(always)]
    fn bench_ft_inner<const SIMD: u8>(&self, b: &Board) -> i32 {
        let (us, nu, them, nt) = nnfeat::both(b, self.groups);
        let w = self.width;
        let empties = b.empty().count_ones() as usize;
        let net = (empties * self.nets / 50).min(self.nets - 1);
        let pst = &self.psqt_t[net * self.num_feats..(net + 1) * self.num_feats];
        let mut acc = [[0i16; MAX_W]; 2];
        let mut ps = [0f32; 2];
        for (half, (idx, n)) in [(&us, nu), (&them, nt)].into_iter().enumerate() {
            let idx = &idx[..n];
            // SAFETY: w <= MAX_W
            unsafe { self.ft_sum::<SIMD>(acc[half].as_mut_ptr(), w, idx, &self.ftbq[..w]) };
            for &f in idx {
                ps[half] += pst[f as usize];
            }
        }
        std::hint::black_box(&acc);
        acc[0][3] as i32 + acc[1][5] as i32 + ps[0] as i32
    }
    /// Everything after the feature transformer: int16 accumulators -> activations -> sparse L1 -> L2 -> output.
    /// Activations are computed on the fly (no zeroed scratch array); arithmetic and order are exactly as before.
    #[inline(always)]
    fn head_with_dis<const SIMD: u8>(&self, acc: &[i16], net: usize, ps: [f32; 2], s57: f32) -> (f32, i32) {
        let w = self.width;
        let inv = 1.0 / QA as f32;
        let qa = QA as i16;
        let l1 = self.l1;
        let mut h1 = [0f32; MAX_H];
        h1[..l1].copy_from_slice(&self.l1_b[net * l1..(net + 1) * l1]);
        let din = if self.pairwise { w } else { 2 * w };
        let base = net * din * l1;
        // nonzero inputs collected branch-free (no mispredicts on the ~86% zeros), then summed in ascending input order:
        // exactly the terms and order of the plain sparse loop, so the result is bit-identical
        let mut nz_buf = std::mem::MaybeUninit::<[u16; 2 * MAX_W + 8]>::uninit();
        let nzp = nz_buf.as_mut_ptr() as *mut u16;
        let mut cnt = 0usize;
        if self.pairwise {
            let h = w / 2;
            for half in 0..2 {
                let a = &acc[half * w..(half + 1) * w];
                for j in 0..h {
                    unsafe { *nzp.add(cnt) = (half * h + j) as u16 };
                    cnt += (a[j] > 0 && a[h + j] > 0) as usize;
                }
            }
        } else if cfg!(target_arch = "x86_64") && SIMD == 2 && w % 32 == 0 {
            #[cfg(target_arch = "x86_64")]
            {
                cnt = unsafe { Self::collect_nz_avx512(acc, w, nzp) };
            }
        } else if cfg!(target_arch = "x86_64") && SIMD == 1 && w % 32 == 0 {
            #[cfg(target_arch = "x86_64")]
            {
                cnt = unsafe { Self::collect_nz_avx2(acc, w, nzp) };
            }
        } else if w % 64 == 0 {
            // 64-lane masks (compare + movemask), then walk the set bits ascending: same indices, same order
            for half in 0..2 {
                let a = &acc[half * w..(half + 1) * w];
                let mut base = 0;
                while base < w {
                    let mut m = 0u64;
                    for k in 0..64 {
                        m |= ((a[base + k] > 0) as u64) << k;
                    }
                    while m != 0 {
                        unsafe { *nzp.add(cnt) = (half * w + base + m.trailing_zeros() as usize) as u16 };
                        cnt += 1;
                        m &= m - 1;
                    }
                    base += 64;
                }
            }
        } else {
            for half in 0..2 {
                let a = &acc[half * w..(half + 1) * w];
                for j in 0..w {
                    unsafe { *nzp.add(cnt) = (half * w + j) as u16 };
                    cnt += (a[j] > 0) as usize;
                }
            }
        }
        // SAFETY: the first cnt entries were written above (cnt <= 2 * w <= 2 * MAX_W)
        let nz: &[u16] = unsafe { std::slice::from_raw_parts(nzp, cnt) };
        if !self.pairwise && l1 == 16 {
            #[cfg(target_arch = "x86_64")]
            if SIMD == 2 {
                unsafe { self.sparse_l1_avx512(acc, w, din, base, qa, inv, nz, &mut h1) };
            } else if SIMD == 1 {
                unsafe { self.sparse_l1_avx2(acc, w, din, base, qa, inv, nz, &mut h1) };
            } else {
                let mut h = [0f32; 16];
                h.copy_from_slice(&h1[..16]);
                for &i in nz {
                    let i = i as usize;
                    let v = acc[i].clamp(0, qa) as f32 * inv;
                    let col: &[f32; 16] = self.l1_wt[base + i * 16..base + i * 16 + 16].try_into().unwrap();
                    for j in 0..16 {
                        h[j] += v * col[j];
                    }
                }
                h1[..16].copy_from_slice(&h);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut h = [0f32; 16];
                h.copy_from_slice(&h1[..16]);
                for &i in nz {
                    let i = i as usize;
                    let v = acc[i].clamp(0, qa) as f32 * inv;
                    let col: &[f32; 16] = self.l1_wt[base + i * 16..base + i * 16 + 16].try_into().unwrap();
                    for j in 0..16 {
                        h[j] += v * col[j];
                    }
                }
                h1[..16].copy_from_slice(&h);
            }
        } else {
            for &i in nz {
                let i = i as usize;
                let v = if self.pairwise {
                    let h = w / 2;
                    let (half, j) = (i / h, i % h);
                    let a = &acc[half * w..(half + 1) * w];
                    (a[j].clamp(0, qa) as f32 * inv) * (a[h + j].clamp(0, qa) as f32 * inv)
                } else {
                    acc[i].clamp(0, qa) as f32 * inv
                };
                let col = &self.l1_wt[base + i * l1..base + (i + 1) * l1];
                for (h, c) in h1[..l1].iter_mut().zip(col) {
                    *h += v * c;
                }
            }
        }
        for h in h1[..l1].iter_mut() {
            *h = h.clamp(0.0, 1.0);
        }
        let l2 = self.l2;
        let mut h2 = [0f32; MAX_H];
        if l2 % 8 == 0 {
            // 8 outputs at a time: every lane is the same sequential sum over the l1 inputs (mul, then add, in input
            // order) as the plain per-output dot product, so the result is bit-identical; only the latency chains overlap
            let wt = &self.l2_wt[net * l1 * l2..(net + 1) * l1 * l2];
            for j0 in (0..l2).step_by(8) {
                let mut s = [-0.0f32; 8];
                for k in 0..l1 {
                    let hk = h1[k];
                    let w8: &[f32; 8] = wt[k * l2 + j0..k * l2 + j0 + 8].try_into().unwrap();
                    for l in 0..8 {
                        s[l] += w8[l] * hk;
                    }
                }
                for l in 0..8 {
                    h2[j0 + l] = (s[l] + self.l2_b[net * l2 + j0 + l]).clamp(0.0, 1.0);
                }
            }
        } else {
            for (j, h) in h2[..l2].iter_mut().enumerate() {
                let r = net * l2 + j;
                let row = &self.l2_w[r * l1..(r + 1) * l1];
                let s: f32 = row.iter().zip(&h1[..l1]).map(|(a, b)| a * b).sum();
                *h = (s + self.l2_b[r]).clamp(0.0, 1.0);
            }
        }
        let o = if self.v2 {
            let k = l1 + l2;
            let row = &self.out_w[net * k..(net + 1) * k];
            let s1: f32 = row[..l1].iter().zip(&h1[..l1]).map(|(a, b)| a * b).sum();
            let s2: f32 = row[l1..].iter().zip(&h2[..l2]).map(|(a, b)| a * b).sum();
            s1 + s2 + self.out_b[net] + self.s57w[net] * s57
        } else {
            let row = &self.out_w[net * l2..(net + 1) * l2];
            row.iter().zip(&h2[..l2]).map(|(a, b)| a * b).sum::<f32>() + self.out_b[net]
        };
        let eval_logit = o + 0.5 * (ps[0] - ps[1]);
        let dis_cp = if self.has_dis {
            let (l1, l2) = (self.l1, self.l2);
            let k = l1 + l2;
            let dis_row = &self.dis_w[net * k..(net + 1) * k];
            let d1: f32 = dis_row[..l1].iter().zip(&h1[..l1]).map(|(a, b)| a * b).sum();
            let d2: f32 = dis_row[l1..].iter().zip(&h2[..l2]).map(|(a, b)| a * b).sum();
            ((400.0f32 * (d1 + d2 + self.dis_b[net]).max(0.0f32)).round() as i32).clamp(0, 30000)
        } else {
            0
        };
        (eval_logit, dis_cp)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
    #[inline]
    unsafe fn collect_nz_avx512(acc: &[i16], w: usize, nzp: *mut u16) -> usize {
        use std::arch::x86_64::*;
        let mut cnt = 0usize;
        let z = _mm512_setzero_si512();
        for half in 0..2 {
            let a = &acc[half * w..(half + 1) * w];
            for base in (0..w).step_by(32) {
                let m = unsafe {
                    _mm512_cmpgt_epi16_mask(_mm512_loadu_si512(a.as_ptr().add(base) as *const __m512i), z)
                };
                for k in 0..4 {
                    let byte = ((m >> (8 * k)) & 0xFF) as usize;
                    unsafe {
                        let idx = _mm_cvtepu8_epi16(_mm_loadl_epi64(BIT_POS[byte].as_ptr() as *const __m128i));
                        let off = _mm_set1_epi16((half * w + base + 8 * k) as i16);
                        _mm_storeu_si128(nzp.add(cnt) as *mut __m128i, _mm_add_epi16(idx, off));
                    }
                    cnt += byte.count_ones() as usize;
                }
            }
        }
        cnt
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn collect_nz_avx2(acc: &[i16], w: usize, nzp: *mut u16) -> usize {
        use std::arch::x86_64::*;
        let mut cnt = 0usize;
        let z = _mm256_setzero_si256();
        for half in 0..2 {
            let a = &acc[half * w..(half + 1) * w];
            for base in (0..w).step_by(32) {
                let m = unsafe {
                    let p = a.as_ptr().add(base) as *const __m256i;
                    let c0 = _mm256_cmpgt_epi16(_mm256_loadu_si256(p), z);
                    let c1 = _mm256_cmpgt_epi16(_mm256_loadu_si256(p.add(1)), z);
                    let pk = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(c0, c1));
                    _mm256_movemask_epi8(pk) as u32
                };
                for k in 0..4 {
                    let byte = ((m >> (8 * k)) & 0xFF) as usize;
                    unsafe {
                        let idx = _mm_cvtepu8_epi16(_mm_loadl_epi64(BIT_POS[byte].as_ptr() as *const __m128i));
                        let off = _mm_set1_epi16((half * w + base + 8 * k) as i16);
                        _mm_storeu_si128(nzp.add(cnt) as *mut __m128i, _mm_add_epi16(idx, off));
                    }
                    cnt += byte.count_ones() as usize;
                }
            }
        }
        cnt
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,fma")]
    #[inline]
    unsafe fn sparse_l1_avx512(
        &self,
        acc: &[i16],
        w: usize,
        din: usize,
        base: usize,
        qa: i16,
        inv: f32,
        nz: &[u16],
        h1: &mut [f32; MAX_H],
    ) {
        use std::arch::x86_64::*;
        unsafe {
            let mut h = _mm512_loadu_ps(h1.as_ptr());
            if w % 8 == 0 {
                let mut vals = std::mem::MaybeUninit::<[f32; 2 * MAX_W]>::uninit();
                let vp = vals.as_mut_ptr() as *mut f32;
                let zero = _mm256_setzero_si256();
                let top = _mm256_set1_epi16(qa);
                let invv = _mm512_set1_ps(inv);
                for c in (0..2 * w).step_by(16) {
                    let x = _mm256_loadu_si256(acc.as_ptr().add(c) as *const __m256i);
                    let x = _mm256_min_epi16(_mm256_max_epi16(x, zero), top);
                    let f = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(x));
                    _mm512_storeu_ps(vp.add(c), _mm512_mul_ps(f, invv));
                }
                assert!(base + din * 16 <= self.l1_wt.len());
                let wt = self.l1_wt.as_ptr().add(base);
                for &i in nz {
                    let i = i as usize;
                    let v = _mm512_set1_ps(*vp.add(i));
                    let col = wt.add(i * 16);
                    h = _mm512_add_ps(h, _mm512_mul_ps(v, _mm512_loadu_ps(col)));
                }
            } else {
                for &i in nz {
                    let i = i as usize;
                    let v = _mm512_set1_ps(acc[i].clamp(0, qa) as f32 * inv);
                    let col = self.l1_wt[base + i * 16..base + i * 16 + 16].as_ptr();
                    h = _mm512_add_ps(h, _mm512_mul_ps(v, _mm512_loadu_ps(col)));
                }
            }
            _mm512_storeu_ps(h1.as_mut_ptr(), h);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn sparse_l1_avx2(
        &self,
        acc: &[i16],
        w: usize,
        din: usize,
        base: usize,
        qa: i16,
        inv: f32,
        nz: &[u16],
        h1: &mut [f32; MAX_H],
    ) {
        use std::arch::x86_64::*;
        unsafe {
            let mut h0 = _mm256_loadu_ps(h1.as_ptr());
            let mut h8 = _mm256_loadu_ps(h1.as_ptr().add(8));
            if w % 8 == 0 {
                let mut vals = std::mem::MaybeUninit::<[f32; 2 * MAX_W]>::uninit();
                let vp = vals.as_mut_ptr() as *mut f32;
                let zero = _mm256_setzero_si256();
                let top = _mm256_set1_epi16(qa);
                let invv = _mm256_set1_ps(inv);
                for c in (0..2 * w).step_by(16) {
                    let x = _mm256_loadu_si256(acc.as_ptr().add(c) as *const __m256i);
                    let x = _mm256_min_epi16(_mm256_max_epi16(x, zero), top);
                    let lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(x)));
                    let hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(x)));
                    _mm256_storeu_ps(vp.add(c), _mm256_mul_ps(lo, invv));
                    _mm256_storeu_ps(vp.add(c + 8), _mm256_mul_ps(hi, invv));
                }
                assert!(base + din * 16 <= self.l1_wt.len());
                let wt = self.l1_wt.as_ptr().add(base);
                for &i in nz {
                    let i = i as usize;
                    let v = _mm256_broadcast_ss(&*vp.add(i));
                    let col = wt.add(i * 16);
                    h0 = _mm256_add_ps(h0, _mm256_mul_ps(v, _mm256_loadu_ps(col)));
                    h8 = _mm256_add_ps(h8, _mm256_mul_ps(v, _mm256_loadu_ps(col.add(8))));
                }
            } else {
                for &i in nz {
                    let i = i as usize;
                    let v = _mm256_set1_ps(acc[i].clamp(0, qa) as f32 * inv);
                    let col = self.l1_wt[base + i * 16..base + i * 16 + 16].as_ptr();
                    h0 = _mm256_add_ps(h0, _mm256_mul_ps(v, _mm256_loadu_ps(col)));
                    h8 = _mm256_add_ps(h8, _mm256_mul_ps(v, _mm256_loadu_ps(col.add(8))));
                }
            }
            _mm256_storeu_ps(h1.as_mut_ptr(), h0);
            _mm256_storeu_ps(h1.as_mut_ptr().add(8), h8);
        }
    }

    /// Exact training-parity path (plain f32, allocating): the reference the fast path is measured against.
    pub fn forward_f32(&self, b: &Board, s57: f32) -> f32 {
        if let Some(ref t5) = self.tnn5 {
            return t5.forward_f32(b);
        }
        let (us, nu, them, nt) = nnfeat::both(b, self.groups);
        let w = self.width;
        let mut acc = vec![0f32; 2 * w];
        let mut ps = [0f32; 2];
        let empties = b.empty().count_ones() as usize;
        let net = (empties * self.nets / 50).min(self.nets - 1);
        for (half, (idx, n)) in [(&us, nu), (&them, nt)].into_iter().enumerate() {
            let a = &mut acc[half * w..(half + 1) * w];
            a.copy_from_slice(&self.ftb);
            for &f in &idx[..n] {
                let row = &self.ft[f as usize * w..(f as usize + 1) * w];
                for (x, r) in a.iter_mut().zip(row) {
                    *x += *r;
                }
                ps[half] += self.psqt[f as usize * self.nets + net];
            }
            for x in a.iter_mut() {
                *x = x.clamp(0.0, 1.0);
            }
        }
        // Stockfish pairwise product: each perspective's W clipped values -> W/2 products (first half * second half)
        let x: Vec<f32> = if self.pairwise {
            let h = w / 2;
            let mut v = vec![0f32; w];
            for half in 0..2 {
                let a = &acc[half * w..(half + 1) * w];
                for j in 0..h {
                    v[half * h + j] = a[j] * a[h + j];
                }
            }
            v
        } else {
            acc
        };
        let din = x.len();
        let mut h1 = vec![0f32; self.l1];
        for (j, h) in h1.iter_mut().enumerate() {
            let r = net * self.l1 + j;
            let row = &self.l1_w[r * din..(r + 1) * din];
            let s: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
            *h = (s + self.l1_b[r]).clamp(0.0, 1.0);
        }
        let mut h2 = vec![0f32; self.l2];
        for (j, h) in h2.iter_mut().enumerate() {
            let r = net * self.l2 + j;
            let row = &self.l2_w[r * self.l1..(r + 1) * self.l1];
            let s: f32 = row.iter().zip(&h1).map(|(a, b)| a * b).sum();
            *h = (s + self.l2_b[r]).clamp(0.0, 1.0);
        }
        let o = if self.v2 {
            let k = self.l1 + self.l2;
            let row = &self.out_w[net * k..(net + 1) * k];
            let s1: f32 = row[..self.l1].iter().zip(&h1).map(|(a, b)| a * b).sum();
            let s2: f32 = row[self.l1..].iter().zip(&h2).map(|(a, b)| a * b).sum();
            s1 + s2 + self.out_b[net] + self.s57w[net] * s57
        } else {
            let row = &self.out_w[net * self.l2..(net + 1) * self.l2];
            row.iter().zip(&h2).map(|(a, b)| a * b).sum::<f32>() + self.out_b[net]
        };
        o + 0.5 * (ps[0] - ps[1])
    }

    /// Centipawn-like score from the side to move's view (same scale the training target used: 400 per logit).
    /// `s57_cp` = the S57 tuple eval of `b` in cp (side to move); ignored by v1 nets.
    /// Free the raw float reference arrays (`ft` 28.7 MB + `psqt` 1.8 MB + `l1_w` 256 KB + `l2_w` 32 KB = ~30.8 MB)
    /// once the quantized/transposed fast path is built. Only `forward_f32` / tests need them.
    pub fn drop_f32_reference(&mut self) {
        if let Some(ref mut t5) = self.tnn5 {
            t5.drop_f32_reference();
            return;
        }
        self.ft = Vec::new();
        self.psqt = Vec::new();
        self.l1_w = Vec::new();
        self.l2_w = Vec::new();
    }

    pub fn eval(&self, b: &Board, s57_cp: i32) -> i32 {
        (400.0 * self.forward(b, s57_cp as f32 / 400.0))
            .round()
            .clamp(-30000.0, 30000.0) as i32
    }

    /// Lazy incremental TrackA (T5A1) eval over a per-ply state stack (bench/search
    /// integration, env-gated by callers). Returns None for non-TrackA nets.
    /// Bit-exact vs stateless TrackA int eval (integer accumulator + identical head).
    pub fn eval_t5a_incr(&self, stack: &mut [Option<crate::tnn5::T5aIncrState>], ply: usize, b: &Board) -> Option<(i32, i32)> {
        match self.tnn5.as_ref()? {
            crate::tnn5::Tnn5::TrackA(a) => {
                let (logit, dis) = a.eval_incr_into(stack, ply, b);
                Some(((400.0 * logit).round().clamp(-30000.0, 30000.0) as i32, dis))
            }
            _ => None,
        }
    }

    /// Fast path returning both (eval_cp, dis_cp).
    pub fn eval_with_dis(&self, b: &Board, s57_cp: i32) -> (i32, i32) {
        let (logit, dis_cp) = self.forward_with_dis(b, s57_cp as f32 / 400.0);
        let eval_cp = (400.0 * logit).round().clamp(-30000.0, 30000.0) as i32;
        (eval_cp, dis_cp)
    }

    /// Reference eval through `forward_f32` (training parity).
    pub fn eval_f32(&self, b: &Board, s57_cp: i32) -> i32 {
        (400.0 * self.forward_f32(b, s57_cp as f32 / 400.0))
            .round()
            .clamp(-30000.0, 30000.0) as i32
    }
}

#[allow(dead_code)]
const _ASSERT: () = assert!(MAX_ACTIVE < 256);
