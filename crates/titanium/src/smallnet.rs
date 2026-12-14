//! D1303 (user: "try to gate it"): the futility small net, ZX design. A lower bound on the big NNUE's eval of a search CHILD
//! (pinball loss at a low quantile, hub `ti train snarch` w2+zx, trained from the Zataxx net): the big net's child eval is below
//! it on only ~tau of the calls. The futility step prunes a move without the big net when it is pruned even at this bound.
//!
//! Shape = Zataxx's net: 36 overlapping 2x2 windows over the 7x7 board, each window one of 3^4 = 81 states (empty / side to
//! move / other), 2916 one-hot rows, ONE accumulator of W = 256 (the child's side to move's view), SCReLU, no hidden layer,
//! a per-bucket (32 empties buckets, each NNUE bucket split in two, D1314/D1317) linear output, plus per-bucket skips of the parent's static eval and the child's hand
//! eval. Blockers are ignored (as in the trained model). Layout "TSN2" (see `parse`); the weights are compiled in.
//!
//! Integer inference (QA 255): accumulator = bias + sum of 36 rows (i16), c = clamp(acc, 0, 255), s = (c*c) >> 1 (0..32512),
//! out = sum s * zo_q (zo_q = output weight * 256) / (255 * 255 * 128). The parent's node keeps ONE accumulator, the view
//! of the CHILDREN's side to move (the parent's opponent as "us"); a child's accumulator is that one with the windows the
//! move changed swapped (2 row ops per changed window) -- exactly the incremental form the speed bench measured.

pub const NB: usize = 32;
pub const W: usize = 256;
const NWIN: usize = 36;
const WSTATES: usize = 81;
const NROWS: usize = NWIN * WSTATES;
/// integer scale of the output term: 255 * 255 / 2 (the c*c >> 1) * 256 (zo_q)
const OUT_DIV: f32 = 255.0 * 255.0 * 128.0;

static BLOB: &[u8] = include_bytes!("../../../data/nnue/fut_small.tsn");

/// The compiled-in blob (identity checks in config.rs).
pub fn blob() -> &'static [u8] {
    BLOB
}

/// The accumulator of the children's side to move (one per search node, built lazily).
pub type Acc = [i16; W];

pub struct SmallNet {
    /// [row][W] feature rows (weight * 255, i16)
    ft: Vec<i16>,
    fb: [i16; W],
    /// per bucket output weights * 256
    zo: Vec<[i16; W]>,
    ob: [f32; NB],
    skip: [[f32; NB]; 2],
    /// TSN3 dual-bound calibration offsets in cp, per bucket (zero for TSN2):
    /// calibrated_lo = base_bound + off_lo, calibrated_hi = base_bound + off_hi.
    pub off_lo: [f32; NB],
    pub off_hi: [f32; NB],
    /// 4-bit side-to-move pattern << 4 | 4-bit other pattern -> window state code (0..81)
    code: [u16; 256],
    /// the windows (bit w) that contain each square
    sq_win: [u64; 49],
}

#[inline(always)]
fn win_off(w: usize) -> usize {
    7 * (w / 6) + (w % 6)
}

/// The 4 squares of a window (a, a+1, a+7, a+8) of a bitboard as a 4-bit pattern.
#[inline(always)]
fn pat4(bb: u64, off: usize) -> usize {
    let x = bb >> off;
    ((x & 3) | ((x >> 5) & 0b1100)) as usize
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_row_avx2(a: &mut Acc, r: &[i16]) {
    use std::arch::x86_64::*;
    for v in 0..W / 16 {
        let av = _mm256_loadu_si256(a.as_ptr().add(v * 16) as *const __m256i);
        let rv = _mm256_loadu_si256(r.as_ptr().add(v * 16) as *const __m256i);
        _mm256_storeu_si256(a.as_mut_ptr().add(v * 16) as *mut __m256i, _mm256_add_epi16(av, rv));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn subadd_row_avx2(a: &mut Acc, old: &[i16], new: &[i16]) {
    use std::arch::x86_64::*;
    for v in 0..W / 16 {
        let av = _mm256_loadu_si256(a.as_ptr().add(v * 16) as *const __m256i);
        let ov = _mm256_loadu_si256(old.as_ptr().add(v * 16) as *const __m256i);
        let nv = _mm256_loadu_si256(new.as_ptr().add(v * 16) as *const __m256i);
        let r = _mm256_add_epi16(_mm256_sub_epi16(av, ov), nv);
        _mm256_storeu_si256(a.as_mut_ptr().add(v * 16) as *mut __m256i, r);
    }
}

impl SmallNet {
    /// The compiled-in net.
    pub fn builtin() -> SmallNet {
        SmallNet::parse(BLOB).expect("compiled-in fut_small.tsn is malformed")
    }

    /// "TSN2": magic, NB u32, W u32, ft i16[2916*W], fb i16[W], zo i16[NB*W], ob f32[NB], skip f32[2*NB] (little endian).
    /// "TSN3": TSN2 layout with magic TSN3 + off_lo f32[NB] + off_hi f32[NB] (cp) appended.
    pub fn parse(d: &[u8]) -> Result<SmallNet, String> {
        let is3 = d.len() >= 4 && &d[..4] == b"TSN3";
        if d.len() < 12 || !is3 && &d[..4] != b"TSN2" {
            return Err("not a TSN2/TSN3 file".into());
        }
        let u = |i: usize| u32::from_le_bytes(d[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        if (u(0), u(1)) != (NB, W) {
            return Err(format!("small net is {}x{}, this engine is built for {NB}x{W}", u(0), u(1)));
        }
        let want2 = 12 + 2 * (NROWS * W + W + NB * W) + 4 * (NB + 2 * NB);
        let want = if is3 { want2 + 8 * NB } else { want2 };
        if d.len() != want {
            return Err(format!("small net has {} bytes, expected {want}", d.len()));
        }
        let mut p = 12;
        let mut i16s = |n: usize| -> Vec<i16> {
            let v = d[p..p + 2 * n].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
            p += 2 * n;
            v
        };
        let ft = i16s(NROWS * W);
        let fbv = i16s(W);
        let zov = i16s(NB * W);
        let f32s = |from: usize, n: usize| -> Vec<f32> { d[from..from + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        let fstart = 12 + 2 * (NROWS * W + W + NB * W);
        let obv = f32s(fstart, NB);
        let skv = f32s(fstart + 4 * NB, 2 * NB);
        let mut fb = [0i16; W];
        fb.copy_from_slice(&fbv);
        let mut zo = vec![[0i16; W]; NB];
        for bk in 0..NB {
            zo[bk].copy_from_slice(&zov[bk * W..(bk + 1) * W]);
        }
        let mut ob = [0f32; NB];
        ob.copy_from_slice(&obv);
        let mut skip = [[0f32; NB]; 2];
        skip[0].copy_from_slice(&skv[..NB]);
        skip[1].copy_from_slice(&skv[NB..]);
        let (mut off_lo, mut off_hi) = ([0f32; NB], [0f32; NB]);
        if is3 {
            let lov = f32s(fstart + 12 * NB, NB);
            let hiv = f32s(fstart + 16 * NB, NB);
            off_lo.copy_from_slice(&lov);
            off_hi.copy_from_slice(&hiv);
        }
        let mut code = [0u16; 256];
        for (idx, c) in code.iter_mut().enumerate() {
            let (us, them) = (idx >> 4, idx & 15);
            let mut v = 0;
            let mut pw = 1;
            for k in 0..4 {
                v += ((us >> k & 1) + 2 * (them >> k & 1)) * pw;
                pw *= 3;
            }
            *c = v as u16;
        }
        let mut sq_win = [0u64; 49];
        for (sq, m) in sq_win.iter_mut().enumerate() {
            let (r, c) = (sq / 7, sq % 7);
            for i in r.saturating_sub(1)..=r.min(5) {
                for j in c.saturating_sub(1)..=c.min(5) {
                    if i <= 5 && j <= 5 && (i == r || i + 1 == r) && (j == c || j + 1 == c) {
                        *m |= 1u64 << (6 * i + j);
                    }
                }
            }
        }
        Ok(SmallNet { ft, fb, zo, ob, skip, off_lo, off_hi, code, sq_win })
    }

    #[inline(always)]
    fn row(&self, w: usize, us: u64, them: u64) -> &[i16] {
        let off = win_off(w);
        let idx = w * WSTATES + self.code[pat4(us, off) << 4 | pat4(them, off)] as usize;
        &self.ft[idx * W..(idx + 1) * W]
    }

    /// The accumulator of the parent's CHILDREN: the view of the parent's opponent (= the child's side to move), built
    /// once per node from the parent's stones (`p_own` = the parent's side to move, `p_opp` the other side).
    pub fn parent_acc(&self, p_own: u64, p_opp: u64) -> Acc {
        let mut a = self.fb;
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            for w in 0..NWIN {
                let r = self.row(w, p_opp, p_own);
                unsafe { add_row_avx2(&mut a, r) };
            }
            return a;
        }
        for w in 0..NWIN {
            let r = self.row(w, p_opp, p_own);
            for j in 0..W {
                a[j] = a[j].wrapping_add(r[j]);
            }
        }
        a
    }

    /// Bound on the big net's eval of a child, in cp from the child's side to move. `parent` = `parent_acc` of the parent,
    /// `p_own`/`p_opp` the parent's stones, `c_own`/`c_opp` the child's side to move's / the other side's stones after the
    /// move, `empties` of the child, `parent_cp` the parent's static eval (parent's view), `hand_cp` the child's hand eval.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn child_bound(&self, parent: &Acc, p_own: u64, p_opp: u64, c_own: u64, c_opp: u64, empties: u32, parent_cp: i32, hand_cp: i32) -> i32 {
        let a = self.child_acc(parent, p_own, p_opp, c_own, c_opp);
        self.child_bound_dual_acc(&a, empties, parent_cp, hand_cp).0
    }

    /// Calibrated dual bounds (child view cp): (lo, hi) = base bound + per-bucket
    /// TSN3 offsets. For TSN2 nets offsets are zero (legacy single bound).
    #[inline]
    pub fn child_bound_dual(&self, parent: &Acc, p_own: u64, p_opp: u64, c_own: u64, c_opp: u64, empties: u32, parent_cp: i32, hand_cp: i32) -> (i32, i32) {
        let a = self.child_acc(parent, p_own, p_opp, c_own, c_opp);
        self.child_bound_dual_acc(&a, empties, parent_cp, hand_cp)
    }

    #[inline(always)]
    pub fn child_bound_dual_acc(&self, a: &Acc, empties: u32, parent_cp: i32, hand_cp: i32) -> (i32, i32) {
        let bk = (empties as usize * NB / 50).min(NB - 1);
        let base = self.bound_acc(a, empties, parent_cp, hand_cp);
        (
            base + self.off_lo[bk].round() as i32,
            base + self.off_hi[bk].round() as i32,
        )
    }

    /// Serialize as TSN3 (TSN2 body + dual offset tables, cp units).
    pub fn to_bytes3(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + 2 * (NROWS * W + W + NB * W) + 4 * (NB + 2 * NB + 2 * NB));
        out.extend_from_slice(b"TSN3");
        out.extend_from_slice(&(NB as u32).to_le_bytes());
        out.extend_from_slice(&(W as u32).to_le_bytes());
        for v in &self.ft {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.fb {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for bk in 0..NB {
            for v in &self.zo[bk] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for v in &self.ob {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for row in &self.skip {
            for v in row {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for v in &self.off_lo {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.off_hi {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// The child's accumulator: the parent's (children's view) with the windows the move touched swapped.
    #[inline]
    pub fn child_acc(&self, parent: &Acc, p_own: u64, p_opp: u64, c_own: u64, c_opp: u64) -> Acc {
        // before the move the child's side to move (= the parent's opponent) owns p_opp, the other side p_own
        let chg = (p_opp ^ c_own) | (p_own ^ c_opp);
        let mut wm = 0u64;
        let mut bb = chg;
        while bb != 0 {
            wm |= self.sq_win[bb.trailing_zeros() as usize];
            bb &= bb - 1;
        }
        let mut a = *parent;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        while wm != 0 {
            let w = wm.trailing_zeros() as usize;
            wm &= wm - 1;
            let (old, new) = (self.row(w, p_opp, p_own), self.row(w, c_own, c_opp));
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { subadd_row_avx2(&mut a, old, new) };
                continue;
            }
            for j in 0..W {
                a[j] = a[j].wrapping_sub(old[j]).wrapping_add(new[j]);
            }
        }
        a
    }

    /// Full accumulator of a position from its own side to move's view (`own` = the side to move's stones).
    pub fn acc(&self, own: u64, opp: u64) -> Acc {
        self.parent_acc(opp, own)
    }

    /// Head on a ready accumulator.
    #[inline(always)]
    pub fn bound_acc(&self, a: &Acc, empties: u32, parent_cp: i32, hand_cp: i32) -> i32 {
        let bk = (empties as usize * NB / 50).min(NB - 1);
        let sum = self.out_sum(a, bk);
        let y = self.ob[bk] + sum as f32 / OUT_DIV + self.skip[0][bk] * (parent_cp as f32 / 400.0) + self.skip[1][bk] * (hand_cp as f32 / 400.0);
        (400.0 * y).round().clamp(-30000.0, 30000.0) as i32
    }

    /// sum_j ((clamp(a_j, 0, 255)^2) >> 1) * zo_q[bk][j] in i32 (the reference implementation, always compiled).
    pub fn out_sum_scalar(&self, a: &Acc, bk: usize) -> i32 {
        let zo = &self.zo[bk];
        let mut s = 0i32;
        for j in 0..W {
            let c = a[j].clamp(0, 255) as i32;
            s += ((c * c) >> 1) * zo[j] as i32;
        }
        s
    }

    #[inline(always)]
    fn out_sum(&self, a: &Acc, bk: usize) -> i32 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            // SAFETY: compiled only with AVX2; all loads are inside the fixed-size arrays (W = 256 = 16 vectors of 16 i16).
            unsafe {
                let (zero, qa) = (_mm256_setzero_si256(), _mm256_set1_epi16(255));
                let mut sum = _mm256_setzero_si256();
                let z = self.zo[bk].as_ptr();
                for v in 0..W / 16 {
                    let x = _mm256_loadu_si256(a.as_ptr().add(v * 16) as *const __m256i);
                    let c = _mm256_min_epi16(_mm256_max_epi16(x, zero), qa);
                    let s = _mm256_srli_epi16(_mm256_mullo_epi16(c, c), 1);
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(s, _mm256_loadu_si256(z.add(v * 16) as *const __m256i)));
                }
                let lo = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
                let lo = _mm_hadd_epi32(lo, lo);
                let lo = _mm_hadd_epi32(lo, lo);
                _mm_cvtsi128_si32(lo)
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            self.out_sum_scalar(a, bk)
        }
    }

    /// Bound on the big net's eval of a position-as-child (full refresh): `own` / `opp` = the child's side to move's / the
    /// other side's stones.
    pub fn bound(&self, own: u64, opp: u64, _blk: u64, parent_cp: i32, hand_cp: i32) -> i32 {
        let a = self.acc(own, opp);
        self.bound_acc(&a, 49 - (own | opp | _blk).count_ones(), parent_cp, hand_cp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Board, MoveList};

    /// A deterministic random net (the cost and the arithmetic do not depend on trained values).
    fn random_net() -> SmallNet {
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut r = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut b = Vec::new();
        b.extend_from_slice(b"TSN2");
        b.extend_from_slice(&(NB as u32).to_le_bytes());
        b.extend_from_slice(&(W as u32).to_le_bytes());
        for _ in 0..NROWS * W + W {
            b.extend_from_slice(&((r() % 41) as i16 - 20).to_le_bytes());
        }
        for _ in 0..NB * W {
            b.extend_from_slice(&((r() % 200) as i16 - 100).to_le_bytes());
        }
        for k in 0..NB {
            b.extend_from_slice(&(0.01f32 * k as f32).to_le_bytes());
        }
        for k in 0..2 * NB {
            b.extend_from_slice(&(0.1f32 * (k % 3) as f32).to_le_bytes());
        }
        SmallNet::parse(&b).unwrap()
    }

    /// The incremental child accumulator equals a full refresh of the child, on every legal move of random games; the AVX2
    /// head equals the scalar reference; the integer head matches an f64 evaluation of the same dequantised net.
    #[test]
    fn child_acc_matches_refresh() {
        let net = random_net();
        let mut b = Board::start();
        let mut seed = 12345u64;
        let mut checked = 0;
        for _ in 0..160 {
            let mut list = MoveList::new();
            b.legal_moves_dedup_into(&mut list);
            if list.is_empty() || b.game_over() {
                b = Board::start();
                continue;
            }
            let bt = b.turn as usize;
            let pa = net.parent_acc(b.occ[bt], b.occ[1 - bt]);
            for i in 0..list.len() {
                let c = b.make(list.move_at(i));
                let ct = c.turn as usize;
                let inc = net.child_acc(&pa, b.occ[bt], b.occ[1 - bt], c.occ[ct], c.occ[1 - ct]);
                let full = net.acc(c.occ[ct], c.occ[1 - ct]);
                assert_eq!(inc, full, "incremental child accumulator != full refresh");
                let e = c.empty().count_ones();
                let bk = (e as usize * NB / 50).min(NB - 1);
                assert_eq!(net.out_sum(&inc, bk), net.out_sum_scalar(&inc, bk));
                let direct = net.child_bound(&pa, b.occ[bt], b.occ[1 - bt], c.occ[ct], c.occ[1 - ct], e, 123, -45);
                assert_eq!(direct, net.bound_acc(&inc, e, 123, -45));
                // f64 reference of the same dequantised weights
                let mut y = net.ob[bk] as f64 + net.skip[0][bk] as f64 * 123.0 / 400.0 + net.skip[1][bk] as f64 * -45.0 / 400.0;
                for j in 0..W {
                    let cc = (inc[j].clamp(0, 255) as f64) / 255.0;
                    y += net.zo[bk][j] as f64 / 256.0 * cc * cc;
                }
                assert!((direct as f64 - 400.0 * y).abs() <= 1.0, "bound {direct} vs f64 {}", 400.0 * y);
                checked += 1;
            }
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            b = b.make(list.move_at((seed >> 33) as usize % list.len()));
        }
        assert!(checked > 1000);
    }

    #[test]
    fn window_codes_are_zataxx() {
        let net = random_net();
        // a1 (bit 0) = side to move's stone, b1 (bit 1) = other side's: window (0,0) pattern us 0b0001, them 0b0010 -> 1 + 2*3
        assert_eq!(net.code[(pat4(1, 0) << 4) | pat4(2, 0)], 1 + 2 * 3);
        // the square a2 (bit 7) is the third square of window (0,0): digit weight 9
        assert_eq!(net.code[(pat4(1 << 7, 0) << 4) | pat4(0, 0)], 9);
        // every square sits in 1..=4 windows, the corner in exactly one
        assert_eq!(net.sq_win[0].count_ones(), 1);
        assert_eq!(net.sq_win[24].count_ones(), 4);
    }

    /// Calibration measurement: bundled SmallNet bound residuals vs the
    /// exported t5b3p_routea1 big net on strided phoenix rows (random legal
    /// move per row). Prints per-bucket residual quantiles (big - bound):
    /// the q02/q98 are the dual-bound offset candidates.
    #[test]
    #[ignore]
    fn smallnet_calibration_bench() {
        use std::io::{Read, Seek, SeekFrom};
        let nn = crate::nnue::Nnue::load(r"C:\gitProjects\titanium-ataxx\data\nnue\t5b3p_routea1.tnn").unwrap();
        let sn = SmallNet::builtin();
        let mut f = std::fs::File::open(r"C:\gitProjects\titanium-ataxx\data\gen_phoenix\phoenix_55m_train.tdat").unwrap();
        let total = (f.metadata().unwrap().len() / 48) as usize;
        let target = 60_000usize;
        let stride = (total / target).max(1);
        let mut res: Vec<Vec<i32>> = vec![Vec::new(); NB];
        let mut rec = [0u8; 48];
        let (mut done, mut idx) = (0usize, 0usize);
        while done < target && idx * stride < total {
            f.seek(SeekFrom::Start((idx * stride * 48) as u64)).unwrap();
            f.read_exact(&mut rec).unwrap();
            idx += 1;
            let label_cp = f32::from_le_bytes(rec[20..24].try_into().unwrap());
            if !label_cp.is_finite() || label_cp.abs() >= 98_000.0 {
                continue;
            }
            let occ0 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            let occ1 = u64::from_le_bytes(rec[8..16].try_into().unwrap());
            let b = Board::from_occ(occ0, occ1, 0, rec[40]);
            let mut list = MoveList::new();
            b.legal_moves_dedup_into(&mut list);
            if list.is_empty() {
                continue;
            }
            let mut s = (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let m = list.move_at((s % list.len() as u64) as usize);
            if m.is_pass() {
                continue;
            }
            let child = b.make(m);
            let bt = b.turn as usize;
            let ct = child.turn as usize;
            let parent_cp = nn.eval_with_dis(&b, 0).0;
            let hand = crate::search::evaluate(&child, None, false);
            let pa = sn.parent_acc(b.occ[bt], b.occ[1 - bt]);
            let lo = sn.child_bound(
                &pa,
                b.occ[bt],
                b.occ[1 - bt],
                child.occ[ct],
                child.occ[1 - ct],
                child.empty().count_ones(),
                parent_cp,
                hand,
            );
            let big = nn.eval_with_dis(&child, 0).0;
            if big.abs() > 8000 {
                continue;
            }
            let bk = ((child.empty().count_ones() as usize) * NB / 50).min(NB - 1);
            res[bk].push(big - lo);
            done += 1;
        }
        let q = |v: &[i32], p: f64| -> i32 {
            if v.is_empty() {
                0
            } else {
                v[(((p * (v.len() as f64 - 1.0)).round()) as usize).min(v.len() - 1)]
            }
        };
        let mut all: Vec<i32> = res.iter().flatten().cloned().collect();
        all.sort();
        let viol = all.iter().filter(|&&r| r < 0).count() as f64 / all.len().max(1) as f64;
        println!("calibration rows={done} (skipped proof rows)");
        println!(
            "ALL n={} mean={:.1} q01={} q02={} q05={} q50={} q95={} q98={} q99={} frac(big<lo)={:.3}",
            all.len(),
            all.iter().sum::<i32>() as f64 / all.len().max(1) as f64,
            q(&all, 0.01), q(&all, 0.02), q(&all, 0.05), q(&all, 0.50),
            q(&all, 0.95), q(&all, 0.98), q(&all, 0.99), viol
        );
        for bk in 0..NB {
            let v = &mut res[bk];
            if v.len() < 50 {
                continue;
            }
            v.sort();
            let viol = v.iter().filter(|&&r| r < 0).count() as f64 / v.len() as f64;
            println!(
                "bk{bk:2} n={:5} mean={:7.1} q02={:6} q50={:6} q98={:6} viol={:.3}",
                v.len(),
                v.iter().sum::<i32>() as f64 / v.len() as f64,
                q(v, 0.02), q(v, 0.50), q(v, 0.98), viol
            );
        }

        // ---- fit dual offsets (q02/q98 per bucket; sparse buckets filled
        // from the nearest populated neighbour), validate, write TSN3.
        let mut off_lo = [0f32; NB];
        let mut off_hi = [0f32; NB];
        let mut have = [false; NB];
        for bk in 0..NB {
            if res[bk].len() >= 200 {
                res[bk].sort();
                off_lo[bk] = q(&res[bk], 0.02) as f32;
                off_hi[bk] = q(&res[bk], 0.98) as f32;
                have[bk] = true;
            }
        }
        for bk in 0..NB {
            if !have[bk] {
                let mut src: Option<usize> = None;
                for d in 1..NB {
                    if bk >= d && have[bk - d] {
                        src = Some(bk - d);
                        break;
                    }
                    if bk + d < NB && have[bk + d] {
                        src = Some(bk + d);
                        break;
                    }
                }
                if let Some(s) = src {
                    off_lo[bk] = off_lo[s];
                    off_hi[bk] = off_hi[s];
                }
            }
        }
        let (mut viol2, mut tot2) = (0usize, 0usize);
        for bk in 0..NB {
            for &r in &res[bk] {
                tot2 += 1;
                if (r as f32) < off_lo[bk] {
                    viol2 += 1;
                }
            }
        }
        println!("fit: in-sample viol with calibrated lo = {:.4} (target ~0.02)", viol2 as f64 / tot2.max(1) as f64);
        for bk in 0..NB {
            println!(
                "off bk{bk:2} n={:5} lo={:7.1} hi={:7.1} {}",
                res[bk].len(),
                off_lo[bk],
                off_hi[bk],
                if have[bk] { "" } else { "(filled)" }
            );
        }
        let mut sn2 = SmallNet::parse(blob()).unwrap();
        sn2.off_lo = off_lo;
        sn2.off_hi = off_hi;
        let out_path = std::env::var("CAL_OUT")
            .unwrap_or_else(|_| r"C:\gitProjects\mainpromo-ataxx\data\nnue\fut_small_t5b3p.tsn".to_string());
        let bytes = sn2.to_bytes3();
        // round-trip check through the parser before writing
        let back = SmallNet::parse(&bytes).unwrap();
        assert_eq!(back.off_lo, off_lo);
        assert_eq!(back.off_hi, off_hi);
        std::fs::write(&out_path, &bytes).unwrap();
        println!("wrote TSN3 {} ({} B)", out_path, bytes.len());
    }
}
