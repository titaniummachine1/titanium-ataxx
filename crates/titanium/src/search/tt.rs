//! Packed 6-way transposition table and 8-way bucketed static-eval cache.

use super::{MATE_BOUND};
use crate::board::Board;

/// Log2 eval-cache slots (2^22 x 8 B = 32 MB default); applied to newly constructed Searchers.
static ECACHE_BITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(22);

// codin-strip
pub fn set_ecache_bits(bits: usize) {
    ECACHE_BITS.store(bits.clamp(10, 26), std::sync::atomic::Ordering::Relaxed);
}

const EC_EMPTY: u64 = 0x8000_0000;
const EC_IMP_BIT: u32 = 1 << 6;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct EcBucket([u64; 8]);

/// 32-bit check: 25 high hash bits | 1 importance bit | 6 empty-count bits.
#[inline(always)]
fn ec_check(hash: u64, empties: u32, imp: u32) -> u32 {
    (((hash >> 39) as u32) << 7) | ((imp & 1) << 6) | (empties & 63)
}

#[inline(always)]
pub fn pack_eval_dis(eval: i32, dis: i32) -> i32 {
    let e = (eval.clamp(-16384, 16383) + 16384) as u32;
    let d = (dis.clamp(0, 16383) as u32) & 0x3FFF;
    let packed = ((d << 15) | e) as i32;
    if packed == i32::MIN { packed + 1 } else { packed }
}

#[inline(always)]
pub fn unpack_eval_dis(packed: i32) -> (i32, i32) {
    let p = packed as u32;
    let e = ((p & 0x7FFF) as i32) - 16384;
    let d = ((p >> 15) & 0x3FFF) as i32;
    (e, d)
}

/// 8-way cache-line-aligned LRU static eval + disagreement cache.
pub(super) struct EvalCache {
    buckets: Box<[EcBucket]>,
    pub(super) act: usize,
}

impl EvalCache {
    pub(super) fn new() -> Self {
        let act = (1usize << ECACHE_BITS.load(std::sync::atomic::Ordering::Relaxed)) / 8;
        EvalCache {
            buckets: vec![EcBucket([EC_EMPTY; 8]); act].into_boxed_slice(),
            act,
        }
    }

    pub(super) fn clear(&mut self) {
        self.buckets.fill(EcBucket([EC_EMPTY; 8]));
    }

    #[inline(always)]
    pub(super) fn slot_ptr(&self, hash: u64) -> *const i8 {
        &self.buckets[(hash as usize) & (self.act - 1)] as *const EcBucket as *const i8
    }

    /// Bucketed probe; a hit promotes the entry to the front of its line (LRU).
    #[inline]
    pub(super) fn get(&mut self, b: &Board) -> Option<i32> {
        let n = self.act;
        let bk = &mut self.buckets[(b.hash as usize) & (n - 1)].0;
        let chk = ec_check(b.hash, b.empty().count_ones(), 0);
        let ext = (((b.hash >> 37) & 3) as u32) << 29;
        for i in 0..8 {
            let x = bk[i];
            if ((x >> 32) as u32 & !EC_IMP_BIT) == chk
                && x as u32 != 0x8000_0000
                && (x as u32 & 0x6000_0000) == ext
            {
                if i > 0 {
                    bk.copy_within(0..i, 1);
                    bk[0] = x;
                }
                return Some(x as i32 | ((x >> 31 & 1) as i32 * !0x1FFF_FFFF));
            }
        }
        None
    }

    /// LRU insert keeping importance bit on victims; dead entries (more empties than `root_empties`) evict first.
    #[inline]
    pub(super) fn put(&mut self, b: &Board, v: i32, root_empties: u32, ec_imp: u32) {
        let n = self.act;
        let bk = &mut self.buckets[(b.hash as usize) & (n - 1)].0;
        let emp = b.empty().count_ones();
        let chk = ec_check(b.hash, emp, ec_imp);
        let victim = (0..8)
            .find(|&i| bk[i] == EC_EMPTY || (((bk[i] >> 32) as u32) & 63) > root_empties)
            .or_else(|| (0..8).rev().find(|&i| (bk[i] >> 32) as u32 & EC_IMP_BIT == 0))
            .unwrap_or(7);
        bk.copy_within(0..victim, 1);
        let ext = (((b.hash >> 37) & 3) as u64) << 29;
        bk[0] = ((chk as u64) << 32) | (v as u32 as u64 & 0x1FFF_FFFF) | ext;
    }
}

pub(super) const FLAG_EXACT: u8 = 1;
pub(super) const FLAG_LOWER: u8 = 2;
pub(super) const FLAG_UPPER: u8 = 3;

const TT_EBYTES: usize = 10;
pub(super) const TT_MAX_WAYS: usize = 6;

/// Packed 10-byte TT entries (6 per 64-byte line + 6x5 extra hash check bits in bytes 60..63).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(super) struct TtBucket([u8; 64]);

#[derive(Clone, Copy)]
pub(super) struct TtE2 {
    pub(super) chk: u32,
    pub(super) score: i32,
    pub(super) code: u16,
    pub(super) depth: u8,
    pub(super) flag: u8,
    pub(super) imp: u8,
    pub(super) age: u8,
    pub(super) empties: u8,
    pub(super) ext: u8,
}

impl TtBucket {
    pub(super) const EMPTY: TtBucket = TtBucket([0u8; 64]);

    #[inline(always)]
    fn ext(&self, i: usize) -> u8 {
        let w = u32::from_le_bytes([self.0[60], self.0[61], self.0[62], self.0[63]]);
        ((w >> (5 * i)) & 31) as u8
    }

    #[inline(always)]
    fn set_ext(&mut self, i: usize, v: u8) {
        let mut w = u32::from_le_bytes([self.0[60], self.0[61], self.0[62], self.0[63]]);
        w = (w & !(31u32 << (5 * i))) | (((v & 31) as u32) << (5 * i));
        self.0[60..64].copy_from_slice(&w.to_le_bytes());
    }

    #[inline(always)]
    pub(super) fn flag(&self, i: usize) -> u8 {
        (self.0[i * TT_EBYTES + 9] >> 2) & 3
    }

    #[inline(always)]
    pub(super) fn chk(&self, i: usize) -> u32 {
        let o = i * TT_EBYTES;
        u32::from_le_bytes([self.0[o], self.0[o + 1], self.0[o + 2], self.0[o + 3]])
    }

    #[inline(always)]
    pub(super) fn empties(&self, i: usize) -> u8 {
        self.0[i * TT_EBYTES + 7] & 63
    }

    #[inline(always)]
    pub(super) fn age(&self, i: usize) -> u8 {
        let o = i * TT_EBYTES;
        (self.0[o + 7] >> 6) | ((self.0[o + 9] >> 6) << 2)
    }

    #[inline(always)]
    pub(super) fn set_age(&mut self, i: usize, age: u8) {
        let o = i * TT_EBYTES;
        self.0[o + 7] = (self.0[o + 7] & 63) | ((age & 3) << 6);
        self.0[o + 9] = (self.0[o + 9] & 0x3F) | (((age >> 2) & 3) << 6);
    }

    #[inline(always)]
    pub(super) fn get(&self, i: usize) -> TtE2 {
        let o = i * TT_EBYTES;
        let b = &self.0;
        TtE2 {
            chk: self.chk(i),
            score: crate::ttcodec::dec_score(i16::from_le_bytes([b[o + 4], b[o + 5]])),
            code: b[o + 8] as u16 | (((b[o + 9] & 3) as u16) << 8),
            depth: b[o + 6],
            flag: (b[o + 9] >> 2) & 3,
            imp: (b[o + 9] >> 4) & 3,
            age: self.age(i),
            empties: b[o + 7] & 63,
            ext: self.ext(i),
        }
    }

    #[inline(always)]
    pub(super) fn set(&mut self, i: usize, e: &TtE2) {
        let o = i * TT_EBYTES;
        let c = e.chk.to_le_bytes();
        let s = crate::ttcodec::enc_score(e.score).to_le_bytes();
        let b = &mut self.0;
        b[o..o + 4].copy_from_slice(&c);
        b[o + 4] = s[0];
        b[o + 5] = s[1];
        b[o + 6] = e.depth;
        b[o + 7] = (e.empties & 63) | ((e.age & 3) << 6);
        b[o + 8] = e.code as u8;
        b[o + 9] = ((e.code >> 8) & 3) as u8
            | ((e.flag & 3) << 2)
            | ((e.imp & 3) << 4)
            | (((e.age >> 2) & 3) << 6);
        self.set_ext(i, e.ext);
    }
}

/// Decoded TT hit.
#[derive(Clone, Copy)]
pub(super) struct TtEntry {
    pub(super) mv: u32,
    pub(super) score: i32,
    pub(super) depth: u8,
    pub(super) flag: u8,
}

/// Ranked 6-way bucketed transposition table.
pub struct Tt {
    pub(super) v2: Box<[TtBucket]>,
    mask: usize,
    pub age: u8,
    /// Root empty-square count (`255` = unset); entries with strictly more empties are unreachable.
    pub root_empties: u8,
}

impl Tt {
    /// Allocate `2^bits / 4` buckets (`bits <= 25`).
    pub fn new(bits: usize) -> Tt {
        let nb = (1usize << bits.min(25)) / 4;
        Tt {
            v2: vec![TtBucket::EMPTY; nb].into_boxed_slice(),
            mask: nb - 1,
            root_empties: 255,
            age: 0,
        }
    }

    pub fn clear(&mut self) {
        self.v2.fill(TtBucket::EMPTY);
        self.age = 0;
    }

    #[inline(always)]
    pub(super) fn slot_ptr(&self, key: u64) -> *const i8 {
        &self.v2[(key as usize) & self.mask] as *const TtBucket as *const i8
    }

    #[inline]
    pub fn step_age(&mut self) {
        self.age = self.age.wrapping_add(1);
    }

    /// Read-only probe (no age touch) for PV reconstruction.
    pub(super) fn peek_move(&self, key: u64, empties: u8) -> u16 {
        let chk = (key >> 32) as u32;
        let ext = ((key >> 27) & 31) as u8;
        let bk = &self.v2[(key as usize) & self.mask];
        (0..TT_MAX_WAYS)
            .find(|&i| bk.flag(i) != 0 && bk.chk(i) == chk && bk.ext(i) == ext && bk.empties(i) == empties)
            .map_or(0, |i| bk.get(i).code)
    }

    /// Probe by `(key, empties)` (`empties == 255` disables empty-count check).
    #[inline]
    pub(super) fn probe_e(&mut self, key: u64, empties: u8) -> Option<TtEntry> {
        let age = self.age & 15;
        let chk = (key >> 32) as u32;
        let ext = ((key >> 27) & 31) as u8;
        let bk = &mut self.v2[(key as usize) & self.mask];
        for i in 0..TT_MAX_WAYS {
            if bk.flag(i) != 0
                && bk.chk(i) == chk
                && bk.ext(i) == ext
                && (empties == 255 || bk.empties(i) == empties)
            {
                bk.set_age(i, age);
                let e = bk.get(i);
                return Some(TtEntry {
                    mv: e.code as u32,
                    score: e.score,
                    depth: e.depth,
                    flag: e.flag,
                });
            }
        }
        None
    }

    /// Ranked replacement store; preserves existing move on fail-low (`FLAG_UPPER`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn store_e(
        &mut self,
        key: u64,
        mv: u32,
        score: i32,
        depth: u8,
        flag: u8,
        empties: u8,
        imp: u8,
    ) {
        let (age, root_empties, mask, ways) = (self.age & 15, self.root_empties, self.mask, TT_MAX_WAYS);
        let bk = &mut self.v2[(key as usize) & mask];
        let chk = (key >> 32) as u32;
        let ext = ((key >> 27) & 31) as u8;
        let mut code = crate::ttcodec::code_of_u32(mv);
        if let Some(i) = (0..ways).find(|&i| {
            bk.flag(i) != 0 && bk.chk(i) == chk && bk.ext(i) == ext && bk.empties(i) == (empties & 63)
        }) {
            if flag == FLAG_UPPER {
                let old = bk.get(i).code;
                if old != 0 && old != crate::ttcodec::PASS_CODE {
                    code = old;
                }
            }
            bk.set(i, &TtE2 { chk, score, code, depth, flag, imp, age, empties, ext });
            return;
        }
        let worth = |i: usize| -> i32 {
            if bk.flag(i) == 0 {
                return i32::MIN;
            }
            if bk.empties(i) > root_empties {
                return i32::MIN + 1;
            }
            let e = bk.get(i);
            let a = (age.wrapping_sub(e.age) & 15).min(4) as i32;
            e.depth as i32 + 4 * e.imp as i32 + if e.score.abs() >= MATE_BOUND { 16 } else { 0 } - 3 * a
        };
        let victim = (0..ways).min_by_key(|&i| worth(i)).unwrap_or(0);
        bk.set(victim, &TtE2 { chk, score, code, depth, flag, imp, age, empties, ext });
    }
}

/// Convert root-relative mate score to node-relative distance before TT storage.
#[inline]
pub(super) fn score_to_tt(score: i32, ply: u32) -> i32 {
    if score >= MATE_BOUND {
        score.saturating_add(ply as i32)
    } else if score <= -MATE_BOUND {
        score.saturating_sub(ply as i32)
    } else {
        score
    }
}

/// Convert node-relative TT mate score back to root-relative score.
#[inline]
pub(super) fn score_from_tt(score: i32, ply: u32) -> i32 {
    if score >= MATE_BOUND {
        score.saturating_sub(ply as i32)
    } else if score <= -MATE_BOUND {
        score.saturating_add(ply as i32)
    } else {
        score
    }
}
