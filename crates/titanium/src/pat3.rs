//! Stateless Border-aware D4-canonical 3x3 pattern extractor (`BorderD4`) for `TNN5`.
//!
//! Orbit decomposition over the 7x7 Ataxx board (ignoring rare blockers; off-board boundary encoded explicitly):
//! - Interior (5x5 = 25 squares): `3^9 = 19,683` states under D4 (8 symm) -> `2,862` exact orbits (`0..2862`)
//! - Edge non-corner (20 squares): `3^6 = 729` states under perp reflection (2 symm) -> `405` exact orbits (`2862..3267`)
//! - Corner (4 squares): `3^4 = 81` states under diag reflection (2 symm) -> `54` exact orbits (`3267..3321`)
//! Total canonical patterns: `3,321` entries. Compact remap tables fit in `40.0 KB` total.

use std::sync::OnceLock;

use crate::board::{bit_of, SIZE, SQUARES};

pub const RAW_PATTERNS: usize = 19_683;
pub const D4_INTERIOR_ORBITS: usize = 2_862;
pub const D4_EDGE_ORBITS: usize = 405;
pub const D4_CORNER_ORBITS: usize = 54;
pub const BORDER_D4_TOTAL: usize = D4_INTERIOR_ORBITS + D4_EDGE_ORBITS + D4_CORNER_ORBITS; // 3321
pub const POOL_REGIONS: usize = 5; // 0: Global(/16), 1: Inner9(/8), 2: Ring16(/8), 3: Edge20(/8), 4: Corner4(/4)
pub const D4_RADII: usize = 6; // (0,0), ortho1, diag1, ortho2, knight, diag2

pub struct BorderD4Tables {
    pub d4_interior_remap: Box<[u16; RAW_PATTERNS]>, // 39.4 KB
    pub edge_canon_map: [u16; 729],                  // 1.46 KB
    pub corner_canon_map: [u16; 81],                 // 162 B
    pub mask3: [u64; SQUARES],
    pub pext_pow3_int: [u16; 512],                   // 1 KB
    pub edge_pext_pow3: [[u16; 64]; 4],              // 512 B: 0=Top, 1=Bottom, 2=Left, 3=Right
    pub corner_pext_pow3: [[u16; 16]; 4],            // 128 B: 0=TL, 1=TR, 2=BL, 3=BR
    pub interior_sqs: [u8; 25],
    pub edge_sqs: [(u8, u8); 20],
    pub corner_sqs: [(u8, u8); 4],
    pub sq_pool_group: [u8; SQUARES],                // 0=Inner9, 1=Ring16, 2=Edge20, 3=Corner4
}

static TABLES: OnceLock<BorderD4Tables> = OnceLock::new();

#[inline]
pub fn tables() -> &'static BorderD4Tables {
    TABLES.get_or_init(build_tables)
}

fn build_tables() -> BorderD4Tables {
    let mut pow3 = [1usize; 9];
    for i in 1..9 {
        pow3[i] = pow3[i - 1] * 3;
    }

    // 1. Interior D4 canonicalization (3^9 = 19,683 -> 2,862 orbits)
    let mut raw_to_min = vec![0usize; RAW_PATTERNS];
    let mut unique_mins = Vec::with_capacity(D4_INTERIOR_ORBITS);
    let d4_coords = |idx: usize, x: i32, y: i32| -> (i32, i32) {
        match idx {
            0 => (x, y),
            1 => (-y, x),
            2 => (-x, -y),
            3 => (y, -x),
            4 => (-x, y),
            5 => (x, -y),
            6 => (y, x),
            _ => (-y, -x),
        }
    };
    for code in 0..RAW_PATTERNS {
        let mut digits = [0usize; 9];
        let mut c = code;
        for d in &mut digits {
            *d = c % 3;
            c /= 3;
        }
        let mut best = usize::MAX;
        for t in 0..8 {
            let mut tc = 0usize;
            for dr in -1..=1i32 {
                for dc in -1..=1i32 {
                    let (nr, nc) = d4_coords(t, dr, dc);
                    let src_k = ((nr + 1) * 3 + (nc + 1)) as usize;
                    let dst_k = ((dr + 1) * 3 + (dc + 1)) as usize;
                    tc += digits[src_k] * pow3[dst_k];
                }
            }
            if tc < best {
                best = tc;
            }
        }
        raw_to_min[code] = best;
        if best == code {
            unique_mins.push(code);
        }
    }
    assert_eq!(unique_mins.len(), D4_INTERIOR_ORBITS);

    let mut min_to_id = vec![0u16; RAW_PATTERNS];
    for (id, &m) in unique_mins.iter().enumerate() {
        min_to_id[m] = id as u16;
    }
    let mut d4_interior_remap = Box::new([0u16; RAW_PATTERNS]);
    for code in 0..RAW_PATTERNS {
        d4_interior_remap[code] = min_to_id[raw_to_min[code]];
    }

    // 2. Edge orbits (3^6 = 729 under perpendicular reflection -> 405 orbits)
    let mut edge_canon_map = [0u16; 729];
    let mut edge_cnt = 0u16;
    let mut edge_seen = [u16::MAX; 729];
    for code in 0..729usize {
        let mut d = [0usize; 6];
        let mut c = code;
        for x in &mut d {
            *x = c % 3;
            c /= 3;
        }
        let refl = d[2] + d[1] * 3 + d[0] * 9 + d[5] * 27 + d[4] * 81 + d[3] * 243;
        let m = code.min(refl);
        if edge_seen[m] == u16::MAX {
            edge_seen[m] = edge_cnt;
            edge_cnt += 1;
        }
        edge_canon_map[code] = D4_INTERIOR_ORBITS as u16 + edge_seen[m];
    }
    assert_eq!(edge_cnt as usize, D4_EDGE_ORBITS);

    // 3. Corner orbits (3^4 = 81 under diagonal reflection -> 54 orbits)
    let mut corner_canon_map = [0u16; 81];
    let mut corner_cnt = 0u16;
    let mut corner_seen = [u16::MAX; 81];
    for code in 0..81usize {
        let mut d = [0usize; 4];
        let mut c = code;
        for x in &mut d {
            *x = c % 3;
            c /= 3;
        }
        let refl = d[0] + d[2] * 3 + d[1] * 9 + d[3] * 27;
        let m = code.min(refl);
        if corner_seen[m] == u16::MAX {
            corner_seen[m] = corner_cnt;
            corner_cnt += 1;
        }
        corner_canon_map[code] = (D4_INTERIOR_ORBITS + D4_EDGE_ORBITS) as u16 + corner_seen[m];
    }
    assert_eq!(corner_cnt as usize, D4_CORNER_ORBITS);

    let mut mask3 = [0u64; SQUARES];
    let mut sq_pool_group = [0u8; SQUARES];
    let mut interior_sqs = [0u8; 25];
    let mut i_cnt = 0usize;
    let mut edge_sqs = [(0u8, 0u8); 20];
    let mut e_cnt = 0usize;
    let mut corner_sqs = [(0u8, 0u8); 4];
    let mut c_cnt = 0usize;

    for sq in 0..SQUARES {
        let r = (sq / SIZE) as i32;
        let c = (sq % SIZE) as i32;
        let mut m = 0u64;
        for dr in -1..=1i32 {
            for dc in -1..=1i32 {
                let nr = r + dr;
                let nc = c + dc;
                if (0..SIZE as i32).contains(&nr) && (0..SIZE as i32).contains(&nc) {
                    m |= bit_of((nr as usize * SIZE + nc as usize) as u8);
                }
            }
        }
        mask3[sq] = m;
        match (r, c) {
            (0, 0) => { corner_sqs[c_cnt] = (sq as u8, 0); c_cnt += 1; }
            (0, 6) => { corner_sqs[c_cnt] = (sq as u8, 1); c_cnt += 1; }
            (6, 0) => { corner_sqs[c_cnt] = (sq as u8, 2); c_cnt += 1; }
            (6, 6) => { corner_sqs[c_cnt] = (sq as u8, 3); c_cnt += 1; }
            (0, _) => { edge_sqs[e_cnt] = (sq as u8, 0); e_cnt += 1; }
            (6, _) => { edge_sqs[e_cnt] = (sq as u8, 1); e_cnt += 1; }
            (_, 0) => { edge_sqs[e_cnt] = (sq as u8, 2); e_cnt += 1; }
            (_, 6) => { edge_sqs[e_cnt] = (sq as u8, 3); e_cnt += 1; }
            _ => { interior_sqs[i_cnt] = sq as u8; i_cnt += 1; }
        }
        let d_center = (r - 3).abs().max((c - 3).abs());
        sq_pool_group[sq] = if (r == 0 || r == 6) && (c == 0 || c == 6) {
            3 // Corner (4)
        } else if r == 0 || r == 6 || c == 0 || c == 6 {
            2 // Edge non-corner (20)
        } else if d_center == 2 {
            1 // Ring2 (16)
        } else {
            0 // Inner 3x3 (9)
        };
    }
    assert_eq!((i_cnt, e_cnt, c_cnt), (25, 20, 4));

    let mut pext_pow3_int = [0u16; 512];
    for bits in 0..512usize {
        let mut sum = 0usize;
        for b in 0..9 {
            if (bits >> b) & 1 != 0 {
                sum += pow3[b];
            }
        }
        pext_pow3_int[bits] = sum as u16;
    }

    let edge_slots_by_dir: [[usize; 6]; 4] = [
        [0, 1, 2, 3, 4, 5],
        [3, 4, 5, 0, 1, 2],
        [0, 3, 1, 4, 2, 5],
        [3, 0, 4, 1, 5, 2],
    ];
    let mut edge_pext_pow3 = [[0u16; 64]; 4];
    for dir in 0..4 {
        for bits in 0..64usize {
            let mut sum = 0usize;
            for b in 0..6 {
                if (bits >> b) & 1 != 0 {
                    sum += pow3[edge_slots_by_dir[dir][b]];
                }
            }
            edge_pext_pow3[dir][bits] = sum as u16;
        }
    }

    let corner_slots_by_dir: [[usize; 4]; 4] = [
        [0, 1, 2, 3],
        [1, 0, 3, 2],
        [2, 3, 0, 1],
        [3, 2, 1, 0],
    ];
    let mut corner_pext_pow3 = [[0u16; 16]; 4];
    for dir in 0..4 {
        for bits in 0..16usize {
            let mut sum = 0usize;
            for b in 0..4 {
                if (bits >> b) & 1 != 0 {
                    sum += pow3[corner_slots_by_dir[dir][b]];
                }
            }
            corner_pext_pow3[dir][bits] = sum as u16;
        }
    }

    BorderD4Tables {
        d4_interior_remap,
        edge_canon_map,
        corner_canon_map,
        mask3,
        pext_pow3_int,
        edge_pext_pow3,
        corner_pext_pow3,
        interior_sqs,
        edge_sqs,
        corner_sqs,
        sq_pool_group,
    }
}

/// Extract all 49 canonical `BorderD4` pattern IDs (`0..3321`) into `out[sq]`.
#[inline]
pub fn extract_49_border_d4(me: u64, opp: u64, out: &mut [u16; SQUARES]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("bmi2") {
        unsafe { extract_49_border_d4_bmi2(me, opp, out) };
        return;
    }
    extract_49_border_d4_scalar(me, opp, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
pub unsafe fn extract_49_border_d4_bmi2(me: u64, opp: u64, out: &mut [u16; SQUARES]) {
    use std::arch::x86_64::_pext_u64;
    let tab = tables();
    // Single-phase (pext -> remap load per square). Interleaved A/B 2026-12-13
    // (tnn5_extract_ab_bench): 77.4 ns vs 118.9 ns for the two-phase
    // raws+remap-prefetch variant — the extra pass/prefetch issue cost more
    // than the remap latency it hid. Two-phase reverted.
    for &sq_u8 in &tab.interior_sqs {
        let sq = sq_u8 as usize;
        let mask = *tab.mask3.get_unchecked(sq);
        let u = _pext_u64(me, mask) as usize;
        let e = _pext_u64(opp, mask) as usize;
        let raw = (*tab.pext_pow3_int.get_unchecked(u) + 2 * *tab.pext_pow3_int.get_unchecked(e)) as usize;
        *out.get_unchecked_mut(sq) = *tab.d4_interior_remap.get_unchecked(raw);
    }
    for &(sq_u8, dir_u8) in &tab.edge_sqs {
        let sq = sq_u8 as usize;
        let dir = dir_u8 as usize;
        let mask = *tab.mask3.get_unchecked(sq);
        let u = _pext_u64(me, mask) as usize;
        let e = _pext_u64(opp, mask) as usize;
        let pt = tab.edge_pext_pow3.get_unchecked(dir);
        let raw = (*pt.get_unchecked(u) + 2 * *pt.get_unchecked(e)) as usize;
        *out.get_unchecked_mut(sq) = *tab.edge_canon_map.get_unchecked(raw);
    }
    for &(sq_u8, dir_u8) in &tab.corner_sqs {
        let sq = sq_u8 as usize;
        let dir = dir_u8 as usize;
        let mask = *tab.mask3.get_unchecked(sq);
        let u = _pext_u64(me, mask) as usize;
        let e = _pext_u64(opp, mask) as usize;
        let pt = tab.corner_pext_pow3.get_unchecked(dir);
        let raw = (*pt.get_unchecked(u) + 2 * *pt.get_unchecked(e)) as usize;
        *out.get_unchecked_mut(sq) = *tab.corner_canon_map.get_unchecked(raw);
    }
}

/// Single-phase BMI2 extract (pext -> remap load per square, no raws buffer,
/// no remap prefetch). A/B reference for `extract_49_border_d4_bmi2`;
/// production dispatch still uses the two-phase version.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
pub unsafe fn extract_49_border_d4_bmi2_single(me: u64, opp: u64, out: &mut [u16; SQUARES]) {
    use std::arch::x86_64::_pext_u64;
    let tab = tables();
    for &sq_u8 in &tab.interior_sqs {
        let sq = sq_u8 as usize;
        let mask = *tab.mask3.get_unchecked(sq);
        let u = _pext_u64(me, mask) as usize;
        let e = _pext_u64(opp, mask) as usize;
        let raw = (*tab.pext_pow3_int.get_unchecked(u) + 2 * *tab.pext_pow3_int.get_unchecked(e)) as usize;
        *out.get_unchecked_mut(sq) = *tab.d4_interior_remap.get_unchecked(raw);
    }
    for &(sq_u8, dir_u8) in &tab.edge_sqs {
        let sq = sq_u8 as usize;
        let dir = dir_u8 as usize;
        let mask = *tab.mask3.get_unchecked(sq);
        let u = _pext_u64(me, mask) as usize;
        let e = _pext_u64(opp, mask) as usize;
        let pt = tab.edge_pext_pow3.get_unchecked(dir);
        let raw = (*pt.get_unchecked(u) + 2 * *pt.get_unchecked(e)) as usize;
        *out.get_unchecked_mut(sq) = *tab.edge_canon_map.get_unchecked(raw);
    }
    for &(sq_u8, dir_u8) in &tab.corner_sqs {
        let sq = sq_u8 as usize;
        let dir = dir_u8 as usize;
        let mask = *tab.mask3.get_unchecked(sq);
        let u = _pext_u64(me, mask) as usize;
        let e = _pext_u64(opp, mask) as usize;
        let pt = tab.corner_pext_pow3.get_unchecked(dir);
        let raw = (*pt.get_unchecked(u) + 2 * *pt.get_unchecked(e)) as usize;
        *out.get_unchecked_mut(sq) = *tab.corner_canon_map.get_unchecked(raw);
    }
}

#[inline]
fn pext_u64_sw(src: u64, mut mask: u64) -> usize {
    let mut res = 0usize;
    let mut bit = 0usize;
    while mask != 0 {
        let lsb = mask.trailing_zeros() as usize;
        res |= (((src >> lsb) & 1) as usize) << bit;
        bit += 1;
        mask &= mask - 1;
    }
    res
}

pub fn extract_49_border_d4_scalar(me: u64, opp: u64, out: &mut [u16; SQUARES]) {
    let tab = tables();
    for &sq_u8 in &tab.interior_sqs {
        let sq = sq_u8 as usize;
        let mask = tab.mask3[sq];
        let u = pext_u64_sw(me, mask);
        let e = pext_u64_sw(opp, mask);
        let raw = (tab.pext_pow3_int[u] + 2 * tab.pext_pow3_int[e]) as usize;
        out[sq] = tab.d4_interior_remap[raw];
    }
    for &(sq_u8, dir_u8) in &tab.edge_sqs {
        let sq = sq_u8 as usize;
        let dir = dir_u8 as usize;
        let mask = tab.mask3[sq];
        let u = pext_u64_sw(me, mask);
        let e = pext_u64_sw(opp, mask);
        let pt = &tab.edge_pext_pow3[dir];
        let raw = (pt[u] + 2 * pt[e]) as usize;
        out[sq] = tab.edge_canon_map[raw];
    }
    for &(sq_u8, dir_u8) in &tab.corner_sqs {
        let sq = sq_u8 as usize;
        let dir = dir_u8 as usize;
        let mask = tab.mask3[sq];
        let u = pext_u64_sw(me, mask);
        let e = pext_u64_sw(opp, mask);
        let pt = &tab.corner_pext_pow3[dir];
        let raw = (pt[u] + 2 * pt[e]) as usize;
        out[sq] = tab.corner_canon_map[raw];
    }
}

/// Absolute-color extraction: Empty=0, White=1, Black=2, independent of side to move.
/// Numerically identical coding to the STM extractor called with (white, black) planes,
/// so untouched squares keep the exact same pattern ID across plies (the precondition
/// for incremental tuple updates; STM-relative ids flip 1<->2 everywhere every ply).
#[inline]
pub fn extract_49_absolute(white: u64, black: u64, out: &mut [u16; SQUARES]) {
    extract_49_border_d4(white, black, out);
}

/// canonical_id -> canonical_id of the color-swapped (1<->2) pattern, per square class.
/// Digit swap commutes with the D4/reflection canonicalizations, so this is well-defined.
pub fn swap_color_table() -> &'static [u16; BORDER_D4_TOTAL] {
    static TAB: OnceLock<[u16; BORDER_D4_TOTAL]> = OnceLock::new();
    TAB.get_or_init(|| {
        fn swap_digits(mut code: usize, digits: usize) -> usize {
            let mut out = 0usize;
            let mut p = 1usize;
            for _ in 0..digits {
                let d = code % 3;
                code /= 3;
                out += (if d == 1 { 2 } else if d == 2 { 1 } else { 0 }) * p;
                p *= 3;
            }
            out
        }
        let t = tables();
        let mut tab = [0u16; BORDER_D4_TOTAL];
        for raw in 0..RAW_PATTERNS {
            let id = t.d4_interior_remap[raw] as usize;
            tab[id] = t.d4_interior_remap[swap_digits(raw, 9)];
        }
        for raw in 0..729 {
            let id = t.edge_canon_map[raw] as usize;
            tab[id] = t.edge_canon_map[swap_digits(raw, 6)];
        }
        for raw in 0..81 {
            let id = t.corner_canon_map[raw] as usize;
            tab[id] = t.corner_canon_map[swap_digits(raw, 4)];
        }
        tab
    })
}

/// Exact D4-equivariant radial adjacency matrices `A[r][dst_sq * 49 + src_sq]` for 5x5 DW conv:
/// r=0: (0,0), r=1: ortho1, r=2: diag1, r=3: ortho2, r=4: knight, r=5: diag2.
pub fn d4_rad_adj() -> [[f32; SQUARES * SQUARES]; D4_RADII] {
    let mut adj = [[0.0f32; SQUARES * SQUARES]; D4_RADII];
    for dst in 0..SQUARES {
        let r0 = (dst / SIZE) as i32;
        let c0 = (dst % SIZE) as i32;
        for src in 0..SQUARES {
            let dr = ((src / SIZE) as i32 - r0).abs();
            let dc = ((src % SIZE) as i32 - c0).abs();
            let (lo, hi) = (dr.min(dc), dr.max(dc));
            let rad = match (lo, hi) {
                (0, 0) => Some(0),
                (0, 1) => Some(1),
                (1, 1) => Some(2),
                (0, 2) => Some(3),
                (1, 2) => Some(4),
                (2, 2) => Some(5),
                _ => None,
            };
            if let Some(r) = rad {
                adj[r][dst * SQUARES + src] = 1.0;
            }
        }
    }
    adj
}

/// Fixed 5-region D4-invariant pooling matrix `P[region * 49 + sq]` (row-major 5x49) with power-of-2 scales:
/// region 0: Global/16, 1: Inner9/8, 2: Ring16/8, 3: Edge20/8, 4: Corner4/4.
pub fn pool_mat_row_major() -> [f32; POOL_REGIONS * SQUARES] {
    let tab = tables();
    let mut p = [0.0f32; POOL_REGIONS * SQUARES];
    let scales = [1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 4.0];
    for sq in 0..SQUARES {
        p[sq] = 1.0 / 16.0;
        let g = tab.sq_pool_group[sq] as usize;
        p[(1 + g) * SQUARES + sq] = scales[g];
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transform_sq(sq: usize, mode: usize) -> usize {
        let (r, c) = (sq / 7, sq % 7);
        let (r, c) = if mode & 4 != 0 { (c, r) } else { (r, c) };
        let (r, c) = match mode & 3 {
            0 => (r, c),
            1 => (c, 6 - r),
            2 => (6 - r, 6 - c),
            _ => (6 - c, r),
        };
        r * 7 + c
    }

    fn transform_bb(mut bb: u64, mode: usize) -> u64 {
        let mut out = 0u64;
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            out |= 1u64 << transform_sq(sq, mode);
        }
        out
    }

    #[test]
    fn border_d4_bmi2_matches_scalar_and_is_d4_invariant() {
        let tab = tables();
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut a = [0u16; SQUARES];
        let mut b = [0u16; SQUARES];
        let mut m = [0u16; SQUARES];
        for _ in 0..300 {
            let raw0 = next();
            let raw1 = next();
            let o0 = raw0 & ((1u64 << 49) - 1);
            let o1 = (raw1 & ((1u64 << 49) - 1)) & !o0;
            extract_49_border_d4(o0, o1, &mut a);
            extract_49_border_d4_scalar(o0, o1, &mut b);
            assert_eq!(a, b);
            for sq in 0..SQUARES {
                assert!((a[sq] as usize) < BORDER_D4_TOTAL);
            }
            for mode in 1..8usize {
                let t0 = transform_bb(o0, mode);
                let t1 = transform_bb(o1, mode);
                extract_49_border_d4(t0, t1, &mut m);
                for sq in 0..SQUARES {
                    let tsq = transform_sq(sq, mode);
                    assert_eq!(m[tsq], a[sq], "sq {sq} mode {mode}");
                    assert_eq!(tab.sq_pool_group[tsq], tab.sq_pool_group[sq]);
                }
            }
        }
    }

    #[test]
    fn d4_rad_adj_is_equivariant() {
        let adj = d4_rad_adj();
        for mode in 0..8 {
            for r in 0..D4_RADII {
                for dst in 0..SQUARES {
                    let tdst = transform_sq(dst, mode);
                    for src in 0..SQUARES {
                        let tsrc = transform_sq(src, mode);
                        assert_eq!(adj[r][tdst * SQUARES + tsrc], adj[r][dst * SQUARES + src]);
                    }
                }
            }
        }
    }
}
