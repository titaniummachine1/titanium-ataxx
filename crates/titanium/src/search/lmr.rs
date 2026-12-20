//! Unified fractional-ply Smart LMR formula and cutoff-only gravity history.

use super::order::hist_key;
use crate::board::Move;
use std::sync::OnceLock;

pub(super) const STAT_HIST_MAX: i32 = 16_384;

/// Zero-policy logit-gap threshold in 1/64-logit units (D3161; env or CLI override for sweep).
static ZERO_POLICY_GAP_64: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(512);

pub fn set_zero_policy_gap(g: i32) {
    ZERO_POLICY_GAP_64.store(g.clamp(64, 512), std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn zero_policy_gap_64() -> i32 {
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(|| {
        if let Ok(v) = std::env::var("TI_ZERO_POL_GAP") {
            if let Ok(g) = v.parse::<i32>() {
                set_zero_policy_gap(g);
            }
        }
    });
    ZERO_POLICY_GAP_64.load(std::sync::atomic::Ordering::Relaxed)
}

fn ln_table() -> &'static [[i32; 64]; 64] {
    static TBL: OnceLock<[[i32; 64]; 64]> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut t = [[0i32; 64]; 64];
        for (d, row) in t.iter_mut().enumerate().skip(1) {
            let ld = (d as f64).ln();
            for (i, slot) in row.iter_mut().enumerate().skip(1) {
                *slot = (64.0 * ld * (i as f64).ln()).round() as i32;
            }
        }
        t
    })
}

#[derive(Clone, Copy)]
pub(super) struct SmartLmrParams {
    pub(super) mode: i32,
    pub(super) base: i32,
    pub(super) div: i32,
    pub(super) half: i32,
    pub(super) pol: i32,
    pub(super) hist: i32,
    pub(super) pv: i32,
    pub(super) imp: i32,
    pub(super) dis: i32,
    pub(super) dsoft: i32,
    pub(super) cap: i32,
}

/// Compute non-negative whole-ply reduction in `1/64`-ply units before shifting.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn smart_reduction(
    p: SmartLmrParams,
    depth: u32,
    move_idx: usize,
    logit_gap_64: i32,
    stat_h: i16,
    is_pv: bool,
    declining: bool,
    node_dis: i32,
    is_killer: bool,
) -> i32 {
    let mut r_fp = if p.mode == 1 {
        let div_eff = p.div.max(1) + depth.saturating_sub(9) as i32 * p.dsoft;
        let base_ln = ln_table()[depth.min(63) as usize][move_idx.min(63)];
        p.base + (base_ln * 100) / div_eff
    } else {
        let i = move_idx as i32;
        p.base + (depth as i32 * 64 * i) / (p.half.max(1) + i)
    };
    r_fp += (logit_gap_64 * p.pol) >> 6;
    r_fp -= (stat_h as i32 * p.hist) >> 13;
    if is_pv {
        r_fp -= p.pv;
    }
    if declining {
        r_fp += p.imp;
    }
    r_fp -= (node_dis * p.dis) >> 8;
    // PUCT uncertainty x prior interaction (Track C3):
    // High node_dis + strong policy prior -> protect/reduce less;
    // Low node_dis + weak policy prior -> reduce harder.
    let dis_pos = (node_dis - 100).clamp(0, 220);
    let prior_pos = (160 - logit_gap_64).clamp(0, 160);
    if dis_pos > 0 && prior_pos > 0 {
        r_fp -= (dis_pos * prior_pos) >> 9;
    }
    let dis_quiet = (100 - node_dis).clamp(0, 100);
    let gap_weak = (logit_gap_64 - 96).clamp(0, 256);
    if dis_quiet > 0 && gap_weak > 0 {
        r_fp += (dis_quiet * gap_weak) >> 9;
    }
    if is_killer {
        r_fp -= 48;
    }
    let mut r = (r_fp >> 6).max(0);
    if p.cap > 0 {
        let max_r = (depth as i32 * p.cap) / 100;
        r = r.min(max_r);
    }
    r
}

/// Bounded Stockfish-style gravity update on quiet/tactical history (`[-STAT_HIST_MAX, STAT_HIST_MAX]`).
#[inline]
pub(super) fn update_stat_hist(
    table: &mut [[[i16; 49]; 49]; 2],
    stm: usize,
    m: Move,
    bonus: i32,
) {
    let (f, t) = hist_key(m);
    let e = &mut table[stm][f][t];
    let cur = *e as i32;
    let b = bonus.clamp(-STAT_HIST_MAX, STAT_HIST_MAX);
    let next = cur + b - (cur * b.abs()) / STAT_HIST_MAX;
    *e = next.clamp(-STAT_HIST_MAX, STAT_HIST_MAX) as i16;
}
