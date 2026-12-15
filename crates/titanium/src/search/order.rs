//! Fused move generation, heuristic/policy move scoring, killers, and history tables.

use super::MAX_PLY;
use crate::board::{reach_union, Board, Move, MoveList, RING1, RING2};

pub(super) const ORD_TT: i32 = i32::MAX / 2;
pub(super) const ORD_KILLER: i32 = 100_000;
pub(super) const ORD_CAPTURE_UNIT: i32 = 1000;
pub(super) const ORD_CLONE_BONUS: i32 = 500;
pub(super) const ORD_JUMP_PEN: i32 = 500;
pub(super) const ORD_JUMP_CONN: i32 = 250;
const ORD_HISTORY_MAX: i32 = 90_000;

pub(super) const HIST_SCALE: i32 = 24;
pub(super) const HIST_MAX: i32 = 107_000 * HIST_SCALE;
const ORD_HIST_FULL: i32 = 2 * ORD_CAPTURE_UNIT;
pub(super) const HIST_DIV: i32 = HIST_MAX / ORD_HIST_FULL;
const _: () = assert!(HIST_MAX % ORD_HIST_FULL == 0);
const _: () = assert!(ORD_HISTORY_MAX + 8 * ORD_CAPTURE_UNIT + ORD_CLONE_BONUS < ORD_KILLER);
const _: () = assert!(ORD_KILLER < ORD_TT);

pub(super) type History = [[[i32; 49]; 49]; 2];

/// Clone killers key by destination `(to, to)` since any adjacent origin reaches the same child position.
#[inline]
pub(super) fn kill_key(m: Move) -> u32 {
    if m.is_clone() {
        ((m.to as u32) << 8) | m.to as u32
    } else {
        m.to_u32()
    }
}

#[inline]
pub(super) fn hist_key(m: Move) -> (usize, usize) {
    if m.is_clone() {
        (m.to as usize, m.to as usize)
    } else {
        (m.from as usize, m.to as usize)
    }
}

/// Generate legal moves into `list` and score them for lazy argmax selection (`pop_best`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn gen_and_score_into<const SKIP_TT: bool, const HAS_POLICY: bool>(
    b: &Board,
    list: &mut MoveList,
    tt_mv: u32,
    ply: u32,
    killers: &[(u32, u32); MAX_PLY],
    history: &History,
    cont: Option<(&[[i16; 49]; 49], u8, i32)>,
    pol: Option<(&crate::policy::Head, f32)>,
) {
    use std::mem::MaybeUninit;

    list.clear();
    let me = b.me();
    let opp = b.opp();
    let empty = b.empty();
    let mut targets = reach_union(me) & empty;
    let (k1, k2) = killers[ply as usize];
    let hist = &history[b.turn as usize];
    let cont_row = cont.and_then(|(ct, prev_to, w)| {
        if w > 0 && prev_to < 49 {
            Some((&ct[prev_to as usize], w))
        } else {
            None
        }
    });
    let mut tt_index = usize::MAX;

    let mut orig_valid: u64 = 0;
    let mut orig_conn = [MaybeUninit::<i32>::uninit(); 49];
    let mut orig_z = [MaybeUninit::<f32>::uninit(); 49];

    while targets != 0 {
        let to = targets.trailing_zeros() as u8;
        targets &= targets - 1;
        let tu = to as usize;
        let r1_to = RING1[tu];
        let flips_m = opp & r1_to;
        let caps = flips_m.count_ones() as i32;
        let cap_sc = caps * ORD_CAPTURE_UNIT;

        let clones = me & r1_to;
        let jumps = me & RING2[tu];

        let (flips, tholes, k3_to) = if HAS_POLICY {
            (
                (caps as usize).min(8),
                ((r1_to & empty).count_ones() as usize).min(8),
                crate::policy::k3code_pub(me, opp, to),
            )
        } else {
            (0, 0, 0)
        };

        if clones != 0 {
            let from = clones.trailing_zeros() as u8;
            let m = Move { from, to };
            if tt_mv != 0 && (1 + to as u32) == tt_mv {
                if !SKIP_TT {
                    tt_index = list.len();
                    list.push_scored(m, ORD_TT);
                }
            } else {
                let mut sc = cap_sc + ORD_CLONE_BONUS;
                let kk = ((to as u32) << 8) | to as u32;
                if kk == k1 || kk == k2 {
                    sc += ORD_KILLER;
                }
                sc += hist[tu][tu] / HIST_DIV;
                if let Some((crow, cw)) = cont_row {
                    sc += (crow[tu] as i32 * cw) / 64;
                }
                if HAS_POLICY {
                    let (p, w) = pol.unwrap();
                    let z = if let Some(p2) = crate::policy::global2() {
                        p2.logit2(m, flips, tholes, 0)
                    } else {
                        p.clone_logit_pre(to, flips, tholes, k3_to)
                    };
                    sc = sc.saturating_add((z * w) as i32);
                }
                list.push_scored(m, sc);
            }
        }

        if jumps != 0 {
            let j_dest = if HAS_POLICY {
                let (p, _) = pol.unwrap();
                p.jump_dest_parts(to, flips, tholes, k3_to)
            } else {
                0.0
            };
            let mut js = jumps;
            while js != 0 {
                let from = js.trailing_zeros() as u8;
                js &= js - 1;
                let m = Move { from, to };
                if tt_mv != 0 && crate::ttcodec::jump_code(from, to) as u32 == tt_mv {
                    if !SKIP_TT {
                        tt_index = list.len();
                        list.push_scored(m, ORD_TT);
                    }
                    continue;
                }
                let fu = from as usize;
                let fbit = 1u64 << from;
                if orig_valid & fbit == 0 {
                    orig_valid |= fbit;
                    orig_conn[fu].write((me & RING1[fu]).count_ones() as i32);
                    if HAS_POLICY {
                        let (p, _) = pol.unwrap();
                        let fh = ((RING1[fu] & empty).count_ones() as usize).min(8);
                        let k3f = crate::policy::k3code_pub(me, opp, from);
                        orig_z[fu].write(p.jump_orig_parts(from, fh, k3f));
                    }
                }
                let conn = unsafe { orig_conn[fu].assume_init() };
                let mut sc = cap_sc - (ORD_JUMP_PEN + conn * ORD_JUMP_CONN);
                let kk = m.to_u32();
                if kk == k1 || kk == k2 {
                    sc += ORD_KILLER;
                }
                sc += hist[fu][tu] / HIST_DIV;
                if let Some((crow, cw)) = cont_row {
                    sc += (crow[tu] as i32 * cw) / 64;
                }
                if HAS_POLICY {
                    let (p, w) = pol.unwrap();
                    let z = if let Some(p2) = crate::policy::global2() {
                        let fh = ((RING1[fu] & empty).count_ones() as usize).min(8);
                        p2.logit2(m, flips, tholes, fh)
                    } else {
                        let j_orig = unsafe { orig_z[fu].assume_init() };
                        p.jump_finish(j_dest, j_orig)
                    };
                    sc = sc.saturating_add((z * w) as i32);
                }
                list.push_scored(m, sc);
            }
        }
    }

    if !SKIP_TT && tt_index != usize::MAX && tt_index != 0 {
        list.swap(tt_index, 0);
    }
}
