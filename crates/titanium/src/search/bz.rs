//! Terminal scoring and Botzone judge rules (`CIRCULAR_MOVE` placement snapshots + ply-401 horizon).

use super::{Searcher, MATE};
use crate::board::{box1, jump_union, Board, Move, RING2};

#[derive(Clone, Copy, Default)]
pub(super) struct BzPly {
    pub(super) rep_base: u32,
    pub(super) ban_start: u16,
    pub(super) tainted: bool,
}

/// Pre-capture occupancy `(black, white)` right after `m` is placed, matching Botzone `savehistory()`.
#[inline(always)]
pub(super) fn placement_snap(b: &Board, m: Move) -> (u64, u64) {
    b.placement_snap(m)
}

/// Classic terminal score from side-to-move's perspective.
pub(super) fn terminal_score(b: &Board, ply: u32) -> i32 {
    let diff = b.piece_cnt[b.turn as usize] as i32 - b.piece_cnt[1 - b.turn as usize] as i32;
    if diff > 0 {
        MATE - ply as i32
    } else if diff < 0 {
        -MATE + ply as i32
    } else {
        0
    }
}

/// Botzone terminal score: mobile side absorbs all remaining empties.
#[inline(always)]
pub(super) fn bz_terminal_score_counts(b: &Board, hm0: bool, hm1: bool, ply: u32) -> i32 {
    let (fb, fw) = b.bz_counts_from(hm0, hm1);
    let diff = if b.turn == 0 {
        fb as i32 - fw as i32
    } else {
        fw as i32 - fb as i32
    };
    if diff > 0 {
        MATE - ply as i32
    } else if diff < 0 {
        -MATE + ply as i32
    } else {
        0
    }
}

pub(super) fn bz_terminal_score(b: &Board, ply: u32) -> i32 {
    let (_, hm0, hm1) = b.bz_status();
    bz_terminal_score_counts(b, hm0, hm1, ply)
}

impl Searcher<'_> {
    /// Slow path for Botzone (`BZ = true`) jump-repetition collection into `self.bz_banned`.
    #[cold]
    #[inline(never)]
    pub(super) fn collect_bz_bans_cold(
        &mut self,
        cur_v: usize,
        rbase: usize,
        ban_start: usize,
    ) -> (usize, bool) {
        self.bz_banned.truncate(ban_start);
        let last = self.bz_snaps[cur_v];
        let hist = &self.bz_snaps[rbase..cur_v];
        let mut n = 0usize;
        let mut overflow = false;
        // Distances 1..=3 cannot repeat under alternating non-pass Botzone moves.
        for i in 0..hist.len().saturating_sub(3) {
            if hist[i] == last {
                let ban = hist[i + 1];
                if !self.bz_banned[ban_start..ban_start + n].contains(&ban) {
                    if n < 32 {
                        self.bz_banned.push(ban);
                        n += 1;
                    } else {
                        overflow = true;
                    }
                }
            }
        }
        (n, overflow)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn is_bz_snap_banned(
        &self,
        cur_v: usize,
        rbase: usize,
        ban_start: usize,
        n_banned: usize,
        overflow: bool,
        snap: (u64, u64),
    ) -> bool {
        if self.bz_banned[ban_start..ban_start + n_banned].contains(&snap) {
            return true;
        }
        if overflow {
            let last = self.bz_snaps[cur_v];
            return self.bz_snaps[rbase..cur_v.saturating_sub(2)]
                .windows(2)
                .any(|w| w[0] == last && w[1] == snap);
        }
        false
    }

    /// Cold depth-0 check whether any legal jump avoids a Botzone `CIRCULAR_MOVE` forfeit.
    #[cold]
    #[inline(never)]
    pub(super) fn has_unbanned_bz_jump(
        &self,
        b: &Board,
        cur_v: usize,
        rbase: usize,
        ban_start: usize,
        n_banned: usize,
        overflow: bool,
    ) -> bool {
        let me = b.me();
        let empty = b.empty();
        if (box1(me) & empty) != 0 {
            return true;
        }
        let mut js_targets = jump_union(me) & empty;
        while js_targets != 0 {
            let to = js_targets.trailing_zeros() as u8;
            js_targets &= js_targets - 1;
            let mut froms = me & RING2[to as usize];
            while froms != 0 {
                let from = froms.trailing_zeros() as u8;
                froms &= froms - 1;
                let snap = placement_snap(b, Move { from, to });
                if !self.is_bz_snap_banned(cur_v, rbase, ban_start, n_banned, overflow, snap) {
                    return true;
                }
            }
        }
        false
    }
}
