//! Root iterative-deepening search, Botzone rule setup, PV reconstruction, and entrypoints.

use super::bz::{bz_terminal_score, bz_terminal_score_counts, placement_snap, terminal_score, BzPly};
use super::knobs::{
    fut_sn_on, knob_bucket, K_ASP_W, K_LMR_HALF, K_LMR_MIN, K_POL, K_ROOT_LMR, K_ROOT_POL,
    K_ROOT_PVS, K_ROOT_TT, K_SLMR_HIST,
};
use super::order::{gen_and_score_into, hist_key, kill_key};
use super::tt::{score_to_tt, FLAG_EXACT};
use super::types::{IterSnap, SearchLimits, SearchResult, StopReason, WorkStats};
use super::{Searcher, INF, MATE, MATE_BOUND, MAX_PLY};
use crate::board::{Board, Move};

/// D3177: configurable scout depth for root zero-policy clamped moves (0/1/2, default 0).
static ZERO_POL_ROOT_SCOUT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

pub fn set_zero_pol_root_scout(d: i32) {
    ZERO_POL_ROOT_SCOUT.store(d.clamp(0, 2), std::sync::atomic::Ordering::Relaxed);
}

impl Searcher<'_> {
    /// Principal variation reconstructed via read-only TT probes up to `max` plies.
    pub fn pv(&self, b: &Board, first: Option<Move>, max: usize) -> Vec<Move> {
        let cap = max.min(16);
        let mut out = Vec::with_capacity(cap);
        let mut seen = [0u64; 16];
        let mut cur = *b;
        let mut m = first;
        while let Some(mv) = m {
            if out.len() >= cap || seen[..out.len()].contains(&cur.hash) || cur.bz_over() {
                break;
            }
            if out.is_empty() && !cur.legal_moves().contains(&mv) {
                break;
            }
            seen[out.len()] = cur.hash;
            cur = cur.make(mv);
            out.push(mv);
            if out.len() >= cap || cur.bz_over() {
                break;
            }
            let code = self.tt.peek_move(cur.hash, cur.empty().count_ones() as u8);
            m = crate::ttcodec::decode_move(&cur, code);
        }
        out
    }

    #[inline]
    fn pv_head4(&self, b: &Board, first: Move) -> ([Move; 4], u8) {
        let mut out = [Move::PASS; 4];
        let mut seen = [0u64; 4];
        let mut cur = *b;
        let mut m = Some(first);
        let mut len = 0usize;
        while let Some(mv) = m {
            if len >= 4 || seen[..len].contains(&cur.hash) || cur.bz_over() {
                break;
            }
            seen[len] = cur.hash;
            out[len] = mv;
            len += 1;
            if len >= 4 {
                break;
            }
            cur = cur.make(mv);
            if cur.bz_over() {
                break;
            }
            let code = self.tt.peek_move(cur.hash, cur.empty().count_ones() as u8);
            m = crate::ttcodec::decode_move(&cur, code);
        }
        (out, len as u8)
    }

    pub fn search(&mut self, b: &Board, limits: &SearchLimits) -> SearchResult {
        self.search_gen::<false>(b, limits, &[], &[], false)
    }

    pub fn search_bz(&mut self, b: &Board, limits: &SearchLimits) -> SearchResult {
        self.search_gen::<true>(b, limits, &[], &[], false)
    }

    pub fn search_excluding(
        &mut self,
        b: &Board,
        limits: &SearchLimits,
        banned_root: &[Move],
    ) -> SearchResult {
        self.search_gen::<false>(b, limits, banned_root, &[], false)
    }

    pub fn search_bz_excluding(
        &mut self,
        b: &Board,
        limits: &SearchLimits,
        banned_root: &[Move],
    ) -> SearchResult {
        self.search_gen::<true>(b, limits, banned_root, &[], false)
    }

    pub fn search_bz_game(
        &mut self,
        b: &Board,
        limits: &SearchLimits,
        banned_root: &[Move],
        snaps: &[(u64, u64)],
        respect_401: bool,
    ) -> SearchResult {
        self.search_gen::<true>(b, limits, banned_root, snaps, respect_401)
    }

    fn search_gen<const BZ: bool>(
        &mut self,
        b: &Board,
        limits: &SearchLimits,
        banned_root: &[Move],
        snaps: &[(u64, u64)],
        respect_401: bool,
    ) -> SearchResult {
        self.start_ms = (self.time_src)();
        if !self.pol_explicit {
            if let Some(pol) = self.owned_policy.as_mut() {
                pol.advance_root(b.empty().count_ones() as usize, 4);
            }
        }
        self.nodes = 0;
        self.entered = 0;
        self.work.set(WorkStats::default());
        self.poll_mask = 63;
        self.stop = false;
        self.stop_reason = StopReason::Completed;
        self.node_limit = limits.max_nodes;
        self.fut_sn = fut_sn_on();
        self.tt.root_empties = b.empty().count_ones() as u8;
        let safety_margin_ms = self.safety_ms;
        self.deadline_ms = limits
            .time
            .map(|t| self.start_ms + (t.as_secs_f64() * 1000.0 - safety_margin_ms).max(1.0));

        if BZ {
            let game_ply = snaps.len().saturating_sub(1);
            self.bz_start_ply = game_ply as u32;
            self.bz_max_plies = if respect_401 {
                401usize.saturating_sub(game_ply) as u32
            } else {
                u32::MAX
            };
            let root_stones = (b.occ[0] | b.occ[1]).count_ones();
            let tail_start = snaps
                .iter()
                .position(|&(x, y)| (x | y).count_ones() == root_stones)
                .unwrap_or(snaps.len());
            let tail = &snaps[tail_start..];
            self.bz_snaps.clear();
            if tail.is_empty() {
                self.bz_snaps.push((b.occ[0], b.occ[1]));
            } else {
                self.bz_snaps.extend_from_slice(tail);
            }
            let base_len = self.bz_snaps.len();
            self.bz_base_offset = base_len - 1;
            self.bz_snaps.resize(base_len + MAX_PLY + 2, (0, 0));
            self.bz_banned.clear();
            self.bz_ply[0] = BzPly::default();
        }

        let mut result = SearchResult::default();
        if BZ {
            let (over, hm0, hm1) = b.bz_status();
            if over || self.bz_max_plies == 0 {
                result.score = bz_terminal_score_counts(b, hm0, hm1, 0);
                result.elapsed = self.elapsed();
                result.nodes = self.nodes;
                result.stopped_by = Some(StopReason::Completed);
                return result;
            }
        } else if b.game_over() {
            // Classic root: true game-over only (wipeout / full board / double pass).
            // One-side-stuck is NOT terminal at the root; the mobile side must still
            // search and play a winning move (oracle only on terminal children).
            result.score = terminal_score(b, 0);
            result.elapsed = self.elapsed();
            result.nodes = self.nodes;
            result.stopped_by = Some(StopReason::Completed);
            return result;
        }
        self.tt.step_age();
        for side in self.history.iter_mut() {
            for row in side.iter_mut() {
                for h in row.iter_mut() {
                    *h = (*h * 3) / 4;
                }
            }
        }
        for row in self.cont_hist.iter_mut() {
            for h in row.iter_mut() {
                *h = ((*h as i32 * 3) / 4) as i16;
            }
        }
        if self.knobs.iter().any(|k| k.v[K_SLMR_HIST] > 0) {
            for side in self.stat_hist.iter_mut() {
                for row in side.iter_mut() {
                    for h in row.iter_mut() {
                        *h = ((*h as i32 * 7) / 8) as i16;
                    }
                }
            }
        }
        let root_kbi = knob_bucket(b.empty().count_ones());
        let root_pol = self.knobs[root_kbi].v[K_ROOT_POL] > 0;
        let root_lmr = self.knobs[root_kbi].v[K_ROOT_LMR] > 0;
        let root_tt_store = self.knobs[root_kbi].v[K_ROOT_TT] > 0;
        let root_tt = self.tt.probe_e(b.hash, b.empty().count_ones() as u8);
        let tt_mv = root_tt.map(|e| e.mv).unwrap_or(0);
        {
            let active_pol = if root_pol && self.nnue.is_some() {
                if self.pol_explicit {
                    self.policy
                } else {
                    self.owned_policy.as_ref()
                }
            } else {
                None
            };
            let (kill, hist) = (&self.killers, &self.history);
            let root = &mut self.stack.lists[0];
            if let Some(pol) = active_pol {
                let k = self.knobs[root_kbi].v[K_POL];
                let w = if k == 100 {
                    self.pol_w
                } else {
                    self.pol_w * k as f32 / 100.0
                };
                gen_and_score_into::<false, true>(b, root, tt_mv, 0, kill, hist, None, Some((pol.head(b), w)));
            } else {
                gen_and_score_into::<false, false>(b, root, tt_mv, 0, kill, hist, None, None);
            }
        }
        let n_root = self.stack.lists[0].len();
        if n_root == 0 {
            if BZ {
                result.score = bz_terminal_score(b, 0);
            } else if !b.game_over() {
                result.score = -self.negamax::<BZ>(&b.make_pass(), -INF, INF, 1, 1, true);
            }
            result.elapsed = self.elapsed();
            result.nodes = self.nodes;
            return result;
        }
        let mut root_moves = [Move::PASS; 256];
        let mut root_banned_snaps = [(0u64, 0u64); 32];
        let mut n_root_banned = 0usize;
        let mut root_banned_overflow = false;
        if BZ && self.bz_start_ply >= 3 && self.bz_base_offset >= 2 {
            let last = self.bz_snaps[self.bz_base_offset];
            for i in 0..=(self.bz_base_offset - 2) {
                if self.bz_snaps[i] == last {
                    let ban = self.bz_snaps[i + 1];
                    if !root_banned_snaps[..n_root_banned].contains(&ban) {
                        if n_root_banned < root_banned_snaps.len() {
                            root_banned_snaps[n_root_banned] = ban;
                            n_root_banned += 1;
                        } else {
                            root_banned_overflow = true;
                        }
                    }
                }
            }
        }
        let n_root = {
            let root = &mut self.stack.lists[0];
            let mut all_moves = [Move::PASS; 256];
            let mut kept = 0usize;
            for slot in all_moves.iter_mut().take(n_root) {
                let m = root.pop_best();
                *slot = m;
                let mut is_banned = banned_root.contains(&m);
                if BZ && !is_banned && !m.is_clone() && n_root_banned > 0 {
                    let c = placement_snap(b, m);
                    is_banned = root_banned_snaps[..n_root_banned].contains(&c)
                        || (root_banned_overflow && {
                            let last = self.bz_snaps[self.bz_base_offset];
                            self.bz_snaps[0..=self.bz_base_offset - 1]
                                .windows(2)
                                .any(|w| w[0] == last && w[1] == c)
                        });
                }
                if !is_banned {
                    root_moves[kept] = m;
                    kept += 1;
                }
            }
            if kept > 0 {
                kept
            } else {
                root_moves[..n_root].copy_from_slice(&all_moves[..n_root]);
                n_root
            }
        };
        let tt_legal_mv = if tt_mv != 0 {
            (0..n_root)
                .find(|&i| crate::ttcodec::move_code(root_moves[i]) as u32 == tt_mv)
                .map(|i| root_moves[i])
        } else {
            None
        };
        result.best = tt_legal_mv.or(Some(root_moves[0]));
        if let Some(m) = result.best {
            self.publish_best(m);
        }
        if let Some(entry) = root_tt {
            if entry.score.abs() < MATE_BOUND && (!BZ || (!respect_401 && snaps.is_empty())) {
                result.score = entry.score;
            }
        }

        // D3161 root zero-policy clamp: moves whose policy logit is >= 8 below the best
        // root policy logit (essentially 0% prior) get maximum root LMR reduction unless
        // they are killers or have positive history.
        let mut root_zero_pol = [false; 256];
        {
            let active_pol = if root_pol && self.nnue.is_some() {
                if self.pol_explicit {
                    self.policy
                } else {
                    self.owned_policy.as_ref()
                }
            } else {
                None
            };
            if let Some(pol) = active_pol {
                let head = pol.head(b);
                let mut kc = crate::policy::KCache::new();
                let mut logits = [0f32; 256];
                let mut best_z = f32::NEG_INFINITY;
                for i in 0..n_root {
                    let z = head.logit_k(b, root_moves[i], &mut kc);
                    logits[i] = z;
                    if z > best_z {
                        best_z = z;
                    }
                }
                let (rk1, rk2) = self.killers[0];
                for i in 0..n_root {
                    let m = root_moves[i];
                    let gap_64 = ((best_z - logits[i]) * 64.0) as i32;
                    let kk = kill_key(m);
                    let killer = kk == rk1 || kk == rk2;
                    let (hf, ht) = hist_key(m);
                    let hist_h = self.history[b.turn as usize][hf][ht];
                    let stat_h = self.stat_hist[b.turn as usize][hf][ht];
                    let caps = b.captures(m.to);
                    let tactical = caps >= 4 || (!m.is_clone() && caps > 0);
                    root_zero_pol[i] = gap_64 >= super::lmr::zero_policy_gap_64()
                        && !killer
                        && hist_h <= 0
                        && stat_h <= 0
                        && !tactical;
                }
            }
        }

        let mut has_completed_iter = false;
        result.iters = Vec::with_capacity(24);
        let asp_w = self.knobs[root_kbi].v[K_ASP_W];
        let root_pvs = self.knobs[root_kbi].v[K_ROOT_PVS] > 0;
        let root_lmr_min = self.knobs[root_kbi].v[K_LMR_MIN] as usize;
        let root_lmr_half = self.knobs[root_kbi].v[K_LMR_HALF];
        self.stack.static_evals[0] = i32::MIN;
        self.stack.prev_to[0] = 255;
        self.stack.excluded_mv.fill(0);

        for depth in 1..=limits.max_depth.max(1) {
            self.heuristic_used = false;
            let use_asp =
                asp_w > 0 && has_completed_iter && depth >= 4 && result.score.abs() < MATE_BOUND;
            let mut delta = asp_w.max(1);
            let mut asp_alpha = if use_asp {
                (result.score - delta).max(-INF)
            } else {
                -INF
            };
            let mut asp_beta = if use_asp {
                (result.score + delta).min(INF)
            } else {
                INF
            };
            let mut best_this = None;
            let mut best_score = i32::MIN;
            let root_tainted: bool;
            let rfh: u8;
            let mut fh_fallback: Option<(Move, i32)> = None;
            self.stack.path_hash[0] = b.hash;
            self.stack.rep_base[0] = 0;
            loop {
                if BZ {
                    self.bz_banned.clear();
                    self.bz_ply[0] = BzPly::default();
                }
                let mut iter_tainted =
                    BZ && (n_root_banned > 0 || u32::from(depth) >= self.bz_max_plies);
                let mut alpha = asp_alpha;
                let mut iter_best = None;
                let mut iter_best_score = i32::MIN;
                let mut iter_rfh: u8 = 0;
                let mut fail_high_at: Option<(usize, Move, i32)> = None;
                for i in 0..n_root {
                    let m = root_moves[i];
                    let child = b.make(m);
                    self.nodes += 1;
                    self.stack.imp[1] = 3;
                    self.stack.prev_to[1] = m.to;
                    self.stack.path_hash[1] = child.hash;
                    self.stack.rep_base[1] = if m.is_clone() { 1 } else { 0 };
                    if BZ {
                        self.bz_snaps[self.bz_base_offset + 1] = placement_snap(b, m);
                        self.bz_ply[1] = BzPly {
                            rep_base: if m.is_clone() {
                                (self.bz_base_offset + 1) as u32
                            } else {
                                0
                            },
                            ban_start: 0,
                            tainted: false,
                        };
                    }
                    let mut score;
                    if root_pvs && i > 0 {
                        let mut scout_depth = u32::from(depth - 1);
                        if root_lmr
                            && depth >= 3
                            && i >= root_lmr_min
                            && alpha.abs() < MATE_BOUND
                            && iter_best_score > -MATE_BOUND
                        {
                            let r_cnt = (i - root_lmr_min) as i32;
                            let reduced = (i32::from(depth) * root_lmr_half
                                / (root_lmr_half + r_cnt))
                                .clamp(1, i32::from(depth));
                            scout_depth = (reduced - 1) as u32;
                            if scout_depth < u32::from(depth - 1) {
                                self.heuristic_used = true;
                            }
                        }
                        if root_zero_pol[i] {
                            scout_depth = ZERO_POL_ROOT_SCOUT
                                .load(std::sync::atomic::Ordering::Relaxed)
                                .clamp(0, 2) as u32;
                            self.heuristic_used = true;
                        }
                        score = -self.negamax::<BZ>(
                            &child,
                            (-alpha - 1).max(-INF),
                            (-alpha).min(INF),
                            scout_depth,
                            1,
                            true,
                        );
                        if !self.stop && score > alpha && scout_depth < u32::from(depth - 1) {
                            score = -self.negamax::<BZ>(
                                &child,
                                (-alpha - 1).max(-INF),
                                (-alpha).min(INF),
                                u32::from(depth - 1),
                                1,
                                true,
                            );
                        }
                        if !self.stop && score > alpha {
                            score = -self.negamax::<BZ>(
                                &child,
                                -asp_beta,
                                -alpha,
                                u32::from(depth - 1),
                                1,
                                true,
                            );
                        }
                    } else {
                        score = -self.negamax::<BZ>(
                            &child,
                            -asp_beta,
                            -alpha,
                            u32::from(depth - 1),
                            1,
                            true,
                        );
                    }
                    if self.stop {
                        break;
                    }
                    if BZ && self.bz_ply[1].tainted {
                        iter_tainted = true;
                    }
                    if score > iter_best_score {
                        iter_best_score = score;
                        iter_best = Some(m);
                        if score > alpha {
                            alpha = score;
                            if i > 0 {
                                iter_rfh = iter_rfh.saturating_add(1);
                            }
                        }
                        if !(has_completed_iter
                            && result.score >= MATE_BOUND
                            && iter_best_score < result.score)
                        {
                            self.publish_best(m);
                        }
                    }
                    if asp_beta < INF && score >= asp_beta {
                        fail_high_at = Some((i, m, score));
                        break;
                    }
                }
                if self.stop {
                    rfh = iter_rfh;
                    root_tainted = iter_tainted;
                    if iter_best.is_some() {
                        best_this = iter_best;
                        best_score = iter_best_score;
                    } else if let Some((fm, fs)) = fh_fallback {
                        best_this = Some(fm);
                        best_score = fs;
                    }
                    break;
                }
                if let Some((idx, fm, fs)) = fail_high_at {
                    fh_fallback = Some((fm, fs));
                    if idx > 0 {
                        root_moves[..=idx].rotate_right(1);
                    }
                    asp_beta = if asp_beta + delta >= MATE_BOUND {
                        INF
                    } else {
                        asp_beta + delta
                    };
                    delta = (delta * 2).min(INF);
                    continue;
                }
                if asp_alpha > -INF && iter_best_score <= asp_alpha {
                    asp_alpha = if asp_alpha - delta <= -MATE_BOUND {
                        -INF
                    } else {
                        asp_alpha - delta
                    };
                    delta = (delta * 2).min(INF);
                    continue;
                }
                best_this = iter_best;
                best_score = iter_best_score;
                rfh = iter_rfh;
                root_tainted = iter_tainted;
                break;
            }
            if !BZ && depth == 1 && best_score >= MATE_BOUND {
                // Exact winning-terminal tiebreak (classic/CodinGame only; BZ stays bit-identical
                // to 6ded9c7): when depth 1 found a forced win, prefer a clone whose child is a
                // verified WINNING terminal over a jump so classic playouts fill the board.
                // Never overwrites a winning move with a losing or drawn terminal clone.
                if let Some(cm) = root_moves[..n_root].iter().copied().find(|m| {
                    m.is_clone() && {
                        let ch = b.make(*m);
                        if ch.game_over() {
                            -terminal_score(&ch, 1) == best_score
                        } else {
                            let (over, hm0, hm1) = ch.bz_status();
                            over && Self::classic_terminal_exact(&ch, hm0, hm1)
                                && -Self::classic_terminal_score(&ch, hm0, hm1, 1) == best_score
                        }
                    }
                }) {
                    best_this = Some(cm);
                }
            }
            if let Some(m) = best_this {
                let forgotten_mate = has_completed_iter
                    && result.score >= MATE_BOUND
                    && best_score < result.score;
                let adopt = !forgotten_mate;
                if adopt {
                    result.best = Some(m);
                    self.publish_best(m);
                    if best_score != i32::MIN {
                        result.score = best_score;
                    }
                    result.depth = u32::from(depth);
                }
                if !self.stop || adopt {
                    let snap_score = if adopt { best_score } else { result.score };
                    let head_mv = if adopt { m } else { result.best.unwrap_or(m) };
                    let (pv, pv_len) = self.pv_head4(b, head_mv);
                    result.iters.push(IterSnap {
                        depth,
                        score: snap_score,
                        nodes: self.nodes,
                        ms: self.elapsed_ms().max(0.0) as u32,
                        rfh,
                        mirage: forgotten_mate,
                        pv,
                        pv_len,
                    });
                }
                if !self.stop {
                    has_completed_iter = true;
                    if !forgotten_mate {
                        if let Some(pos) = (0..n_root).find(|&i| root_moves[i] == m) {
                            if root_pvs {
                                root_moves[..=pos].rotate_right(1);
                            } else {
                                root_moves[pos] = root_moves[0];
                                root_moves[0] = m;
                            }
                        }
                        if root_tt_store && banned_root.is_empty() && !(BZ && root_tainted) {
                            self.tt.store_e(
                                b.hash,
                                m.to_u32(),
                                score_to_tt(best_score, 0),
                                depth,
                                FLAG_EXACT,
                                b.empty().count_ones() as u8,
                                3,
                            );
                        }
                    }
                }
            }
            if self.stop {
                break;
            }
            if (best_score >= MATE_BOUND
                && (u32::from(depth) >= (MATE - best_score) as u32 || !BZ))
                || !self.heuristic_used
            {
                self.stop_reason = StopReason::Completed;
                break;
            }
        }

        if self.stop {
            result.stopped_by = Some(self.stop_reason);
        } else if result.depth >= u32::from(limits.max_depth) {
            result.stopped_by = Some(StopReason::Completed);
        } else {
            result.stopped_by = Some(self.stop_reason);
        }
        result.nodes = self.nodes;
        result.elapsed = self.elapsed();
        result
    }
}

pub fn best_move(b: &Board, limits: &SearchLimits) -> SearchResult {
    Searcher::with_main_network().search(b, limits)
}
