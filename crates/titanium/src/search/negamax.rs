//! Core alpha-beta (`negamax`) search, futility reductions, and history/killer bookkeeping.

use super::bz::{bz_terminal_score_counts, placement_snap, terminal_score};
use super::eval::evaluate;
use super::knobs::{
    knob_bucket, K_CONT_HIST, K_FP_BASE, K_FP_D, K_FP_MIN, K_FP_MUL, K_FUT_DIS, K_FUT_DIV,
    K_FUT_EXT, K_FUT_MIN, K_IIR, K_IMP_LMR, K_IMP_RFP, K_LMP, K_LMR_HALF, K_LMR_HIST, K_LMR_MIN,
    K_LMR_PV, K_PC_D, K_PC_K, K_PC_R, K_PC_T, K_POL, K_RFP, K_RFP_DIS, K_SE_D, K_SE_M, K_SLMR,
    K_SLMR_BASE, K_SLMR_CAP, K_SLMR_DIS, K_SLMR_DIV, K_SLMR_DSOFT, K_SLMR_HIST, K_SLMR_IMP,
    K_SLMR_POL, K_SLMR_PV, K_SN_BIAS, K_SN_D1,
};
use super::lmr::{smart_reduction, update_stat_hist, SmartLmrParams};
use super::order::{self, gen_and_score_into, kill_key, HIST_MAX, HIST_SCALE, ORD_KILLER};
use super::tt::{
    pack_eval_dis, score_from_tt, score_to_tt, unpack_eval_dis, FLAG_EXACT, FLAG_LOWER,
    FLAG_UPPER,
};
use super::{small_net, Searcher, MATE, MATE_BOUND, MAX_PLY};
use crate::board::{box1, Board, Move, SQUARES};

impl Searcher<'_> {
    /// Semi-terminal classic mate score with correct mate distance: the fill oracle
    /// outcome is known now, but in classic rules the mobile side still has to play the
    /// formality clone-fills while the stuck side passes. Each clone fills one empty;
    /// remaining plies = `2*empties - (1 if mobile side is to move else 0)`, or the
    /// remaining passes (up to 2) when both sides are stuck. Returns ±(MATE - total_ply)
    /// / 0 exactly like a real classic game-over, WITHOUT running any eval/network, so
    /// alpha-beta backpropagates normal mate distances (fastest win / slowest loss).
    pub(super) fn classic_terminal_score(b: &Board, hm0: bool, hm1: bool, ply: u32) -> i32 {
        let extra = if !hm0 && !hm1 {
            2u32.saturating_sub(b.passes as u32)
        } else {
            let mobile_to_move = if b.turn == 0 { hm0 } else { hm1 };
            let empties = b.empty().count_ones();
            2 * empties - u32::from(mobile_to_move)
        };
        bz_terminal_score_counts(b, hm0, hm1, ply + extra)
    }

    /// Is the Botzone fill-oracle value EXACT as a terminal value under classic rules?
    /// - Both sides stuck: raw counts -> exact.
    /// - One side stuck: the mobile side can always guarantee the fill outcome by
    ///   clone-filling (clones never vacate their source). It is exact only when
    ///   blockers==0 and either the mobile side is strictly ahead under fill-all,
    ///   or it has NO legal jump whose source lies within Chebyshev distance 2 of a
    ///   stuck stone. Otherwise a jump that vacates such a square would un-stick the
    ///   opponent and the classic game could continue (potential escape / missed win).
    pub(super) fn classic_terminal_exact(b: &Board, hm0: bool, hm1: bool) -> bool {
        if hm0 == hm1 {
            return true; // both stuck (over=true means both false): raw counts
        }
        if b.blocker_cnt != 0 {
            return false;
        }
        let (fb, fw) = b.bz_counts_from(hm0, hm1);
        let mobile_ahead = if hm0 { fb > fw } else { fw > fb };
        if mobile_ahead {
            return true;
        }
        let stuck = if hm0 { b.occ[1] } else { b.occ[0] };
        let zone = box1(box1(stuck));
        let mut ml = crate::board::MoveList::new();
        b.legal_moves_dedup_into(&mut ml);
        for m in ml.iter() {
            if !m.is_clone() && ((zone >> m.from) & 1) != 0 {
                return false;
            }
        }
        true
    }

    #[inline]
    pub(super) fn negamax<const BZ: bool>(
        &mut self,
        b: &Board,
        mut alpha: i32,
        mut beta: i32,
        depth: u32,
        ply: u32,
        null_allowed: bool,
    ) -> i32 {
        self.entered += 1;
        if BZ {
            self.bz_ply[ply as usize].tainted = false;
        }
        if ply as usize >= MAX_PLY - 1 {
            self.heuristic_used = true;
            return self.leaf_eval(b);
        }
        // Consume any parent-passed child eval first so early returns never leave it stale.
        let pre = std::mem::replace(&mut self.stack.pre_eval[ply as usize], i32::MIN);
        self.check_stop();
        if self.stop {
            return 0;
        }
        debug_assert!((ply as usize) < MAX_PLY);

        if BZ {
            // Botzone judge: when either side has no legal moves the game ends
            // immediately; the stuck side keeps its stones and the mobile side
            // absorbs every empty square (exact fill oracle).
            let (over, hm0, hm1) = b.bz_status();
            if over {
                self.work_add(|w| w.terminals += 1);
                return bz_terminal_score_counts(b, hm0, hm1, ply);
            }
            if ply >= self.bz_max_plies {
                self.work_add(|w| w.terminals += 1);
                self.bz_ply[ply as usize].tainted = true;
                return bz_terminal_score_counts(b, hm0, hm1, ply);
            }
        } else {
            // Classic rules: true game end first (wipeout / full board / double pass).
            if b.game_over() {
                self.work_add(|w| w.terminals += 1);
                return terminal_score(b, ply);
            }
            if ply > 0 {
                // Botzone oracle applies only to CHILD nodes under classic rules.
                let (over, hm0, hm1) = b.bz_status();
                if over && Self::classic_terminal_exact(b, hm0, hm1) {
                    self.work_add(|w| w.terminals += 1);
                    return Self::classic_terminal_score(b, hm0, hm1, ply);
                }
                // A side with no legal move passes in classic rules (the other side
                // keeps playing; two consecutive passes end the game at the child).
                let stm_hm = if b.turn == 0 { hm0 } else { hm1 };
                if !stm_hm {
                    let child = b.make_pass();
                    self.stack.imp[ply as usize + 1] = 0;
                    self.stack.prev_to[ply as usize + 1] = 255;
                    self.stack.pre_eval[ply as usize + 1] = i32::MIN;
                    self.stack.path_hash[ply as usize + 1] = child.hash;
                    self.stack.rep_base[ply as usize + 1] = self.stack.rep_base[ply as usize];
                    return -self.negamax::<false>(&child, -beta, -alpha, depth, ply + 1, true);
                }
            }
        }

        // Mate distance pruning.
        alpha = alpha.max(-MATE + ply as i32);
        beta = beta.min(MATE - (ply as i32 + 1));
        if alpha >= beta {
            return alpha;
        }

        let at_bz_horizon = BZ && ply.saturating_add(depth) >= self.bz_max_plies;
        let mut cur_v = 0usize;
        let mut rbase = 0usize;
        let mut ban_start = 0usize;
        let mut n_banned = 0usize;
        let mut banned_overflow = false;
        if BZ {
            let bp = self.bz_ply[ply as usize];
            cur_v = self.bz_base_offset + ply as usize;
            rbase = bp.rep_base as usize;
            ban_start = bp.ban_start as usize;
            if self.bz_start_ply + ply >= 4 && cur_v >= rbase + 4 {
                let last = self.bz_snaps[cur_v];
                if self.bz_snaps[rbase..cur_v - 3].contains(&last) {
                    (n_banned, banned_overflow) =
                        self.collect_bz_bans_cold(cur_v, rbase, ban_start);
                }
            }
        }
        let mut tainted = BZ && at_bz_horizon;

        // TT probe and IIR on TT miss.
        let excluded = self.stack.excluded_mv[ply as usize];
        let is_pv = beta - alpha > 1;
        let alpha_orig = alpha;
        let mut tt_mv: u32 = 0;
        let mut tt_entry_depth: u32 = 0;
        let mut tt_entry_score: i32 = 0;
        let mut tt_entry_flag: u8 = 0;
        let mut depth = depth;
        let kbi = knob_bucket(b.empty().count_ones());
        if excluded == 0 {
            if let Some(e) = self.tt.probe_e(b.hash, b.empty().count_ones() as u8) {
                tt_mv = e.mv;
                tt_entry_depth = e.depth as u32;
                tt_entry_score = score_from_tt(e.score, ply);
                tt_entry_flag = e.flag;
                if !(BZ && (n_banned > 0 || at_bz_horizon)) && tt_entry_depth >= depth {
                    let s = tt_entry_score;
                    let cut = if !is_pv {
                        e.flag == FLAG_EXACT
                            || (e.flag == FLAG_LOWER && s >= beta)
                            || (e.flag == FLAG_UPPER && s <= alpha)
                    } else {
                        ply == 1
                            && alpha <= -MATE_BOUND
                            && beta < MATE_BOUND
                            && e.flag != FLAG_UPPER
                            && s >= beta
                    };
                    if cut {
                        if s.abs() < MATE_BOUND || (MATE - s.abs()) as u32 >= depth {
                            self.heuristic_used = true;
                        }
                        self.work_add(|w| w.tt_cuts += 1);
                        return s;
                    }
                }
            } else if depth >= self.knobs[kbi].v[K_IIR] as u32 && !at_bz_horizon {
                depth -= 1;
            }
        }

        let (raw, node_dis) = if pre != i32::MIN {
            unpack_eval_dis(pre)
        } else {
            self.ec_imp = 1;
            self.leaf_eval_with_dis(b)
        };
        let static_eval = raw;
        let prev2_eval = if ply >= 2 {
            self.stack.static_evals[ply as usize - 2]
        } else {
            i32::MIN
        };
        let declining = prev2_eval != i32::MIN && static_eval <= prev2_eval;
        self.stack.static_evals[ply as usize] = static_eval;
        let prev_to = self.stack.prev_to[ply as usize];
        let cont_w = self.knobs[kbi].v[K_CONT_HIST];
        let slmr_mode = self.knobs[kbi].v[K_SLMR];
        let slmr_hist_w = self.knobs[kbi].v[K_SLMR_HIST];

        // Fail-high static pruning (beta-side RFP, Track C1): fills the d=1..4
        // beta-side pruning gap in Botzone (where NMP is disabled and ProbCut
        // starts at pc_d >= 5). Mirrors main's fail-low RFP guards + clone_targets >= 2
        // zugzwang guard.
        if excluded == 0
            && !is_pv
            && null_allowed
            && !(BZ && (n_banned > 0 || at_bz_horizon))
            && ply > 0
            && (1..=4).contains(&depth)
            && alpha.abs() < MATE_BOUND
            && beta.abs() < MATE_BOUND
        {
            let clone_targets = (box1(b.occ[b.turn as usize]) & b.empty()).count_ones();
            if clone_targets >= 2 {
                let fh_margin = self.knobs[kbi].v[K_RFP + (depth - 1) as usize]
                    + ((node_dis * self.knobs[kbi].v[K_RFP_DIS]) >> 7);
                if static_eval - fh_margin >= beta {
                    self.heuristic_used = true;
                    self.work_add(|w| w.rfp_cuts += 1);
                    return beta;
                }
            }
        }

        // Reverse futility pruning (fail-low): standing pat + margin still below alpha.
        if excluded == 0
            && !is_pv
            && null_allowed
            && !(BZ && (n_banned > 0 || at_bz_horizon))
            && ply > 0
            && depth <= 4
            && alpha.abs() < MATE_BOUND
            && beta.abs() < MATE_BOUND
        {
            let rfp_imp_cut = if declining {
                self.knobs[kbi].v[K_IMP_RFP]
            } else {
                0
            };
            let rfp_margin = self.knobs[kbi].v[K_RFP + (depth.max(1) - 1) as usize]
                + ((node_dis * self.knobs[kbi].v[K_RFP_DIS]) >> 7);
            let rfp_eff_margin = if rfp_imp_cut > 0 {
                (rfp_margin - rfp_imp_cut).max(0)
            } else {
                rfp_margin
            };
            if static_eval + rfp_eff_margin < alpha {
                self.heuristic_used = true;
                self.work_add(|w| w.rfp_cuts += 1);
                return alpha;
            }
        }

        // Null-move pruning (R = 3) when enough clone targets remain and board isn't forced-pass dense.
        if excluded == 0 && null_allowed && !BZ && depth > 2 && beta.abs() < MATE_BOUND {
            let clone_targets = (box1(b.occ[b.turn as usize]) & b.empty()).count_ones();
            if clone_targets >= 11
                && (b.piece_cnt[0] as u32 + b.piece_cnt[1] as u32) * 50 < 26 * SQUARES as u32
            {
                let child = b.make_pass();
                self.stack.imp[ply as usize + 1] = 0;
                self.stack.prev_to[ply as usize + 1] = 255;
                self.stack.path_hash[ply as usize + 1] = child.hash;
                self.stack.rep_base[ply as usize + 1] = self.stack.rep_base[ply as usize];
                let score =
                    -self.negamax::<BZ>(&child, -beta, -beta + 1, depth - 3, ply + 1, false);
                if self.stop {
                    return 0;
                }
                if score >= beta {
                    self.heuristic_used = true;
                    self.work_add(|w| w.null_cuts += 1);
                    return if score >= MATE_BOUND { beta } else { score };
                }
            }
        }

        // (Legacy full-position ProbCut removed; replaced by Top-3 Smart ProbCut after movegen.)

        if depth == 0 {
            if BZ
                && n_banned > 0
                && !self.has_unbanned_bz_jump(b, cur_v, rbase, ban_start, n_banned, banned_overflow)
            {
                self.bz_ply[ply as usize].tainted = true;
                return -MATE + ply as i32;
            }
            self.heuristic_used = true;
            self.work_add(|w| w.leaves += 1);
            return static_eval;
        }

        let mut best = i32::MIN;
        let mut best_mv: u32 = 0xFFFF;
        let mut move_idx = 0usize;
        let mut rep_skipped = false;
        let mut skip_tt_mv: u32 = excluded;
        let mut tried_moves = [Move::PASS; 64];
        let mut n_tried = 0usize;

        // Pre-movegen TT move fast path: try to cut off before generating all moves.
        if tt_mv != 0 {
            if let Some(m) = crate::ttcodec::decode_move(b, tt_mv as u16) {
                skip_tt_mv = tt_mv;
                let mut is_rep = false;
                let mut c_snap = (0u64, 0u64);
                if BZ && !m.is_clone() && n_banned > 0 {
                    c_snap = placement_snap(b, m);
                    is_rep = self.is_bz_snap_banned(
                        cur_v,
                        rbase,
                        ban_start,
                        n_banned,
                        banned_overflow,
                        c_snap,
                    );
                    if is_rep {
                        rep_skipped = true;
                        tainted = true;
                    }
                }
                if !is_rep {
                    let mut tt_ext: u32 = 0;
                    let se_d = self.knobs[kbi].v[K_SE_D];
                    if se_d > 0
                        && excluded == 0
                        && ply > 0
                        && depth >= se_d as u32
                        && tt_entry_depth >= depth.saturating_sub(3)
                        && tt_entry_flag != FLAG_UPPER
                        && tt_entry_score.abs() < MATE_BOUND
                        && !(BZ && (n_banned > 0 || at_bz_horizon))
                        && (ply as usize) < MAX_PLY - 4
                    {
                        let se_m = self.knobs[kbi].v[K_SE_M];
                        let s_beta = (tt_entry_score - se_m * depth as i32).max(-MATE_BOUND + 1);
                        let s_depth = (depth - 1) / 2;
                        self.stack.pre_eval[ply as usize] = pack_eval_dis(static_eval, node_dis);
                        self.stack.excluded_mv[ply as usize] = tt_mv;
                        let s_score = self.negamax::<BZ>(b, s_beta - 1, s_beta, s_depth, ply, false);
                        self.stack.excluded_mv[ply as usize] = 0;
                        let se_tainted = BZ && self.bz_ply[ply as usize].tainted;
                        if BZ {
                            self.bz_ply[ply as usize].tainted = false;
                        }
                        if self.stop {
                            return 0;
                        }
                        if s_score < s_beta {
                            tt_ext = 1;
                            self.heuristic_used = true;
                        } else if !is_pv && !se_tainted && s_beta >= beta && s_score < MATE_BOUND {
                            self.heuristic_used = true;
                            return s_beta;
                        }
                    }
                    let child = b.make(m);
                    self.nodes += 1;
                    if !BZ && !m.is_clone() && self.is_classic_rep(ply, child.hash) {
                        rep_skipped = true;
                    } else {
                        self.prefetch_child(child.hash);
                        self.ec_imp = 1;
                        self.stack.imp[ply as usize + 1] = 3;
                        self.stack.prev_to[ply as usize + 1] = m.to;
                        if BZ {
                            self.push_bz_child(b, m, ply, cur_v, rbase, ban_start, n_banned, c_snap);
                        } else {
                            self.push_classic_rep_path(m, child.hash, ply);
                        }
                        let score = -self.negamax::<BZ>(
                            &child,
                            -beta,
                            -alpha,
                            depth - 1 + tt_ext,
                            ply + 1,
                            true,
                        );
                        if self.stop {
                            return 0;
                        }
                        if BZ && self.bz_ply[ply as usize + 1].tainted {
                            tainted = true;
                        }
                        move_idx = 1;
                        if score <= alpha {
                            self.hist_add(b.turn as usize, m, -((depth * depth) as i32));
                            if cont_w > 0 {
                                self.cont_hist_add(prev_to, m.to, -((depth * depth) as i32));
                            }
                            if slmr_mode > 0 && slmr_hist_w > 0 {
                                tried_moves[0] = m;
                                n_tried = 1;
                            }
                        }
                        best = score;
                        best_mv = m.to_u32();
                        if score > alpha {
                            alpha = score;
                            if alpha >= beta {
                                self.on_cutoff(b, m, depth, ply);
                                if slmr_mode > 0 && slmr_hist_w > 0 {
                                    let bonus = ((depth * depth) as i32 * 16).min(1536);
                                    update_stat_hist(&mut self.stat_hist, b.turn as usize, m, bonus);
                                }
                                if best > alpha_orig && best_mv != 0xFFFF {
                                    self.hist_add(
                                        b.turn as usize,
                                        m,
                                        HIST_SCALE * (depth * depth) as i32,
                                    );
                                    if cont_w > 0 {
                                        self.cont_hist_add(
                                            prev_to,
                                            m.to,
                                            HIST_SCALE * (depth * depth) as i32,
                                        );
                                    }
                                }
                                if BZ {
                                    self.bz_ply[ply as usize].tainted = tainted;
                                }
                                if !(BZ && tainted) {
                                    self.finish_node(b, alpha_orig, beta, best, best_mv, depth, ply);
                                }
                                self.work_add(|w| w.ttmove_cuts += 1);
                                return best;
                            }
                        }
                    }
                }
            }
        }

        let pol_w_eff = {
            let active_pol = if self.pol_explicit {
                self.policy
            } else {
                self.owned_policy.as_ref()
            };
            let cont_arg = if cont_w > 0 && prev_to < 49 {
                Some((&*self.cont_hist, prev_to, cont_w))
            } else {
                None
            };
            let pw = match (active_pol, self.nnue) {
                (Some(pol), Some(_)) if depth >= self.pol_min => {
                    let k = self.knobs[kbi].v[K_POL];
                    let base_w = if k == 100 {
                        self.pol_w
                    } else {
                        self.pol_w * k as f32 / 100.0
                    };
                    let dis_scale = 1.0 + ((node_dis - 100).clamp(-80, 160) as f32) * 0.0015;
                    let w = base_w * dis_scale;
                    let list = &mut self.stack.lists[ply as usize];
                    gen_and_score_into::<true, true>(
                        b,
                        list,
                        skip_tt_mv,
                        ply,
                        &self.killers,
                        &self.history,
                        cont_arg,
                        Some((pol.head(b), w)),
                    );
                    w as i32
                }
                _ => {
                    let list = &mut self.stack.lists[ply as usize];
                    gen_and_score_into::<true, false>(
                        b,
                        list,
                        skip_tt_mv,
                        ply,
                        &self.killers,
                        &self.history,
                        cont_arg,
                        None,
                    );
                    0
                }
            };
            if self.stack.lists[ply as usize].is_empty() && skip_tt_mv == 0 {
                self.heuristic_used = true;
                let static_eval = self.leaf_eval(b);
                self.finish_node(b, alpha_orig, beta, static_eval, 0xFFFF, depth, ply);
                return static_eval;
            }
            pw
        };

        // Top-3 Smart ProbCut (Track C123): verify only top-3 ordered moves from
        // `list` at ply+1 with a NEGATED zero-window (-move_pc_beta, -move_pc_beta + 1),
        // tighter static entry gate (+60), stat_hist beta modulation, and quiet node_dis extra R.
        let pc_d = self.knobs[kbi].v[K_PC_D] as u32;
        if excluded == 0
            && null_allowed
            && !(BZ && (n_banned > 0 || at_bz_horizon))
            && ply > 0
            && depth >= pc_d
            && beta - alpha == 1
            && beta.abs() < MATE_BOUND
        {
            let (pc_t, pc_k) = (self.knobs[kbi].v[K_PC_T], self.knobs[kbi].v[K_PC_K]);
            let pc_beta = beta + pc_t + ((node_dis * pc_k) >> 7);
            let pc_r_base = self.knobs[kbi].v[K_PC_R] as u32;
            let pc_r = pc_r_base + u32::from(node_dis < 80 && depth >= pc_d + 2);
            let pc_depth = depth.saturating_sub(1 + pc_r);
            let tt_upper_blocks = tt_entry_flag == FLAG_UPPER
                && tt_entry_depth >= pc_depth + 1
                && tt_entry_score < pc_beta;
            if pc_beta < MATE_BOUND && static_eval + 60 >= pc_beta && !tt_upper_blocks {
                let mut top = [(i32::MIN, usize::MAX); 3];
                {
                    let list = &self.stack.lists[ply as usize];
                    for i in 0..list.len() {
                        let s = list.score_at(i);
                        if s <= top[2].0 {
                            continue;
                        }
                        let mut j = 2;
                        while j > 0 && s > top[j - 1].0 {
                            top[j] = top[j - 1];
                            j -= 1;
                        }
                        top[j] = (s, i);
                    }
                }
                let mut cand = [Move::PASS; 3];
                let mut n_cand = 0usize;
                {
                    let list = &self.stack.lists[ply as usize];
                    for &(_, idx) in &top {
                        if idx == usize::MAX {
                            break;
                        }
                        cand[n_cand] = list.move_at(idx);
                        n_cand += 1;
                    }
                }
                for &m in &cand[..n_cand] {
                    let mut c_snap = (0u64, 0u64);
                    if BZ && !m.is_clone() && n_banned > 0 {
                        c_snap = placement_snap(b, m);
                        if self.is_bz_snap_banned(cur_v, rbase, ban_start, n_banned, banned_overflow, c_snap) {
                            continue;
                        }
                    }
                    let (hf, ht) = order::hist_key(m);
                    let sh = self.stat_hist[b.turn as usize][hf][ht] as i32;
                    let move_pc_beta = (pc_beta - ((sh * 40) >> 14)).clamp(beta + 50, MATE_BOUND - 1);
                    let child = b.make(m);
                    self.nodes += 1;
                    if !BZ && !m.is_clone() && self.is_classic_rep(ply, child.hash) {
                        self.work_add(|w| w.made_unscored += 1);
                        continue;
                    }
                    self.prefetch_child(child.hash);
                    self.stack.imp[ply as usize + 1] = 1;
                    self.stack.prev_to[ply as usize + 1] = m.to;
                    self.stack.pre_eval[ply as usize + 1] = i32::MIN;
                    if BZ {
                        self.push_bz_child(b, m, ply, cur_v, rbase, ban_start, n_banned, c_snap);
                    } else {
                        self.push_classic_rep_path(m, child.hash, ply);
                    }
                    let score = -self.negamax::<BZ>(
                        &child,
                        -move_pc_beta,
                        -move_pc_beta + 1,
                        pc_depth,
                        ply + 1,
                        false,
                    );
                    if self.stop {
                        return 0;
                    }
                    let pc_tainted = BZ && self.bz_ply[ply as usize + 1].tainted;
                    if score >= move_pc_beta && score < MATE_BOUND && !pc_tainted && !at_bz_horizon {
                        self.heuristic_used = true;
                        self.work_add(|w| w.probcut_cuts += 1);
                        return score - (move_pc_beta - beta);
                    }
                }
            }
        }

        let mut sn_parent: Option<crate::smallnet::Acc> = None;
        let mut lmr_cnt = 0i32;
        let mut max_raw_ord = i32::MIN;
        let (k1, k2) = self.killers[ply as usize];
        loop {
            if !at_bz_horizon
                && best > -MATE_BOUND
                && alpha < MATE_BOUND
                && (!BZ || n_banned == 0)
                && !self.stack.lists[ply as usize].is_empty()
            {
                let kn = &self.knobs[kbi].v;
                if slmr_mode == 0 {
                    let lmr_dec = if declining { kn[K_IMP_LMR] } else { 0 };
                    let lmr_keep = if is_pv && kn[K_LMR_PV] > 0 { 1 } else { 0 }
                        + if kn[K_LMR_HIST] > 0 { 2 } else { 0 };
                    if move_idx >= kn[K_LMR_MIN] as usize
                        && depth as i32 * kn[K_LMR_HALF] / (kn[K_LMR_HALF] + lmr_cnt + lmr_dec)
                            + lmr_keep
                            <= 0
                    {
                        self.heuristic_used = true;
                        break;
                    }
                } else if depth == 1 && move_idx > kn[K_LMR_MIN] as usize {
                    self.heuristic_used = true;
                    break;
                }
                if (1..=3).contains(&depth) {
                    let k = kn[K_LMP + depth as usize - 1];
                    if k > 0 && move_idx >= k as usize {
                        self.heuristic_used = true;
                        break;
                    }
                }
                let fp_d = kn[K_FP_D];
                if fp_d > 0
                    && !is_pv
                    && depth as i32 <= fp_d
                    && move_idx >= kn[K_FP_MIN] as usize
                    && static_eval.saturating_add(kn[K_FP_BASE] + depth as i32 * kn[K_FP_MUL]) <= alpha
                {
                    self.heuristic_used = true;
                    self.work_add(|w| w.fp_breaks += 1);
                    break;
                }
            }

            let (m, mv_score) = {
                let list = &mut self.stack.lists[ply as usize];
                if list.is_empty() {
                    break;
                }
                list.pop_best_scored()
            };

            let mut c_snap = (0u64, 0u64);
            if BZ && !m.is_clone() && n_banned > 0 {
                c_snap = placement_snap(b, m);
                if self.is_bz_snap_banned(cur_v, rbase, ban_start, n_banned, banned_overflow, c_snap) {
                    rep_skipped = true;
                    tainted = true;
                    continue;
                }
            }
            let child = b.make(m);
            self.nodes += 1;
            if !BZ && !m.is_clone() && self.is_classic_rep(ply, child.hash) {
                rep_skipped = true;
                self.work_add(|w| w.made_unscored += 1);
                continue;
            }

            self.prefetch_child(child.hash);
            self.ec_imp = (move_idx < 12) as u32;
            self.stack.imp[ply as usize + 1] = if move_idx == 0 {
                3
            } else if move_idx < 12 {
                2
            } else {
                1
            };
            self.stack.prev_to[ply as usize + 1] = m.to;
            if !BZ {
                self.push_classic_rep_path(m, child.hash, ply);
            }

            let mut is_killer = false;
            let mut raw_ord = 0i32;
            if slmr_mode > 0 {
                let kk = kill_key(m);
                is_killer = kk == k1 || kk == k2;
                raw_ord = mv_score - if is_killer { ORD_KILLER } else { 0 };
                if max_raw_ord == i32::MIN || raw_ord > max_raw_ord {
                    max_raw_ord = raw_ord;
                }
            }

            let mut new_depth = depth as i32;
            if slmr_mode == 0 {
                if move_idx >= self.knobs[kbi].v[K_LMR_MIN] as usize && !at_bz_horizon {
                    let half = self.knobs[kbi].v[K_LMR_HALF];
                    let lmr_dec = if declining {
                        self.knobs[kbi].v[K_IMP_LMR]
                    } else {
                        0
                    };
                    new_depth = depth as i32 * half / (half + lmr_cnt + lmr_dec);
                    lmr_cnt += 1;
                    if is_pv && self.knobs[kbi].v[K_LMR_PV] > 0 {
                        new_depth = (new_depth + 1).min(depth as i32);
                    }
                    let lmr_hist_div = self.knobs[kbi].v[K_LMR_HIST];
                    if lmr_hist_div > 0 {
                        let (hf, ht) = order::hist_key(m);
                        let mut h = self.history[b.turn as usize][hf][ht];
                        if cont_w > 0 && prev_to < 49 {
                            h += self.cont_hist[prev_to as usize][ht] as i32 * cont_w;
                        }
                        let adj = (h / (lmr_hist_div * 64)).clamp(-2, 2);
                        new_depth = (new_depth + adj).clamp(0, depth as i32);
                    }
                }
            } else if depth >= 2 && move_idx >= 1 && !at_bz_horizon {
                let kn = &self.knobs[kbi].v;
                let logit_gap_64 = if pol_w_eff > 0 {
                    (((max_raw_ord - raw_ord).max(0) as i64 * 64) / pol_w_eff as i64).min(512)
                        as i32
                } else {
                    0
                };
                let stat_h = if slmr_hist_w > 0 {
                    let (hf, ht) = order::hist_key(m);
                    self.stat_hist[b.turn as usize][hf][ht]
                } else {
                    0
                };
                let r = smart_reduction(
                    SmartLmrParams {
                        mode: slmr_mode,
                        base: kn[K_SLMR_BASE],
                        div: kn[K_SLMR_DIV],
                        half: kn[K_LMR_HALF],
                        pol: kn[K_SLMR_POL],
                        hist: slmr_hist_w,
                        pv: kn[K_SLMR_PV],
                        imp: kn[K_SLMR_IMP],
                        dis: kn[K_SLMR_DIS],
                        dsoft: kn[K_SLMR_DSOFT],
                        cap: kn[K_SLMR_CAP],
                    },
                    depth,
                    move_idx,
                    logit_gap_64,
                    stat_h,
                    is_pv,
                    declining,
                    node_dis,
                    is_killer,
                );
                let hist_h = {
                    let (hf, ht) = order::hist_key(m);
                    self.history[b.turn as usize][hf][ht]
                };
                let caps = b.captures(m.to);
                // D3177 tactical guard: never collapse capturing/tactical moves to depth 1.
                let tactical = caps >= 4 || (!m.is_clone() && caps > 0);
                // D3161/D3177: ~0% policy prior moves get maximum LMR reduction unless
                // PV, killer, positive stat/history, or a capture/tactical move overrides.
                let r = if logit_gap_64 >= super::lmr::zero_policy_gap_64()
                    && !is_pv
                    && !is_killer
                    && stat_h <= 0
                    && hist_h <= 0
                    && !tactical
                {
                    depth as i32 - 1
                } else {
                    r
                };
                new_depth = (depth as i32 - r).clamp(1, depth as i32);
            }

            let mut child_eval = i32::MIN;
            if move_idx >= self.knobs[kbi].v[K_FUT_MIN] as usize
                && !at_bz_horizon
                && new_depth > 0
                && alpha.abs() < MATE_BOUND
            {
                let Some(ce_packed) = self.eval_and_reduce_child(
                    b,
                    &child,
                    kbi,
                    depth,
                    &mut new_depth,
                    alpha,
                    best,
                    static_eval,
                    &mut sn_parent,
                ) else {
                    move_idx += 1;
                    continue;
                };
                child_eval = ce_packed;
            }

            if best <= -MATE_BOUND || alpha >= MATE_BOUND {
                new_depth = new_depth.max(1);
            }
            if new_depth <= 0 {
                self.heuristic_used = true;
                if child_eval != i32::MIN {
                    self.work_add(|w| w.children_pruned += 1);
                } else {
                    self.work_add(|w| w.made_unscored += 1);
                }
                move_idx += 1;
                continue;
            }
            if BZ {
                self.push_bz_child(b, m, ply, cur_v, rbase, ban_start, n_banned, c_snap);
            }

            let mut score;
            if move_idx == 0 {
                score = -self.negamax::<BZ>(&child, -beta, -alpha, depth - 1, ply + 1, true);
                if self.stop {
                    return 0;
                }
                if BZ && self.bz_ply[ply as usize + 1].tainted {
                    tainted = true;
                }
            } else {
                self.stack.pre_eval[ply as usize + 1] = child_eval;
                score = -self.negamax::<BZ>(
                    &child,
                    -alpha - 1,
                    -alpha,
                    (new_depth - 1) as u32,
                    ply + 1,
                    true,
                );
                if self.stop {
                    return 0;
                }
                if BZ && self.bz_ply[ply as usize + 1].tainted {
                    tainted = true;
                }
                if score > alpha {
                    self.stack.pre_eval[ply as usize + 1] = child_eval;
                    score = -self.negamax::<BZ>(&child, -beta, -alpha, depth - 1, ply + 1, true);
                    if self.stop {
                        return 0;
                    }
                    if BZ && self.bz_ply[ply as usize + 1].tainted {
                        tainted = true;
                    }
                }
            }

            move_idx += 1;
            if score <= alpha {
                self.hist_add(b.turn as usize, m, -((depth * depth) as i32));
                if cont_w > 0 {
                    self.cont_hist_add(prev_to, m.to, -((depth * depth) as i32));
                }
            }
            if score > best {
                best = score;
                best_mv = m.to_u32();
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        if BZ && !at_bz_horizon && !self.bz_ply[ply as usize + 1].tainted {
                            tainted = false;
                            rep_skipped = false;
                        }
                        self.on_cutoff(b, m, depth, ply);
                        if slmr_mode > 0 && slmr_hist_w > 0 {
                            let bonus = ((depth * depth) as i32 * 16).min(1536);
                            update_stat_hist(&mut self.stat_hist, b.turn as usize, m, bonus);
                            for &tm in &tried_moves[..n_tried] {
                                update_stat_hist(&mut self.stat_hist, b.turn as usize, tm, -bonus);
                            }
                        }
                        break;
                    }
                }
            }
            if slmr_mode > 0 && slmr_hist_w > 0 && n_tried < tried_moves.len() {
                tried_moves[n_tried] = m;
                n_tried += 1;
            }
        }

        if best == i32::MIN {
            if BZ && excluded == 0 {
                self.bz_ply[ply as usize].tainted = true;
            }
            return -MATE + ply as i32;
        }
        if best > alpha_orig && best_mv != 0xFFFF {
            let bm = Move::from_u32(best_mv);
            self.hist_add(
                b.turn as usize,
                bm,
                HIST_SCALE * (depth * depth) as i32,
            );
            if cont_w > 0 {
                self.cont_hist_add(prev_to, bm.to, HIST_SCALE * (depth * depth) as i32);
            }
        }
        if BZ {
            self.bz_ply[ply as usize].tainted = tainted;
        }
        if excluded == 0 && !rep_skipped && !(BZ && tainted) {
            self.finish_node(b, alpha_orig, beta, best, best_mv, depth, ply);
        }
        best
    }

    /// Evaluate `child` via SmallNet futility pre-filter and/or BigNet (or eval cache), updating
    /// `new_depth`. Returns `None` if SmallNet pruned the child immediately.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_and_reduce_child(
        &mut self,
        b: &Board,
        child: &Board,
        kbi: usize,
        depth: u32,
        new_depth: &mut i32,
        alpha: i32,
        best: i32,
        static_eval: i32,
        sn_parent: &mut Option<crate::smallnet::Acc>,
    ) -> Option<i32> {
        let mut cached_eval: Option<(i32, i32)> = None;
        let mut hand_cache: Option<i32> = None;
        if self.fut_sn && self.nnue.is_some() {
            cached_eval = self.ec2_get(child).map(unpack_eval_dis);
            self.work_add(|w| {
                w.ec_lookups += 1;
                if cached_eval.is_some() {
                    w.ec_hits += 1;
                }
            });
            if cached_eval.is_none() {
                let hand = evaluate(child, None, false);
                self.work_add(|w| {
                    w.hand_evals += 1;
                    w.sn_bounds += 1;
                });
                hand_cache = Some(hand);
                let (bt, ct) = (b.turn as usize, child.turn as usize);
                let sn = small_net();
                let pa = sn_parent
                    .get_or_insert_with(|| sn.parent_acc(b.occ[bt], b.occ[1 - bt]));
                let lo = sn.child_bound(
                    pa,
                    b.occ[bt],
                    b.occ[1 - bt],
                    child.occ[ct],
                    child.occ[1 - ct],
                    child.empty().count_ones(),
                    static_eval,
                    hand,
                );
                let sn_d1 = self.knobs[kbi].v[K_SN_D1];
                let sn_pruned = if *new_depth == 1 && sn_d1 > 0 {
                    alpha.saturating_add(lo) >= sn_d1 - 100
                } else {
                    let sn_bias = self.knobs[kbi].v[K_SN_BIAS];
                    *new_depth
                        - (alpha.saturating_add(lo).saturating_add(sn_bias)
                            / self.knobs[kbi].v[K_FUT_DIV])
                            .clamp(0, 64)
                        <= 0
                };
                if sn_pruned && best > -MATE_BOUND {
                    self.heuristic_used = true;
                    self.work_add(|w| {
                        w.children_pruned += 1;
                        w.pruned_sn += 1;
                    });
                    return None;
                }
            }
        }
        let (ce, child_dis) = if let Some(ed) = cached_eval {
            ed
        } else if self.fut_sn && self.nnue.is_some() {
            let (eval, dis) = if let (Some(nn), Some(h)) = (
                self.nnue,
                hand_cache.filter(|_| self.tuple.is_none() && !self.tup_native),
            ) {
                self.work_add(|w| w.big_evals += 1);
                if nn.v2 {
                    nn.eval_with_dis(child, h)
                } else {
                    nn.eval_with_dis(child, 0)
                }
            } else {
                self.leaf_eval_raw_with_dis(child)
            };
            self.ec2_put(child, pack_eval_dis(eval, dis));
            (eval, dis)
        } else {
            self.leaf_eval_with_dis(child)
        };
        let vol_credit = (child_dis * self.knobs[kbi].v[K_FUT_DIS]) >> 7;
        let shortfall = alpha.saturating_add(ce) - vol_credit;
        *new_depth -= (shortfall / self.knobs[kbi].v[K_FUT_DIV]).clamp(0, 64);
        if child_dis > self.knobs[kbi].v[K_FUT_EXT] && *new_depth < depth as i32 {
            *new_depth += 1;
        }
        Some(pack_eval_dis(ce, child_dis))
    }

    #[inline]
    fn hist_add(&mut self, stm: usize, m: Move, add: i32) {
        let (f, t) = order::hist_key(m);
        let e = &mut self.history[stm][f][t];
        *e = (*e + add).clamp(-HIST_MAX, HIST_MAX);
        if e.abs() >= HIST_MAX {
            for row in self.history[stm].iter_mut() {
                for h in row.iter_mut() {
                    *h = *h * 4 / 5;
                }
            }
        }
    }

    /// Continuation history `[prev_to][to]` gravity update clamped to +-16384.
    #[inline]
    fn cont_hist_add(&mut self, prev_to: u8, to: u8, add: i32) {
        if prev_to < 49 {
            let e = &mut self.cont_hist[prev_to as usize][to as usize];
            let cur = *e as i32;
            let bonus = add.clamp(-16384, 16384);
            let next = cur + bonus - (cur * bonus.abs()) / 16384;
            *e = next.clamp(-16384, 16384) as i16;
        }
    }

    #[inline]
    fn on_cutoff(&mut self, _b: &Board, m: Move, _depth: u32, ply: u32) {
        let packed = kill_key(m);
        let k = &mut self.killers[ply as usize];
        if k.0 != packed {
            k.1 = k.0;
            k.0 = packed;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn finish_node(
        &mut self,
        b: &Board,
        alpha_orig: i32,
        beta: i32,
        best: i32,
        best_mv: u32,
        depth: u32,
        ply: u32,
    ) {
        if self.stop {
            return;
        }
        let flag = if best <= alpha_orig {
            FLAG_UPPER
        } else if best >= beta {
            FLAG_LOWER
        } else {
            FLAG_EXACT
        };
        self.tt.store_e(
            b.hash,
            best_mv,
            score_to_tt(best, ply),
            depth as u8,
            flag,
            b.empty().count_ones() as u8,
            self.stack.imp[ply as usize],
        );
    }
}
