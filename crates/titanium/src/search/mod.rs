//! Iterative-deepening alpha-beta (negamax) search and evaluation dispatch.
//!
//! Search pipeline: TT probe -> RFP / NMP / ProbCut -> static leaf eval ->
//! lazy move generation + SmallNet futility filter -> LMR -> PVS alpha-beta.

mod bz;
mod eval;
mod knobs;
mod order;
#[cfg(test)]
mod tests;
mod tt;

pub use eval::evaluate;
pub use knobs::{
    bundled_knobs, fut_sn_on, knob_list, knob_table, parse_knobs, set_fut_sn, set_knobs, Knobs,
    KNOB_BUCKETS, KNOB_DEFAULT, KNOB_NAMES, NKNOB,
};
pub use tt::{pack_eval_dis, set_ecache_bits, unpack_eval_dis, Tt};

use bz::{bz_terminal_score, bz_terminal_score_counts, placement_snap, terminal_score, BzPly};
use knobs::{
    knob_bucket, K_FP_BASE, K_FP_D, K_FP_MIN, K_FP_MUL, K_FUT_DIS, K_FUT_DIV, K_FUT_EXT, K_FUT_MIN,
    K_IIR, K_LMP, K_LMR_HALF, K_LMR_MIN, K_PC_D, K_PC_K, K_PC_R, K_PC_T, K_POL, K_RFP, K_RFP_DIS,
    K_SN_BIAS, K_SN_D1,
};
use order::{gen_and_score_into, kill_key, History, HIST_MAX, HIST_SCALE};
use tt::{score_from_tt, score_to_tt, EvalCache, FLAG_EXACT, FLAG_LOWER, FLAG_UPPER};

use crate::board::{box1, Board, Move, MoveList, SQUARES};
use crate::nnue::Nnue;
use crate::tuple::TupleTable;
use std::time::Duration;

pub const MATE: i32 = 100_000;
pub(super) const MATE_BOUND: i32 = MATE - 2000;
const INF: i32 = MATE + 1000;
const FINE_POLL_MS: f64 = 10.0;
pub(super) const MAX_PLY: usize = u8::MAX as usize + 1;

fn small_net() -> &'static crate::smallnet::SmallNet {
    static SN: std::sync::OnceLock<crate::smallnet::SmallNet> = std::sync::OnceLock::new();
    SN.get_or_init(crate::smallnet::SmallNet::builtin)
}

/// Pre-allocated per-ply search scratch stacks (reused across searches, zero heap work in tree).
struct MoveStack {
    lists: Box<[MoveList; MAX_PLY]>,
    pre_eval: Box<[i32; MAX_PLY]>,
    path_hash: Box<[u64; MAX_PLY]>,
    rep_base: Box<[u32; MAX_PLY]>,
    imp: Box<[u8; MAX_PLY]>,
}

impl MoveStack {
    fn new() -> MoveStack {
        MoveStack {
            lists: Box::new([MoveList::new(); MAX_PLY]),
            pre_eval: Box::new([i32::MIN; MAX_PLY]),
            path_hash: Box::new([0u64; MAX_PLY]),
            rep_base: Box::new([0u32; MAX_PLY]),
            imp: Box::new([3u8; MAX_PLY]),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Completed,
    Time,
    Nodes,
}

#[derive(Clone, Debug)]
pub struct SearchLimits {
    pub time: Option<Duration>,
    pub max_nodes: Option<u64>,
    pub max_depth: u8,
}

impl Default for SearchLimits {
    fn default() -> Self {
        SearchLimits {
            time: Some(Duration::from_millis(1000)),
            max_nodes: None,
            max_depth: u8::MAX,
        }
    }
}

/// Per-iteration telemetry snapshot for `ti analyze` / `ti insight`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IterSnap {
    pub depth: u8,
    pub score: i32,
    pub nodes: u64,
    pub ms: u32,
    pub rfh: u8,
    pub mirage: bool,
    pub pv: [Move; 4],
    pub pv_len: u8,
}

impl Default for IterSnap {
    fn default() -> Self {
        Self {
            depth: 0,
            score: 0,
            nodes: 0,
            ms: 0,
            rfh: 0,
            mirage: false,
            pv: [Move::PASS; 4],
            pv_len: 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SearchResult {
    pub best: Option<Move>,
    pub score: i32,
    pub depth: u32,
    pub nodes: u64,
    pub elapsed: Duration,
    pub stopped_by: Option<StopReason>,
    pub iters: Vec<IterSnap>,
}

/// Node/eval breakdown counters collected during one search.
#[derive(Clone, Copy, Debug, Default)]
pub struct WorkStats {
    pub children_pruned: u64,
    pub big_evals: u64,
    pub sn_bounds: u64,
    pub hand_evals: u64,
    pub ec_lookups: u64,
    pub ec_hits: u64,
    pub terminals: u64,
    pub tt_cuts: u64,
    pub rfp_cuts: u64,
    pub null_cuts: u64,
    pub probcut_cuts: u64,
    pub leaves: u64,
    pub ttmove_cuts: u64,
    pub pruned_sn: u64,
    pub made_unscored: u64,
    pub entered: u64,
    pub fp_breaks: u64,
}

impl WorkStats {
    pub fn add(&mut self, o: &WorkStats) {
        self.children_pruned += o.children_pruned;
        self.big_evals += o.big_evals;
        self.sn_bounds += o.sn_bounds;
        self.hand_evals += o.hand_evals;
        self.ec_lookups += o.ec_lookups;
        self.ec_hits += o.ec_hits;
        self.terminals += o.terminals;
        self.tt_cuts += o.tt_cuts;
        self.rfp_cuts += o.rfp_cuts;
        self.null_cuts += o.null_cuts;
        self.probcut_cuts += o.probcut_cuts;
        self.leaves += o.leaves;
        self.ttmove_cuts += o.ttmove_cuts;
        self.pruned_sn += o.pruned_sn;
        self.made_unscored += o.made_unscored;
        self.entered += o.entered;
        self.fp_breaks += o.fp_breaks;
    }

    pub fn breakdown(&self, nodes: u64) -> String {
        let cuts = self.terminals
            + self.tt_cuts
            + self.rfp_cuts
            + self.null_cuts
            + self.probcut_cuts
            + self.leaves
            + self.ttmove_cuts;
        format!(
            "nodes={} entered={} [expanded={} ttmove_cut={} tt={} rfp={} null={} probcut={} leaf={} term={}] child_pruned_sn={} child_pruned_eval={} child_unscored={} fp_break={} big={} sn={} ec_hit={}/{}",
            nodes,
            self.entered,
            self.entered.saturating_sub(cuts) + self.ttmove_cuts,
            self.ttmove_cuts,
            self.tt_cuts,
            self.rfp_cuts,
            self.null_cuts,
            self.probcut_cuts,
            self.leaves,
            self.terminals,
            self.pruned_sn,
            self.children_pruned.saturating_sub(self.pruned_sn),
            self.made_unscored,
            self.fp_breaks,
            self.big_evals,
            self.sn_bounds,
            self.ec_hits,
            self.ec_lookups
        )
    }
}

pub struct Searcher<'a> {
    pub nodes: u64,
    entered: u64,
    work: std::cell::Cell<WorkStats>,
    deadline_ms: Option<f64>,
    poll_mask: u64,
    start_ms: f64,
    stop: bool,
    stop_reason: StopReason,
    node_limit: Option<u64>,
    heuristic_used: bool,
    fut_sn: bool,
    time_src: fn() -> f64,
    ext_stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    best_sink: Option<std::sync::Arc<std::sync::atomic::AtomicU32>>,
    safety_ms: f64,
    tt: Tt,
    ec: EvalCache,
    ec_imp: u32,
    killers: Box<[(u32, u32); MAX_PLY]>,
    history: Box<History>,
    tuple: Option<&'a TupleTable>,
    nnue: Option<&'a Nnue>,
    policy: Option<&'a crate::policy::Policy>,
    owned_policy: Option<crate::policy::Policy>,
    pol_w: f32,
    pol_min: u32,
    knobs: [Knobs; KNOB_BUCKETS],
    pol_explicit: bool,
    tup_native: bool,
    stack: MoveStack,
    bz_snaps: Vec<(u64, u64)>,
    bz_base_offset: usize,
    bz_start_ply: u32,
    bz_max_plies: u32,
    bz_ply: Box<[BzPly; MAX_PLY]>,
    bz_banned: Vec<(u64, u64)>,
}

fn native_now_ms() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static BOOT: OnceLock<Instant> = OnceLock::new();
    BOOT.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

impl Default for Searcher<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> Searcher<'a> {
    pub fn new() -> Searcher<'static> {
        Searcher::with_main_network()
    }

    pub fn new_unconfigured() -> Searcher<'a> {
        Searcher::with_tt_bits_unconfigured(20)
    }

    pub fn with_tt_bits(bits: usize) -> Searcher<'static> {
        let mut searcher = Searcher::with_tt_bits_unconfigured(bits);
        searcher.set_nnue(Some(Nnue::bundled_static()));
        searcher
    }

    pub fn with_tt_bits_unconfigured(bits: usize) -> Searcher<'a> {
        Searcher {
            nodes: 0,
            entered: 0,
            work: std::cell::Cell::new(WorkStats::default()),
            deadline_ms: None,
            poll_mask: 63,
            start_ms: 0.0,
            stop: false,
            stop_reason: StopReason::Completed,
            node_limit: None,
            heuristic_used: false,
            fut_sn: true,
            time_src: native_now_ms,
            ext_stop: None,
            best_sink: None,
            safety_ms: 10.0,
            tt: Tt::new(bits),
            ec: EvalCache::new(),
            ec_imp: 1,
            killers: Box::new([(0, 0); MAX_PLY]),
            history: Box::new([[[0; 49]; 49]; 2]),
            tuple: None,
            nnue: None,
            policy: None,
            owned_policy: crate::policy::open_configured(),
            pol_w: crate::policy::env_f32("TI_POLW", 100000.0),
            pol_min: crate::policy::env_f32("TI_POLMIN", 1.0) as u32,
            pol_explicit: false,
            knobs: knob_table(),
            tup_native: false,
            stack: MoveStack::new(),
            bz_snaps: Vec::with_capacity(MAX_PLY + 64),
            bz_base_offset: 0,
            bz_start_ply: 0,
            bz_max_plies: u32::MAX,
            bz_ply: Box::new([BzPly::default(); MAX_PLY]),
            bz_banned: Vec::with_capacity(256),
        }
    }

    pub fn with_main_network() -> Searcher<'static> {
        Searcher::with_tt_bits(20)
    }

    pub fn set_policy(&mut self, p: Option<&'a crate::policy::Policy>, w: f32, min_depth: u32) {
        self.policy = p;
        self.owned_policy = None;
        self.pol_w = w;
        self.pol_min = min_depth;
        self.pol_explicit = true;
    }

    pub fn set_nnue(&mut self, n: Option<&'a Nnue>) {
        self.nnue = n;
        if !self.pol_explicit {
            if self.owned_policy.is_none() {
                self.owned_policy = crate::policy::open_configured();
            }
            self.policy = None;
        }
        self.clear_ecache();
    }

    pub fn set_tuple(&mut self, t: Option<&'a TupleTable>) {
        self.tuple = t;
        self.clear_ecache();
    }

    pub fn set_tuple_native(&mut self, native: bool) {
        self.tup_native = native;
        self.clear_ecache();
    }

    fn clear_ecache(&mut self) {
        self.ec.clear();
    }

    #[inline]
    fn ec2_get(&mut self, b: &Board) -> Option<i32> {
        self.ec.get(b)
    }

    #[inline]
    fn ec2_put(&mut self, b: &Board, v: i32) {
        self.ec.put(b, v, self.tt.root_empties as u32, self.ec_imp);
    }

    #[inline(always)]
    fn prefetch_child(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let pe = self.ec.slot_ptr(hash);
            let pt = self.tt.slot_ptr(hash);
            unsafe {
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(pe);
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(pt);
            }
        }
    }

    #[inline(always)]
    fn work_add(&self, f: impl FnOnce(&mut WorkStats)) {
        let mut w = self.work.get();
        f(&mut w);
        self.work.set(w);
    }

    pub fn work_stats(&self) -> WorkStats {
        let mut w = self.work.get();
        w.entered = self.entered;
        w
    }

    #[inline]
    fn leaf_eval(&mut self, b: &Board) -> i32 {
        self.leaf_eval_with_dis(b).0
    }

    #[inline]
    fn leaf_eval_with_dis(&mut self, b: &Board) -> (i32, i32) {
        self.work_add(|w| w.ec_lookups += 1);
        if let Some(v) = self.ec2_get(b) {
            self.work_add(|w| w.ec_hits += 1);
            return unpack_eval_dis(v);
        }
        let (eval, dis) = self.leaf_eval_raw_with_dis(b);
        self.ec2_put(b, pack_eval_dis(eval, dis));
        (eval, dis)
    }

    #[inline]
    fn leaf_eval_raw_with_dis(&self, b: &Board) -> (i32, i32) {
        self.work_add(|w| {
            if self.nnue.is_some() {
                w.big_evals += 1;
            } else {
                w.hand_evals += 1;
            }
        });
        match self.nnue {
            Some(nn) if nn.v2 => nn.eval_with_dis(b, evaluate(b, self.tuple, self.tup_native)),
            Some(nn) => nn.eval_with_dis(b, 0),
            None => (evaluate(b, self.tuple, self.tup_native), 0),
        }
    }

    pub fn set_safety_ms(&mut self, ms: f64) {
        self.safety_ms = ms.clamp(0.0, 1000.0);
    }

    pub fn set_best_sink(&mut self, sink: Option<std::sync::Arc<std::sync::atomic::AtomicU32>>) {
        self.best_sink = sink;
    }

    #[inline]
    fn publish_best(&self, m: Move) {
        if let Some(s) = &self.best_sink {
            s.store(1 + m.to_u32(), std::sync::atomic::Ordering::Relaxed);
        }
    }

    pub fn set_stop_flag(&mut self, f: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        self.ext_stop = f;
    }

    pub fn set_time_source(&mut self, f: fn() -> f64) {
        self.time_src = f;
    }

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

    /// Full state reset between games (TT, eval cache, killers, history).
    pub fn reset_for_new_game(&mut self) {
        self.tt.clear();
        self.clear_ecache();
        *self.killers = [(0, 0); MAX_PLY];
        *self.history = [[[0; 49]; 49]; 2];
    }

    #[inline]
    fn check_stop(&mut self) {
        if let Some(nl) = self.node_limit {
            if self.nodes >= nl {
                self.stop = true;
                self.stop_reason = StopReason::Nodes;
                return;
            }
        }
        if self.entered & self.poll_mask == 0 {
            if let Some(f) = &self.ext_stop {
                if f.load(std::sync::atomic::Ordering::Relaxed) {
                    self.stop = true;
                    self.stop_reason = StopReason::Time;
                    return;
                }
            }
            if let Some(dl) = self.deadline_ms {
                let now = (self.time_src)();
                if now >= dl {
                    self.stop = true;
                    self.stop_reason = StopReason::Time;
                } else if dl - now < FINE_POLL_MS {
                    self.poll_mask = 0;
                }
            }
        }
    }

    /// Check whether non-clone `child_hash` repeats an ancestor in the current stone-count epoch.
    #[inline]
    fn is_classic_rep(&self, ply: u32, child_hash: u64) -> bool {
        let base = self.stack.rep_base[ply as usize] as usize;
        if (ply as usize) < base + 1 {
            return false;
        }
        let mut i = ply as usize - 1;
        loop {
            if self.stack.path_hash[i] == child_hash {
                return true;
            }
            if i < base + 2 {
                return false;
            }
            i -= 2;
        }
    }

    #[inline(always)]
    fn push_classic_rep_path(&mut self, m: Move, child_hash: u64, ply: u32) {
        self.stack.path_hash[ply as usize + 1] = child_hash;
        self.stack.rep_base[ply as usize + 1] = if m.is_clone() {
            ply + 1
        } else {
            self.stack.rep_base[ply as usize]
        };
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn push_bz_child(
        &mut self,
        b: &Board,
        m: Move,
        ply: u32,
        cur_v: usize,
        rbase: usize,
        ban_start: usize,
        n_banned: usize,
        mut c_snap: (u64, u64),
    ) {
        if m.is_clone() || n_banned == 0 {
            c_snap = placement_snap(b, m);
        }
        self.bz_snaps[cur_v + 1] = c_snap;
        self.bz_ply[ply as usize + 1] = BzPly {
            rep_base: if m.is_clone() {
                (cur_v + 1) as u32
            } else {
                rbase as u32
            },
            ban_start: (ban_start + n_banned) as u16,
            tainted: false,
        };
    }

    #[inline]
    fn negamax<const BZ: bool>(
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
        } else if b.game_over() {
            self.work_add(|w| w.terminals += 1);
            return terminal_score(b, ply);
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
                    (n_banned, banned_overflow) = self.collect_bz_bans_cold(cur_v, rbase, ban_start);
                }
            }
        }
        let mut tainted = BZ && at_bz_horizon;

        // TT probe and IIR on TT miss.
        let is_pv = beta - alpha > 1;
        let alpha_orig = alpha;
        let mut tt_mv: u32 = 0;
        let mut depth = depth;
        let kbi = knob_bucket(b.empty().count_ones());
        if let Some(e) = self.tt.probe_e(b.hash, b.empty().count_ones() as u8) {
            tt_mv = e.mv;
            if !(BZ && (n_banned > 0 || at_bz_horizon)) && e.depth as u32 >= depth {
                let s = score_from_tt(e.score, ply);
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

        let (raw, node_dis) = if pre != i32::MIN {
            unpack_eval_dis(pre)
        } else {
            self.ec_imp = 1;
            self.leaf_eval_with_dis(b)
        };
        let static_eval = raw;

        // Reverse futility pruning (fail-low): standing pat + margin still below alpha.
        if !is_pv
            && null_allowed
            && !(BZ && (n_banned > 0 || at_bz_horizon))
            && ply > 0
            && depth <= 4
            && alpha.abs() < MATE_BOUND
            && beta.abs() < MATE_BOUND
            && static_eval
                + self.knobs[kbi].v[K_RFP + (depth.max(1) - 1) as usize]
                + ((node_dis * self.knobs[kbi].v[K_RFP_DIS]) >> 7)
                < alpha
        {
            self.heuristic_used = true;
            self.work_add(|w| w.rfp_cuts += 1);
            return alpha;
        }

        // Null-move pruning (R = 3) when enough clone targets remain and board isn't forced-pass dense.
        if null_allowed && !BZ && depth > 2 && beta.abs() < MATE_BOUND {
            let clone_targets = (box1(b.occ[b.turn as usize]) & b.empty()).count_ones();
            if clone_targets >= 11
                && (b.piece_cnt[0] as u32 + b.piece_cnt[1] as u32) * 50 < 26 * SQUARES as u32
            {
                let child = b.make_pass();
                self.stack.imp[ply as usize + 1] = 0;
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

        // ProbCut: shallow null-window check at elevated beta scaled by disagreement.
        if null_allowed
            && !(BZ && (n_banned > 0 || at_bz_horizon))
            && ply > 0
            && depth >= self.knobs[kbi].v[K_PC_D] as u32
            && beta - alpha == 1
            && beta.abs() < MATE_BOUND
        {
            let (pc_t, pc_k) = (self.knobs[kbi].v[K_PC_T], self.knobs[kbi].v[K_PC_K]);
            let pc_beta = beta + pc_t + ((node_dis * pc_k) >> 7);
            if pc_beta < MATE_BOUND && static_eval + 50 >= pc_beta - 2 * pc_t {
                let score = self.negamax::<BZ>(
                    b,
                    pc_beta - 1,
                    pc_beta,
                    depth - self.knobs[kbi].v[K_PC_R] as u32,
                    ply,
                    false,
                );
                if self.stop {
                    return 0;
                }
                let pc_tainted = BZ && self.bz_ply[ply as usize].tainted;
                if BZ {
                    self.bz_ply[ply as usize].tainted = false;
                }
                if score >= pc_beta && score < MATE_BOUND && !pc_tainted && !at_bz_horizon {
                    self.heuristic_used = true;
                    self.work_add(|w| w.probcut_cuts += 1);
                    return score - (pc_beta - beta);
                }
            }
        }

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
        let mut skip_tt_mv: u32 = 0;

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
                    let child = b.make(m);
                    self.nodes += 1;
                    if !BZ && !m.is_clone() && self.is_classic_rep(ply, child.hash) {
                        rep_skipped = true;
                    } else {
                        self.prefetch_child(child.hash);
                        self.ec_imp = 1;
                        self.stack.imp[ply as usize + 1] = 3;
                        if BZ {
                            self.push_bz_child(b, m, ply, cur_v, rbase, ban_start, n_banned, c_snap);
                        } else {
                            self.push_classic_rep_path(m, child.hash, ply);
                        }
                        let score =
                            -self.negamax::<BZ>(&child, -beta, -alpha, depth - 1, ply + 1, true);
                        if self.stop {
                            return 0;
                        }
                        if BZ && self.bz_ply[ply as usize + 1].tainted {
                            tainted = true;
                        }
                        move_idx = 1;
                        if score <= alpha {
                            self.hist_add(b.turn as usize, m, -((depth * depth) as i32));
                        }
                        best = score;
                        best_mv = m.to_u32();
                        if score > alpha {
                            alpha = score;
                            if alpha >= beta {
                                self.on_cutoff(b, m, depth, ply);
                                if best > alpha_orig && best_mv != 0xFFFF {
                                    self.hist_add(
                                        b.turn as usize,
                                        m,
                                        HIST_SCALE * (depth * depth) as i32,
                                    );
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

        {
            let active_pol = if self.pol_explicit {
                self.policy
            } else {
                self.owned_policy.as_ref()
            };
            match (active_pol, self.nnue) {
                (Some(pol), Some(_)) if depth >= self.pol_min => {
                    let list = &mut self.stack.lists[ply as usize];
                    gen_and_score_into::<true, true>(
                        b,
                        list,
                        skip_tt_mv,
                        ply,
                        &self.killers,
                        &self.history,
                        Some((pol.head(b), {
                            let k = self.knobs[kbi].v[K_POL];
                            if k == 100 {
                                self.pol_w
                            } else {
                                self.pol_w * k as f32 / 100.0
                            }
                        })),
                    );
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
                        None,
                    );
                }
            }
            if self.stack.lists[ply as usize].is_empty() && skip_tt_mv == 0 {
                self.heuristic_used = true;
                let static_eval = self.leaf_eval(b);
                self.finish_node(b, alpha_orig, beta, static_eval, 0xFFFF, depth, ply);
                return static_eval;
            }
        }

        let mut sn_parent: Option<crate::smallnet::Acc> = None;
        let mut lmr_cnt = 0i32;
        loop {
            if !at_bz_horizon
                && best > -MATE_BOUND
                && alpha < MATE_BOUND
                && (!BZ || n_banned == 0)
                && !self.stack.lists[ply as usize].is_empty()
            {
                let kn = &self.knobs[kbi].v;
                if move_idx >= kn[K_LMR_MIN] as usize
                    && depth as i32 * kn[K_LMR_HALF] / (kn[K_LMR_HALF] + lmr_cnt) <= 0
                {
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

            let m = {
                let list = &mut self.stack.lists[ply as usize];
                if list.is_empty() {
                    break;
                }
                list.pop_best()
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
            if !BZ {
                self.push_classic_rep_path(m, child.hash, ply);
            }

            let mut new_depth = depth as i32;
            if move_idx >= self.knobs[kbi].v[K_LMR_MIN] as usize && !at_bz_horizon {
                let half = self.knobs[kbi].v[K_LMR_HALF];
                new_depth = depth as i32 * half / (half + lmr_cnt);
                lmr_cnt += 1;
            }

            let mut child_eval = i32::MIN;
            if move_idx >= self.knobs[kbi].v[K_FUT_MIN] as usize
                && !at_bz_horizon
                && new_depth > 0
                && alpha.abs() < MATE_BOUND
            {
                let mut cached_eval: Option<(i32, i32)> = None;
                let mut hand_cache: Option<i32> = None;
                if self.fut_sn && self.nnue.is_some() {
                    cached_eval = self.ec2_get(&child).map(unpack_eval_dis);
                    self.work_add(|w| {
                        w.ec_lookups += 1;
                        if cached_eval.is_some() {
                            w.ec_hits += 1;
                        }
                    });
                    if cached_eval.is_none() {
                        let hand = evaluate(&child, None, false);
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
                        let sn_pruned = if new_depth == 1 && sn_d1 > 0 {
                            alpha.saturating_add(lo) >= sn_d1 - 100
                        } else {
                            let sn_bias = self.knobs[kbi].v[K_SN_BIAS];
                            new_depth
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
                            move_idx += 1;
                            continue;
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
                            nn.eval_with_dis(&child, h)
                        } else {
                            nn.eval_with_dis(&child, 0)
                        }
                    } else {
                        self.leaf_eval_raw_with_dis(&child)
                    };
                    self.ec2_put(&child, pack_eval_dis(eval, dis));
                    (eval, dis)
                } else {
                    self.leaf_eval_with_dis(&child)
                };
                child_eval = pack_eval_dis(ce, child_dis);
                let vol_credit = (child_dis * self.knobs[kbi].v[K_FUT_DIS]) >> 7;
                let shortfall = alpha.saturating_add(ce) - vol_credit;
                new_depth -= (shortfall / self.knobs[kbi].v[K_FUT_DIV]).clamp(0, 64);
                if child_dis > self.knobs[kbi].v[K_FUT_EXT] && new_depth < depth as i32 {
                    new_depth += 1;
                }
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
                        break;
                    }
                }
            }
        }

        if best == i32::MIN {
            if BZ {
                self.bz_ply[ply as usize].tainted = true;
            }
            return -MATE + ply as i32;
        }
        if best > alpha_orig && best_mv != 0xFFFF {
            self.hist_add(
                b.turn as usize,
                Move::from_u32(best_mv),
                HIST_SCALE * (depth * depth) as i32,
            );
        }
        if BZ {
            self.bz_ply[ply as usize].tainted = tainted;
        }
        if !rep_skipped && !(BZ && tainted) {
            self.finish_node(b, alpha_orig, beta, best, best_mv, depth, ply);
        }
        best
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
        }
        self.tt.step_age();
        for side in self.history.iter_mut() {
            for row in side.iter_mut() {
                for h in row.iter_mut() {
                    *h = (*h * 3) / 4;
                }
            }
        }
        let root_tt = self.tt.probe_e(b.hash, b.empty().count_ones() as u8);
        let tt_mv = root_tt.map(|e| e.mv).unwrap_or(0);
        {
            let (kill, hist) = (&self.killers, &self.history);
            let root = &mut self.stack.lists[0];
            gen_and_score_into::<false, false>(b, root, tt_mv, 0, kill, hist, None);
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

        let mut has_completed_iter = false;
        result.iters = Vec::with_capacity(24);

        for depth in 1..=limits.max_depth.max(1) {
            self.heuristic_used = false;
            let mut alpha = -INF;
            let mut best_this = None;
            let mut best_score = i32::MIN;
            let mut rfh: u8 = 0;
            self.stack.path_hash[0] = b.hash;
            self.stack.rep_base[0] = 0;
            if BZ {
                self.bz_banned.clear();
                self.bz_ply[0] = BzPly::default();
            }
            for i in 0..n_root {
                let m = root_moves[i];
                let child = b.make(m);
                self.nodes += 1;
                self.stack.imp[1] = 3;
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
                let score =
                    -self.negamax::<BZ>(&child, -INF, -alpha, u32::from(depth - 1), 1, true);
                if self.stop {
                    break;
                }
                if score > best_score {
                    best_score = score;
                    best_this = Some(m);
                    if score > alpha {
                        alpha = score;
                        if i > 0 {
                            rfh = rfh.saturating_add(1);
                        }
                    }
                    if !(has_completed_iter && result.score >= MATE_BOUND && best_score < result.score)
                    {
                        self.publish_best(m);
                    }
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
                            root_moves[pos] = root_moves[0];
                            root_moves[0] = m;
                        }
                    }
                }
            }
            if self.stop {
                break;
            }
            if (best_score >= MATE_BOUND && u32::from(depth) >= (MATE - best_score) as u32)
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

    #[inline]
    fn elapsed_ms(&self) -> f64 {
        (self.time_src)() - self.start_ms
    }

    #[inline]
    fn elapsed(&self) -> Duration {
        Duration::from_secs_f64((self.elapsed_ms().max(0.0)) / 1000.0)
    }
}

pub fn best_move(b: &Board, limits: &SearchLimits) -> SearchResult {
    Searcher::with_main_network().search(b, limits)
}
