//! Iterative-deepening alpha-beta (negamax) search and evaluation dispatch.
//!
//! Layout: `types` (public structs/stats), `tt` (TT + eval cache), `knobs` (`--tune`),
//! `eval` (hand eval), `order` (move scoring + history), `bz` (Botzone rules),
//! `negamax` (recursive search), `root` (ID loop + entrypoints).

mod bz;
mod eval;
mod knobs;
mod lmr;
mod negamax;
mod order;
mod root;
#[cfg(test)]
mod tests;
mod tt;
mod types;

pub use eval::evaluate;
pub use knobs::{
    build_depth_schedule, bundled_knobs, depth_schedule, fut_sn_on, knob_list, knob_table,
    parse_knobs, parse_knobs_on_bundled, relaxed_knob_table, set_depth_schedule_global, set_fut_sn,
    set_knobs, Knobs, KNOB_BUCKETS, KNOB_DEFAULT, KNOB_DEPTH_BANDS, KNOB_NAMES, NKNOB,
};
pub use root::{best_move, set_root_lmr_half, set_root_trace};
pub use tt::{pack_eval_dis, set_ecache_bits, unpack_eval_dis, Tt};
pub use types::{IterSnap, RootDepthTrace, SearchLimits, SearchResult, StopReason, WorkStats};

use bz::{placement_snap, BzPly};
use order::History;
use tt::EvalCache;

use crate::board::{Board, Move, MoveList};
use crate::nnue::Nnue;
use crate::tuple::TupleTable;
use std::time::Duration;

pub const MATE: i32 = 100_000;
pub(super) const MATE_BOUND: i32 = MATE - 2000;
pub(super) const INF: i32 = MATE + 1000;
const FINE_POLL_MS: f64 = 10.0;
pub(super) const MAX_PLY: usize = u8::MAX as usize + 1;

pub(super) fn small_net() -> &'static crate::smallnet::SmallNet {
    static SN: std::sync::OnceLock<crate::smallnet::SmallNet> = std::sync::OnceLock::new();
    SN.get_or_init(crate::smallnet::SmallNet::builtin)
}

/// Pre-allocated per-ply search scratch stacks (reused across searches, zero heap work in tree).
pub(super) struct MoveStack {
    pub(super) lists: Box<[MoveList; MAX_PLY]>,
    pub(super) pre_eval: Box<[i32; MAX_PLY]>,
    pub(super) static_evals: Box<[i32; MAX_PLY]>,
    pub(super) prev_to: Box<[u8; MAX_PLY]>,
    pub(super) path_hash: Box<[u64; MAX_PLY]>,
    pub(super) rep_base: Box<[u32; MAX_PLY]>,
    pub(super) imp: Box<[u8; MAX_PLY]>,
    pub(super) excluded_mv: Box<[u32; MAX_PLY]>,
}

impl MoveStack {
    fn new() -> MoveStack {
        MoveStack {
            lists: Box::new([MoveList::new(); MAX_PLY]),
            pre_eval: Box::new([i32::MIN; MAX_PLY]),
            static_evals: vec![i32::MIN; MAX_PLY].into_boxed_slice().try_into().unwrap(),
            prev_to: vec![255u8; MAX_PLY].into_boxed_slice().try_into().unwrap(),
            path_hash: Box::new([0u64; MAX_PLY]),
            rep_base: Box::new([0u32; MAX_PLY]),
            imp: Box::new([3u8; MAX_PLY]),
            excluded_mv: Box::new([0u32; MAX_PLY]),
        }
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
    fut_sn_override: Option<bool>,
    time_src: fn() -> f64,
    ext_stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    best_sink: Option<std::sync::Arc<std::sync::atomic::AtomicU32>>,
    safety_ms: f64,
    tt: Tt,
    ec: EvalCache,
    ec_imp: u32,
    killers: Box<[(u32, u32); MAX_PLY]>,
    history: Box<History>,
    stat_hist: Box<[[[i16; 49]; 49]; 2]>,
    tuple: Option<&'a TupleTable>,
    nnue: Option<&'a Nnue>,
    policy: Option<&'a crate::policy::Policy>,
    owned_policy: Option<crate::policy::Policy>,
    pol_w: f32,
    pol_min: u32,
    knobs: [Knobs; KNOB_BUCKETS],
    knob_depth: Option<Box<[[Knobs; KNOB_BUCKETS]; KNOB_DEPTH_BANDS]>>,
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
            fut_sn_override: None,
            time_src: native_now_ms,
            ext_stop: None,
            best_sink: None,
            safety_ms: 10.0,
            tt: Tt::new(bits),
            ec: EvalCache::new(),
            ec_imp: 1,
            killers: Box::new([(0, 0); MAX_PLY]),
            history: Box::new([[[0; 49]; 49]; 2]),
            stat_hist: vec![[[0i16; 49]; 49]; 2].into_boxed_slice().try_into().unwrap(),
            tuple: None,
            nnue: None,
            policy: None,
            owned_policy: crate::policy::open_configured(),
            pol_w: crate::policy::env_f32("TI_POLW", 100000.0),
            pol_min: crate::policy::env_f32("TI_POLMIN", 1.0) as u32,
            pol_explicit: false,
            knobs: knob_table(),
            knob_depth: depth_schedule().map(|t| Box::new(*t)),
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

    pub fn set_knob_table(&mut self, table: [Knobs; KNOB_BUCKETS]) {
        self.knobs = table;
        self.knob_depth = None;
    }

    pub fn set_knob_depth_schedule(
        &mut self,
        table: [[Knobs; KNOB_BUCKETS]; KNOB_DEPTH_BANDS],
    ) {
        self.knob_depth = Some(Box::new(table));
    }

    #[inline(always)]
    pub(super) fn knob_at(&self, kbi: usize, depth: u32) -> &Knobs {
        match &self.knob_depth {
            Some(tab) => &tab[(depth.min(20)) as usize][kbi],
            None => &self.knobs[kbi],
        }
    }

    pub fn set_fut_sn_override(&mut self, v: Option<bool>) {
        self.fut_sn_override = v;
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
    pub(super) fn ec2_get(&mut self, b: &Board) -> Option<i32> {
        self.ec.get(b)
    }

    #[inline]
    pub(super) fn ec2_put(&mut self, b: &Board, v: i32) {
        self.ec.put(b, v, self.tt.root_empties as u32, self.ec_imp);
    }

    #[inline(always)]
    pub(super) fn prefetch_child(&self, hash: u64) {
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
    pub(super) fn work_add(&self, f: impl FnOnce(&mut WorkStats)) {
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
    pub(super) fn leaf_eval(&mut self, b: &Board) -> i32 {
        self.leaf_eval_with_dis(b).0
    }

    #[inline]
    pub(super) fn leaf_eval_with_dis(&mut self, b: &Board) -> (i32, i32) {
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
    pub(super) fn leaf_eval_raw_with_dis(&self, b: &Board) -> (i32, i32) {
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
    pub(super) fn publish_best(&self, m: Move) {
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

    /// Full state reset between games (TT, eval cache, killers, history).
    pub fn reset_for_new_game(&mut self) {
        self.tt.clear();
        self.clear_ecache();
        *self.killers = [(0, 0); MAX_PLY];
        *self.history = [[[0; 49]; 49]; 2];
        *self.stat_hist = [[[0i16; 49]; 49]; 2];
    }

    #[inline]
    pub(super) fn check_stop(&mut self) {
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
    pub(super) fn is_classic_rep(&self, ply: u32, child_hash: u64) -> bool {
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
    pub(super) fn push_classic_rep_path(&mut self, m: Move, child_hash: u64, ply: u32) {
        self.stack.path_hash[ply as usize + 1] = child_hash;
        self.stack.rep_base[ply as usize + 1] = if m.is_clone() {
            ply + 1
        } else {
            self.stack.rep_base[ply as usize]
        };
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_bz_child(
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
    pub(super) fn elapsed_ms(&self) -> f64 {
        (self.time_src)() - self.start_ms
    }

    #[inline]
    pub(super) fn elapsed(&self) -> Duration {
        Duration::from_secs_f64((self.elapsed_ms().max(0.0)) / 1000.0)
    }
}
