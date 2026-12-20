//! Search limits, iteration telemetry snapshots, results, and work breakdown counters.

use crate::board::Move;
use std::time::Duration;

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

/// Per-iteration root telemetry (D3188): depth-matched root move scores, best move,
/// nodes and exact flag from one normal search (no extra searches).
#[derive(Clone, Debug, Default)]
pub struct RootDepthTrace {
    pub depth: u8,
    pub best: Option<Move>,
    pub score: i32,
    pub nodes: u64,
    pub exact: bool,
    pub moves: Vec<(Move, i32)>,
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
    /// Per-move root scores (side-to-move POV cp) from the last completed iteration.
    pub root_scores: Vec<(Move, i32)>,
    /// True iff every entry in `root_scores` was evaluated without sibling fail-low clamping.
    pub root_scores_exact: bool,
    /// Per-depth root telemetry when enabled (experiment/tuning only; empty by default).
    pub root_trace: Vec<RootDepthTrace>,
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
