//! Per-stage runtime search knobs (`--tune`), bundled defaults, and SmallNet global toggle.

pub(super) const RFP_MARGINS: [i32; 4] = [257, 347, 478, 774];
const MB_LMR_MIN_IDX: usize = 6;
const MB_LMR_HALFLIFE: i32 = 47;
const MB_FUT_MIN_IDX: usize = 1;
const MB_FUT_DIV: i32 = 57;
const DIS_RFP_NUM: i32 = 32;
const DIS_FUT_NUM: i32 = 24;
const PC_D: u32 = 6;
const PC_R: u32 = 3;
const PC_T: i32 = 140;
const PC_K: i32 = 32;

/// Search parameters indexed per NNUE empties bucket (`empties * 32 / 50`, LAWS D47).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knobs {
    pub v: [i32; NKNOB],
}

pub const KNOB_BUCKETS: usize = 32;
pub const NKNOB: usize = 44;

pub const KNOB_NAMES: [&str; NKNOB] = [
    "rfp1", "rfp2", "rfp3", "rfp4", "rfp_dis", "iir", "pc_d", "pc_r", "pc_t", "pc_k", "lmr_min",
    "lmr_half", "fut_min", "fut_div", "fut_dis", "fut_ext", "pol", "lmp1", "lmp2", "lmp3", "fp_d",
    "fp_base", "fp_mul", "fp_min", "sn_d1", "sn_bias", "imp_rfp",
    "asp_w", "root_pvs", "root_pol", "root_lmr", "root_tt", "se_d", "se_m",
    "slmr", "slmr_base", "slmr_div", "slmr_pol", "slmr_hist", "slmr_pv", "slmr_imp", "slmr_dis",
    "slmr_dsoft", "slmr_cap",
];

pub(super) const K_RFP: usize = 0;
pub(super) const K_RFP_DIS: usize = 4;
pub(super) const K_IIR: usize = 5;
pub(super) const K_PC_D: usize = 6;
pub(super) const K_PC_R: usize = 7;
pub(super) const K_PC_T: usize = 8;
pub(super) const K_PC_K: usize = 9;
pub(super) const K_LMR_MIN: usize = 10;
pub(super) const K_LMR_HALF: usize = 11;
pub(super) const K_FUT_MIN: usize = 12;
pub(super) const K_FUT_DIV: usize = 13;
pub(super) const K_FUT_DIS: usize = 14;
pub(super) const K_FUT_EXT: usize = 15;
pub(super) const K_POL: usize = 16;
pub(super) const K_LMP: usize = 17;
pub(super) const K_FP_D: usize = 20;
pub(super) const K_FP_BASE: usize = 21;
pub(super) const K_FP_MUL: usize = 22;
pub(super) const K_FP_MIN: usize = 23;
pub(super) const K_SN_D1: usize = 24;
pub(super) const K_SN_BIAS: usize = 25;
pub(super) const K_IMP_RFP: usize = 26;
pub(super) const K_ASP_W: usize = 27;
pub(super) const K_ROOT_PVS: usize = 28;
pub(super) const K_ROOT_POL: usize = 29;
pub(super) const K_ROOT_LMR: usize = 30;
pub(super) const K_ROOT_TT: usize = 31;
pub(super) const K_SE_D: usize = 32;
pub(super) const K_SE_M: usize = 33;
pub(super) const K_SLMR: usize = 34;
pub(super) const K_SLMR_BASE: usize = 35;
pub(super) const K_SLMR_DIV: usize = 36;
pub(super) const K_SLMR_POL: usize = 37;
pub(super) const K_SLMR_HIST: usize = 38;
pub(super) const K_SLMR_PV: usize = 39;
pub(super) const K_SLMR_IMP: usize = 40;
pub(super) const K_SLMR_DIS: usize = 41;
pub(super) const K_SLMR_DSOFT: usize = 42;
pub(super) const K_SLMR_CAP: usize = 43;

pub const KNOB_DEFAULT: Knobs = Knobs {
    v: [
        RFP_MARGINS[0], RFP_MARGINS[1], RFP_MARGINS[2], RFP_MARGINS[3], DIS_RFP_NUM, 4, PC_D as i32,
        PC_R as i32, PC_T, PC_K, MB_LMR_MIN_IDX as i32, MB_LMR_HALFLIFE, MB_FUT_MIN_IDX as i32,
        MB_FUT_DIV, DIS_FUT_NUM, 300, 100, 0, 0, 0, 0, 0, 0, 2, 55, 75, 0, 40, 1, 1,
        1, 1, 7, 2, 1, 20, 220, 20, 32, 64, 32, 16, 12, 0,
    ],
};

const KNOB_RANGE: [(i32, i32); NKNOB] = [
    (0, 5000), (0, 5000), (0, 5000), (0, 5000), (0, 512), (1, 64), (2, 64), (1, 63), (0, 5000),
    (0, 512), (0, 256), (1, 10000), (0, 256), (1, 10000), (0, 512), (0, 16384), (0, 1000),
    (0, 256), (0, 256), (0, 256), (0, 8), (0, 5000), (0, 5000), (1, 256), (0, 500), (0, 300),
    (0, 1000), (0, 1000), (0, 1), (0, 1), (0, 1), (0, 1),
    (0, 32), (1, 100), (0, 2), (-128, 256), (50, 1000), (0, 256), (0, 256), (0, 256), (0, 256),
    (0, 256), (0, 500), (0, 100),
];

static KNOB_TABLE: std::sync::OnceLock<[Knobs; KNOB_BUCKETS]> = std::sync::OnceLock::new();

/// Set process-wide runtime knobs from `name=v` / `name@b=v` comma-separated spec once before search.
pub fn set_knobs(spec: &str) -> Result<(), String> {
    let t = parse_knobs_on(&bundled_knobs(), spec)?;
    KNOB_TABLE
        .set(t)
        .map_err(|_| "--tune: the knob table is already set".to_string())
}

/// Bundled per-stage SPSA-tuned knob table (`data/nnue/knobs_main.txt`).
pub fn bundled_knobs() -> [Knobs; KNOB_BUCKETS] {
    static B: std::sync::OnceLock<[Knobs; KNOB_BUCKETS]> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        parse_knobs_on(
            &[KNOB_DEFAULT; KNOB_BUCKETS],
            include_str!("../../../../data/nnue/knobs_main.txt"),
        )
        .expect("data/nnue/knobs_main.txt is a valid knob table")
    })
}

pub fn parse_knobs(spec: &str) -> Result<[Knobs; KNOB_BUCKETS], String> {
    parse_knobs_on(&[KNOB_DEFAULT; KNOB_BUCKETS], spec)
}

pub fn parse_knobs_on_bundled(spec: &str) -> Result<[Knobs; KNOB_BUCKETS], String> {
    parse_knobs_on(&bundled_knobs(), spec)
}

/// Depth bands for the optional depth-scheduled knob layer (band = remaining depth, 0..=20).
pub const KNOB_DEPTH_BANDS: usize = 21;

static DEPTH_SCHEDULE: std::sync::OnceLock<[[Knobs; KNOB_BUCKETS]; KNOB_DEPTH_BANDS]> =
    std::sync::OnceLock::new();

/// Build per-depth blended tables: band <= d0 uses `lo`, band >= d1 uses `hi`, linear between.
pub fn build_depth_schedule(
    lo: [Knobs; KNOB_BUCKETS],
    hi: [Knobs; KNOB_BUCKETS],
    d0: u32,
    d1: u32,
) -> [[Knobs; KNOB_BUCKETS]; KNOB_DEPTH_BANDS] {
    let (d0, d1) = if d1 <= d0 { (d0, d0 + 1) } else { (d0, d1) };
    std::array::from_fn(|band| {
        let b = band as u32;
        let (num, den): (i32, i32) = if b <= d0 {
            (0, 1)
        } else if b >= d1 {
            (1, 1)
        } else {
            ((b - d0) as i32, (d1 - d0) as i32)
        };
        let mut out = [Knobs { v: [0; NKNOB] }; KNOB_BUCKETS];
        for bi in 0..KNOB_BUCKETS {
            for ki in 0..NKNOB {
                let l = lo[bi].v[ki];
                let h = hi[bi].v[ki];
                out[bi].v[ki] = if den == 1 {
                    if num == 0 { l } else { h }
                } else {
                    l + (h - l) * num / den
                };
            }
        }
        out
    })
}

/// Set the process-wide depth schedule once (CLI experiment flags); searchers pick it up at construction.
pub fn set_depth_schedule_global(
    lo: [Knobs; KNOB_BUCKETS],
    hi: [Knobs; KNOB_BUCKETS],
    d0: u32,
    d1: u32,
) -> Result<(), String> {
    DEPTH_SCHEDULE
        .set(build_depth_schedule(lo, hi, d0, d1))
        .map_err(|_| "--tune-depth: the depth schedule is already set".to_string())
}

pub fn depth_schedule() -> Option<&'static [[Knobs; KNOB_BUCKETS]; KNOB_DEPTH_BANDS]> {
    DEPTH_SCHEDULE.get()
}

/// Mild "almost lossless" anchor table (D3195/D3196): same search shape/ordering and
/// node-saving backbone as the champion, with the risky/aggressive prunes noticeably
/// softer: SmallNet child-prune disabled by the anchor searcher (`set_fut_sn_override(false)`),
/// policy clamp off, ~1.5x RFP margins, 2x ProbCut threshold + deeper start, LMR ~10% lower
/// base/policy, imp*0.75 and capped at 50% of depth, LMP/FP thresholds raised, futility
/// reductions 0.8x (present for all moves), root LMR/policy off. Fast enough for full labels.
pub fn relaxed_knob_table() -> [Knobs; KNOB_BUCKETS] {
    let mut t = bundled_knobs();
    for kb in t.iter_mut() {
        let v = &mut kb.v;
        for i in 0..4 {
            v[K_RFP + i] = (v[K_RFP + i] * 3 / 2).min(5000);
        }
        v[K_RFP_DIS] = (v[K_RFP_DIS] * 5 / 4).min(512);
        v[K_IMP_RFP] = 0;
        v[K_PC_D] = v[K_PC_D].max(7);
        v[K_PC_T] = v[K_PC_T].saturating_mul(2).min(5000);
        v[K_PC_K] = (v[K_PC_K] * 3 / 2).min(512);
        v[K_LMP + 1] = (v[K_LMP + 1] * 4 / 3).clamp(1, 256);
        v[K_LMP + 2] = (v[K_LMP + 2] * 3 / 2).clamp(1, 256);
        v[K_FP_D] = v[K_FP_D].saturating_sub(1).max(0);
        v[K_FP_MUL] = (v[K_FP_MUL] * 3 / 4).max(1);
        v[K_FP_MIN] = v[K_FP_MIN].max(4);
        v[K_FUT_DIV] = (v[K_FUT_DIV] * 5 / 4).max(1);
        v[K_FUT_DIS] = (v[K_FUT_DIS] * 5 / 4).min(512);
        v[K_SLMR_BASE] = (v[K_SLMR_BASE] * 9 / 10).max(1);
        v[K_SLMR_POL] = (v[K_SLMR_POL] * 9 / 10).max(0);
        v[K_SLMR_IMP] = (v[K_SLMR_IMP] * 3 / 4).max(0);
        v[K_SLMR_CAP] = 50;
        v[K_ROOT_LMR] = 0;
        v[K_ROOT_POL] = 0;
        v[K_ROOT_TT] = 1;
    }
    t
}

fn parse_knobs_on(base: &[Knobs; KNOB_BUCKETS], spec: &str) -> Result<[Knobs; KNOB_BUCKETS], String> {
    let mut t = *base;
    for item in spec.split(',').map(str::trim).filter(|x| !x.is_empty()) {
        let (k, v) = item
            .split_once('=')
            .ok_or_else(|| format!("--tune item '{item}': expected name=value"))?;
        let (name, bucket) = match k.split_once('@') {
            Some((n, b)) => {
                let b: usize = b
                    .parse()
                    .map_err(|_| format!("--tune item '{item}': bad bucket"))?;
                if b >= KNOB_BUCKETS {
                    return Err(format!(
                        "--tune item '{item}': bucket must be 0..{}",
                        KNOB_BUCKETS - 1
                    ));
                }
                (n, Some(b))
            }
            None => (k, None),
        };
        let i = KNOB_NAMES
            .iter()
            .position(|n| *n == name)
            .ok_or_else(|| format!("--tune: unknown knob '{name}'"))?;
        let v: i32 = v
            .parse()
            .map_err(|_| format!("--tune item '{item}': value must be an integer"))?;
        let (lo, hi) = KNOB_RANGE[i];
        if v < lo || v > hi {
            return Err(format!("--tune item '{item}': {name} must be in {lo}..{hi}"));
        }
        for (bi, kb) in t.iter_mut().enumerate() {
            if bucket.map_or(true, |b| b == bi) {
                kb.v[i] = v;
            }
        }
    }
    for (bi, kb) in t.iter().enumerate() {
        if kb.v[K_PC_R] >= kb.v[K_PC_D] {
            return Err(format!(
                "--tune: bucket {bi}: pc_r ({}) must be below pc_d ({})",
                kb.v[K_PC_R], kb.v[K_PC_D]
            ));
        }
    }
    Ok(t)
}

/// Emit `name@bucket value` lines for `ti spsa`.
pub fn knob_list() -> String {
    let t = knob_table();
    let mut s = String::new();
    for i in 0..NKNOB {
        for (b, kb) in t.iter().enumerate() {
            s += &format!("{}@{} {}\n", KNOB_NAMES[i], b, kb.v[i]);
        }
    }
    s
}

pub fn knob_table() -> [Knobs; KNOB_BUCKETS] {
    *KNOB_TABLE.get_or_init(bundled_knobs)
}

#[inline(always)]
pub(super) fn knob_bucket(empties: u32) -> usize {
    ((empties as usize) * KNOB_BUCKETS / 50).min(KNOB_BUCKETS - 1)
}

/// Process-wide switch for the SmallNet child-futility pre-filter (`--no-fut-sn` disables).
static FUT_SN_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn fut_sn_on() -> bool {
    FUT_SN_ON.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_fut_sn(on: bool) {
    FUT_SN_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}
