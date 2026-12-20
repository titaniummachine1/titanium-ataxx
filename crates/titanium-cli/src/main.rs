//! Titanium CLI - native testing harness for the engine.
//!
//! Commands (all take --net <file.s1|none> = eval preset, no env vars):
//!   bench [--depth N] [--net F]      search speed from the start position
//!   serve [--net F]                  UAI engine (the hub's gates drive it)
//!   perft [depth]                    movegen node counts (mirror cross-checked)
//!   sperft ...                       speed truth suite
//!
//! Games and labels are made ONLY by the hub generator / labeller / gate commands, which verify they run the current
//! main engine (LAWS A12, D927); the old selfplay / label / labelbin / match commands were deleted for that reason.

use std::fs;
use std::io::{self, BufRead, Write};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use titanium::{Board, Move, SearchLimits, Searcher};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    // exact full-strength search without the lossy futility small net (D112); any command, `serve` included
    if args
        .iter()
        .any(|x| x == "--no-fut-sn" || x == "--exact-search")
    {
        titanium::search::set_fut_sn(false);
    }
    // --policy <bundled|FILE|none>: the move-ordering policy head (default: the bundled head, which applies to the bundled net only)
    if let Some(p) = flag_str(&args, "--policy") {
        titanium::policy::configure(&p);
    }
    // --ecache-bits N: eval cache size (log2 entries, default 22 = 32 MB ranked layout; D575/D606)
    if let Some(n) = flag_int(&args, "--ecache-bits") {
        titanium::search::set_ecache_bits(n as usize);
    }
    // --root-lmr-half H: root LMR halflife override (D3170)
    if let Some(h) = flag_int(&args, "--root-lmr-half") {
        titanium::search::set_root_lmr_half(h as i32);
    }
    // --root-trace 0|1: capture per-depth root telemetry in SearchResult (D3188)
    if let Some(v) = flag_int(&args, "--root-trace") {
        titanium::search::set_root_trace(v != 0);
    }
    // --tune a=1,b@3=2: search knobs per NNUE empties bucket (D1326; `tune-list` prints every knob and its default)
    if let Some(t) = flag_str(&args, "--tune") {
        if let Err(e) = titanium::search::set_knobs(&t) {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    }
    // --tune-depth-lo/hi SPEC --tune-depth-d0 N --tune-depth-d1 M: depth-scheduled knobs
    // (remaining-depth bands d0..d1 linearly blend lo->hi tables; default off = bit-identical)
    if flag_str(&args, "--tune-depth-lo").is_some() || flag_str(&args, "--tune-depth-hi").is_some() {
        let d0 = flag_int(&args, "--tune-depth-d0").unwrap_or(4).max(0) as u32;
        let d1 = flag_int(&args, "--tune-depth-d1").unwrap_or(12).max(0) as u32;
        let lo = match flag_str(&args, "--tune-depth-lo") {
            Some(s) => match titanium::search::parse_knobs_on_bundled(&s) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            },
            None => titanium::search::bundled_knobs(),
        };
        let hi = match flag_str(&args, "--tune-depth-hi") {
            Some(s) => match titanium::search::parse_knobs_on_bundled(&s) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            },
            None => titanium::search::bundled_knobs(),
        };
        if let Err(e) = titanium::search::set_depth_schedule_global(lo, hi, d0, d1) {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    }
    match cmd {
        "tune-list" => {
            print!("{}", titanium::search::knob_list());
            ExitCode::SUCCESS
        }
        "info" => {
            let nn = load_nnue_opt(&args);
            print!("{}", titanium::config::report(nn.as_ref()));
            ExitCode::SUCCESS
        }
        "perft" => perft_cmd(first_int(&args).unwrap_or(4) as u32, &args),
        "bench" => bench_cmd(
            depth_flag(&args, 8),
            flag_str(&args, "--tuple"),
            args.iter().any(|x| x == "--tuple-native"),
            network_flag(&args),
        ),
        "pareto-eval" => pareto_eval_cmd(&args),
        "pareto-refgen" => pareto_refgen_cmd(&args),
        "pareto-unbiased" => pareto_unbiased_cmd(&args),
        "pareto-relabel" => pareto_relabel_cmd(&args),
        "pareto-compare" => pareto_compare_cmd(&args),
        "bestmove" => bestmove_cmd(
            positional_str(&args).or_else(|| Some(Board::start().to_string())),
            Some(flag_int_alias(&args, "--time-limit-ms", "--time").unwrap_or(1000) as u64),
            max_depth_flag(&args),
            network_flag(&args),
            bz_default(&args),
        ),
        "snparity" => snparity_cmd(flag_str(&args, "--ref")),
        "nnbench" => nnbench_cmd(
            flag_str(&args, "--boards"),
            flag_str(&args, "--tuple"),
            network_flag(&args),
        ),
        "nndump" => nndump_cmd(flag_str(&args, "--in"), flag_str(&args, "--out")),
        "s57dump" => s57dump_cmd(
            flag_str(&args, "--in"),
            flag_str(&args, "--out"),
            flag_str(&args, "--tuple"),
        ),
        "nnevaldump" => nnevaldump_cmd(network_flag(&args), flag_str(&args, "--boards")),
        "nneval" => nneval_cmd(
            network_flag(&args),
            flag_str(&args, "--boards"),
            flag_str(&args, "--tuple"),
        ),
        "play" => play_cmd(
            flag_int_alias(&args, "--time-limit-ms", "--time").unwrap_or(1000) as u64,
            max_depth_flag(&args),
            network_flag(&args),
            bz_default(&args),
        ),
        "show" => show_cmd(),
        "genbench" => genbench_cmd(flag_int(&args, "--iters").unwrap_or(200_000) as u64),
        "serve" => serve_cmd(
            flag_int(&args, "--tt-bits").unwrap_or(20) as usize,
            flag_str(&args, "--tuple"),
            args.iter().any(|x| x == "--tuple-native"),
            network_flag(&args),
            max_depth_flag(&args),
            bz_default(&args),
        ),
        "sperft" => sperft_cmd(
            depth_flag(&args, 8),
            flag_int(&args, "--games").unwrap_or(8) as usize,
            flag_str(&args, "--tuple"),
            args.iter().any(|x| x == "--tuple-native"),
            network_flag(&args),
        ),
        "treebook" => treebook_cmd(
            flag_int(&args, "--target").unwrap_or(50_000) as usize,
            flag_int(&args, "--max-ply").unwrap_or(10) as usize,
            flag_int_alias(&args, "--node-limit", "--nodes").unwrap_or(400) as u64,
            flag_int(&args, "--margin").unwrap_or(35) as i32,
            flag_int(&args, "--max-abs").unwrap_or(120) as i32,
            network_flag(&args),
            flag_str(&args, "--out"),
        ),
        _ => {
            print_help();
            ExitCode::SUCCESS
        }
    }
}

fn print_help() {
    println!(
        "titanium-cli - Ataxx engine test harness\n\
         \n\
         USAGE: --network <bundled|FILE|none> selects the big NNUE (default: bundled main network).\n\
         \x20 --max-depth 1..255 limits iterative deepening; --nnue and --depth remain aliases.\n\
         \x20 --exact-search disables the fast futility filter; --no-fut-sn remains an alias.\n\
         \x20 Botzone rules are the DEFAULT for every search (the data is Botzone); --classic selects classic Ataxx rules.\n\
         \x20 titanium-cli bench [--max-depth N] [--network FILE]  search speed benchmark\n\
         \x20 titanium-cli serve [--max-depth 30] [--bz]          UAI engine (30 is the Botzone cap)\n\
         \x20 titanium-cli sperft [--max-depth N] [--games N] search throughput suite\n\
         \n\
         Games, labels and gates: the hub only (LAWS A12).\n\
         \n\
         Board string: 49 chars, rows top->bottom, chars . x o # then side b|w.\n\
         Squares: a1 = bottom-left, g7 = top-right. Moves like e2e3 or e2-e3."
    );
}

// ---------- arg helpers ----------

/// Botzone rules are the DEFAULT for every CLI search, because the whole dataset and every Botzone game are Botzone
/// rules; only the literal `--classic` selects classic Ataxx rules. Kept in one place so no entry point can silently
/// default to classic (the mistake that produced invalid proof-efficiency numbers on 2026-11-23).
fn bz_default(args: &[String]) -> bool {
    !args.iter().any(|x| x == "--classic")
}

fn first_int(args: &[String]) -> Option<i64> {
    args.get(1)?.parse().ok()
}

fn flag_int(args: &[String], name: &str) -> Option<i64> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

fn flag_str(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn flag_int_alias(args: &[String], primary: &str, legacy: &str) -> Option<i64> {
    flag_int(args, primary).or_else(|| flag_int(args, legacy))
}

fn flag_str_alias(args: &[String], primary: &str, legacy: &str) -> Option<String> {
    flag_str(args, primary).or_else(|| flag_str(args, legacy))
}

fn network_flag(args: &[String]) -> Option<String> {
    flag_str_alias(args, "--network", "--nnue")
}

fn max_depth_flag(args: &[String]) -> u8 {
    flag_int_alias(args, "--max-depth", "--depth")
        .map(|d| d.clamp(1, i64::from(u8::MAX)) as u8)
        .unwrap_or(u8::MAX)
}

fn depth_flag(args: &[String], default: u8) -> u8 {
    flag_int_alias(args, "--max-depth", "--depth")
        .map(|d| d.clamp(1, i64::from(u8::MAX)) as u8)
        .unwrap_or(default)
}

fn positional_str(args: &[String]) -> Option<String> {
    args.get(1).filter(|a| !a.starts_with("--")).cloned()
}

// ---------- perft ----------

fn mirror(b: &Board) -> Board {
    let flip = |mut bb: u64| -> u64 {
        let mut out = 0u64;
        while bb != 0 {
            let sq = bb.trailing_zeros();
            bb &= bb - 1;
            out |= 1u64 << (sq / 7 * 7 + (6 - sq % 7));
        }
        out
    };
    let mut m = Board {
        occ: [flip(b.occ[1]), flip(b.occ[0])],
        blockers: flip(b.blockers),
        turn: 1 - b.turn,
        passes: b.passes,
        ply: b.ply,
        piece_cnt: [b.piece_cnt[1], b.piece_cnt[0]],
        blocker_cnt: b.blockers.count_ones() as u8,
        hash: 0,
        // PST rows are file-symmetric: color-swap + file-mirror negates.
        pst: -b.pst,
    };
    m.hash = if m.turn == 1 { titanium::ZOB_SIDE } else { 0 };
    for c in 0..2 {
        let mut bb = m.occ[c];
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            m.hash ^= titanium::ZOB_PIECE[c][sq];
        }
    }
    m
}

/// D1394: `perft N` = pair perft (one clone per source, mirror-checked); `--lib` = libataxx counts (clone once per
/// destination, passes); `--tt [--mb M] [--canon D | --no-canon] [--tt-min D]` = single-thread hashed perft (iterative 1..N,
/// one table; keys are D4-canonical from depth D = 3 by default when there are no blockers); `--positions` =
/// the 8 sperft positions (the 14-15 Gnps measurement of exp/max-nps, D1393) instead of the start position.
fn perft_cmd(depth: u32, args: &[String]) -> ExitCode {
    let lib = args.iter().any(|a| a == "--lib");
    let tt = args.iter().any(|a| a == "--tt");
    let multi = args.iter().any(|a| a == "--positions");
    if lib || tt || multi {
        let boards = if multi { sperft_positions(8) } else { vec![Board::start()] };
        let mb = flag_int(args, "--mb").unwrap_or(512) as usize;
        let kind = if tt { "hashed (TT) libataxx" } else if lib { "libataxx" } else { "pair (one clone per source)" };
        println!("perft {kind}, single thread, {} position(s){}", boards.len(), if tt { format!(", table {mb} MB") } else { String::new() });
        let mut table = if tt { Some(titanium::perft::PerftTable::new(mb)) } else { None };
        if let Some(tab) = table.as_mut() {
            if let Some(v) = flag_int(args, "--tt-min") {
                tab.tt_min = (v as u32).max(2);
            }
            // symmetry-canonical keys are exact only without blockers
            // default canon 3 (D1399: d8 1.47 s vs 5.4 s plain); --no-canon = plain keys (bryanQeaton / faeries style)
            let canon = if args.iter().any(|a| a == "--no-canon") { None } else { Some(flag_int(args, "--canon").unwrap_or(3) as u32) };
            if let Some(v) = canon {
                if boards.iter().all(|b| b.blockers == 0) {
                    tab.canon_min = v.max(2);
                }
            }
            println!("  tt_min {} canon_min {}", tab.tt_min, if tab.canon_min == u32::MAX { "off".to_string() } else { tab.canon_min.to_string() });
        }
        let t0 = Instant::now();
        for d in 1..=depth {
            let t = Instant::now();
            let mut n = 0u64;
            for b in &boards {
                let (me, opp, e) = titanium::perft::rel(b);
                n += match table.as_mut() {
                    Some(tab) => titanium::perft::perft_tt(me, opp, e, d, tab),
                    None if lib => titanium::perft::perft_lib(me, opp, e, d),
                    None => titanium::perft_bb(me, opp, b.blockers, d),
                };
            }
            let s = t.elapsed().as_secs_f64();
            println!("  depth {d:>2}: {n:>18} nodes  {:>10.3} s  {:>10.2} Mnps", s, n as f64 / s.max(1e-9) / 1e6);
        }
        println!("  total time {:.3} s", t0.elapsed().as_secs_f64());
        return ExitCode::SUCCESS;
    }
    let start = Board::start();
    let mirrored = mirror(&start);
    println!("Perft from the start position (cross-checked against mirrored board):");
    for d in 1..=depth {
        let t = Instant::now();
        let n = titanium::perft_bb(start.occ[0], start.occ[1], start.blockers, d);
        let m = titanium::perft_bb(mirrored.occ[0], mirrored.occ[1], mirrored.blockers, d);
        let status = if n == m { "ok" } else { "MISMATCH" };
        println!(
            "  depth {d}: {:>10} nodes  ({:>10.1} knps)  mirror={m} [{status}]",
            n,
            n as f64 / t.elapsed().as_secs_f64() / 1000.0
        );
        if n != m {
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

// ---------- bench ----------

/// Shipped champion: main runs this unless --tuple says otherwise.
pub const DEFAULT_TUP: &str = "data/nnue/tupS57v2.tup";

/// Shipped NNUE (since 2026-10-26: stage-1 retrain on the full relabel, sha e11827d1, +132 Elo @5k vs the previous
/// c4829350; int16 fast path): serve / match run it when --nnue is
/// absent; file missing = S57 fallback; `--nnue none` = explicit S57-only escape hatch. With the NNUE active and no
/// --tuple the tuple defaults to none (the gated config `--tuple none --nnue`).
pub const DEFAULT_NNUE: &str = "bundled";

fn resolve_nnue_spec(spec: &Option<String>) -> Option<String> {
    match spec {
        None => Some(DEFAULT_NNUE.to_string()),
        Some(s) if s.is_empty() => Some(DEFAULT_NNUE.to_string()),
        Some(s) => Some(s.clone()),
    }
}

fn load_nnue_spec(spec: &Option<String>) -> Result<Option<titanium::nnue::Nnue>, String> {
    let mut net = match spec.as_deref() {
        None | Some("none") => None,
        Some("bundled") => Some(titanium::nnue::Nnue::bundled()),
        Some(path) => Some(
            titanium::nnue::Nnue::load(path)
                .map_err(|e| format!("network {path}: {e}"))?,
        ),
    };
    if let Some(n) = net.as_mut() {
        n.drop_f32_reference();
    }
    Ok(net)
}

/// The big net selected by --network/--nnue (default: bundled); a bad file stops the program with a message.
fn load_nnue_opt(args: &[String]) -> Option<titanium::nnue::Nnue> {
    let spec = resolve_nnue_spec(&flag_str_alias(args, "--network", "--nnue"));
    match load_nnue_spec(&spec) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    }
}

fn network_description(spec: &Option<String>) -> &str {
    match spec.as_deref() {
        None | Some("none") => "disabled (legacy eval)",
        Some("bundled") => "bundled main NNUE",
        Some(path) => path,
    }
}

fn eff_tuple_spec(tup: &Option<String>, nnue: &Option<String>) -> Option<String> {
    if tup.is_none() && nnue.as_deref().is_some_and(|n| n != "none") {
        Some("none".to_string())
    } else {
        tup.clone()
    }
}

/// Flag absent = champion default (main is always strongest out of the box).
/// --tuple none = pure hand eval (explicit escape hatch for A/B).
/// --tuple <path> = that .tup additive table. Owned table, borrowed by the
/// searcher (same zero-refcount pattern as the net).
fn load_tuple_preset(spec: &Option<String>) -> Result<Option<titanium::TupleTable>, String> {
    match spec {
        None => match titanium::TupleTable::load(DEFAULT_TUP) {
            Ok(t) => Ok(Some(t)),
            Err(e) => Err(format!("champion {DEFAULT_TUP} missing: {e}")),
        },
        Some(s) if s == "none" || s.is_empty() => Ok(None),
        Some(s) => match titanium::TupleTable::load(s) {
            Ok(t) => Ok(Some(t)),
            Err(e) => Err(format!("tuple file bad ({s}): {e}")),
        },
    }
}

// ---------------- D3177 fixed-node/fixed-depth Pareto evaluator ----------------
#[derive(Clone)]
struct RefFrame {
    board: Board,
    moves: Vec<(u32, i32)>,
    best_q: i32,
    bucket: usize,
    depth: u8,
}

fn make_ref_frame(c0: u64, c1: u64, ct: u8, qlist: Vec<(u32, i32)>, depth: u8) -> Option<RefFrame> {
    let stones = (c0 | c1).count_ones();
    if stones < 5 || stones >= 49 || ct > 1 {
        return None;
    }
    if qlist.is_empty() {
        return None;
    }
    let best_q = qlist.iter().map(|&(_, q)| q).max().unwrap();
    if best_q <= -1200 || best_q.abs() >= 29000 {
        return None;
    }
    if qlist.iter().filter(|&&(_, q)| q == best_q).count() > 3 {
        return None;
    }
    let board = Board::from_occ(c0, c1, 0, ct);
    let empties = board.empty().count_ones() as usize;
    let bucket = ((empties * 32) / 50).min(31);
    Some(RefFrame { board, moves: qlist, best_q, bucket, depth })
}

#[derive(Clone, Copy, Default)]
struct EvalMetric {
    regret: f64,
    blunder: bool,
    huber: f64,
    value_err: f64,
    nodes: u64,
    depth: u32,
}

fn ref_move_key(m: Move) -> u32 {
    if m.is_clone() {
        (63u16 << 8) as u32 | m.to as u32
    } else {
        ((m.from as u32) << 8) | m.to as u32
    }
}

fn pareto_parse_frame(body: &[u8]) -> Option<RefFrame> {
    if body.len() < 36 {
        return None;
    }
    let u64at = |o: usize| u64::from_le_bytes(body[o..o + 8].try_into().unwrap());
    let c0 = u64at(16);
    let c1 = u64at(24);
    let ct = body[33];
    let n = u16::from_le_bytes(body[34..36].try_into().unwrap()) as usize;
    let mut qlist: Vec<(u32, i32)> = Vec::new();
    for i in 0..n {
        let o = 36 + i * 4;
        if o + 4 > body.len() {
            break;
        }
        let mv = u16::from_le_bytes(body[o..o + 2].try_into().unwrap());
        let q = i16::from_le_bytes(body[o + 2..o + 4].try_into().unwrap()) as i32;
        if mv == 0xFFF {
            continue;
        }
        let from = (mv >> 6) as u8;
        let to = (mv & 63) as u8;
        if to >= 49 {
            continue;
        }
        let key = if from == 62 {
            ((63u16 << 8) | to as u16) as u32
        } else if from < 49 {
            ((from as u32) << 8) | to as u32
        } else {
            continue;
        };
        qlist.push((key, q));
    }
    make_ref_frame(c0, c1, ct, qlist, 0)
}

fn pareto_parse_ptune_file(path: &str, depth_sel: u8, out: &mut Vec<RefFrame>) -> Result<usize, String> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if data.len() < 12 || &data[0..8] != b"PTUNEv3\0" {
        return Err(format!("{path}: not PTUNEv3"));
    }
    let npos = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let mut p = 12usize;
    let mut loaded = 0usize;
    for _ in 0..npos {
        if p + 24 > data.len() {
            break;
        }
        let c0 = u64::from_le_bytes(data[p..p + 8].try_into().unwrap());
        let c1 = u64::from_le_bytes(data[p + 8..p + 16].try_into().unwrap());
        let ct = data[p + 16];
        p += 20; // c0,c1,turn,pad3
        let ntr = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        let mut traces: Vec<(u8, bool, Vec<(u32, i32)>)> = Vec::with_capacity(ntr);
        for _ in 0..ntr {
            if p + 24 > data.len() {
                break;
            }
            let depth = data[p];
            let exact = data[p + 1] != 0;
            let nm = u16::from_le_bytes(data[p + 2..p + 4].try_into().unwrap()) as usize;
            let _nodes = u64::from_le_bytes(data[p + 4..p + 12].try_into().unwrap());
            let _score = i32::from_le_bytes(data[p + 12..p + 16].try_into().unwrap());
            // p+16..24 reserved header (total trace header 24 bytes)
            p += 24;
            let mut qlist = Vec::with_capacity(nm);
            for _ in 0..nm {
                if p + 4 > data.len() {
                    break;
                }
                let mv = u16::from_le_bytes(data[p..p + 2].try_into().unwrap());
                let q = i16::from_le_bytes(data[p + 2..p + 4].try_into().unwrap()) as i32;
                p += 4;
                if mv == 0xFFF {
                    continue;
                }
                let from = (mv >> 6) as u8;
                let to = (mv & 63) as u8;
                if to >= 49 {
                    continue;
                }
                let key = if from == 62 {
                    ((63u16 << 8) | to as u16) as u32
                } else if from < 49 {
                    ((from as u32) << 8) | to as u32
                } else {
                    continue;
                };
                qlist.push((key, q));
            }
            traces.push((depth, exact, qlist));
        }
        let chosen = if depth_sel > 0 {
            traces.iter().find(|(d, _, _)| *d == depth_sel)
        } else {
            // deepest clean trace at depth >= 10; discard shallow/fail-low fallback junk
            let mut best: Option<&(u8, bool, Vec<(u32, i32)>)> = None;
            for tr in &traces {
                if tr.0 >= 10
                    && make_ref_frame(c0, c1, ct, tr.2.clone(), tr.0).is_some()
                    && best.map(|b| tr.0 > b.0).unwrap_or(true)
                {
                    best = Some(tr);
                }
            }
            best
        };
        if let Some(&(depth, _exact, ref qlist)) = chosen {
            if let Some(fr) = make_ref_frame(c0, c1, ct, qlist.clone(), depth) {
                out.push(fr);
                loaded += 1;
            }
        }
    }
    Ok(loaded)
}

fn pareto_parse_frames_from(path: &str, out: &mut Vec<RefFrame>, counts: Option<&mut [usize; 32]>, quota: usize) -> Result<usize, String> {
    use std::io::Read;
    let f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut rd = std::io::BufReader::with_capacity(1 << 20, f);
    let mut body = Vec::new();
    let mut scanned = 0usize;
    let mut counts = counts;
    loop {
        if let Some(c) = counts.as_ref() {
            if c.iter().all(|&x| x >= quota) {
                break;
            }
        }
        let mut lb = [0u8; 4];
        if rd.read_exact(&mut lb).is_err() {
            break;
        }
        let len = u32::from_le_bytes(lb) as usize;
        if len < 36 || len > 8192 {
            break;
        }
        body.resize(len, 0);
        if rd.read_exact(&mut body).is_err() {
            break;
        }
        scanned += 1;
        let Some(fr) = pareto_parse_frame(&body) else { continue };
        if let Some(c) = counts.as_mut() {
            if c[fr.bucket] >= quota {
                continue;
            }
            c[fr.bucket] += 1;
        }
        out.push(fr);
    }
    Ok(scanned)
}

fn pareto_load_refs(path: &str, max_pos: usize, depth_sel: u8) -> Result<Vec<RefFrame>, String> {
    let p = std::path::Path::new(path);
    if p.is_dir() {
        let mut files: Vec<_> = std::fs::read_dir(p)
            .map_err(|e| format!("{path}: {e}"))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|x| x.extension().and_then(|s| s.to_str()) == Some("bin"))
            .collect();
        files.sort();
        let mut out = Vec::new();
        for f in files {
            let fp = f.to_string_lossy().to_string();
            let head = std::fs::read(&fp).map_err(|e| format!("{fp}: {e}"))?;
            if head.len() >= 8 && &head[0..8] == b"PTUNEv3\0" {
                pareto_parse_ptune_file(&fp, depth_sel, &mut out)?;
            } else {
                pareto_parse_frames_from(&fp, &mut out, None, usize::MAX)?;
            }
        }
        let mut hist = [0usize; 64];
        for fr in &out {
            hist[fr.depth.min(63) as usize] += 1;
        }
        let hd: Vec<String> = hist
            .iter()
            .enumerate()
            .filter(|(_, &c)| c > 0)
            .map(|(d, c)| format!("d{d}:{c}"))
            .collect();
        eprintln!(
            "pareto-eval: loaded {} cached ref positions from dir {path} depth_sel={depth_sel} depths=[{}]",
            out.len(),
            hd.join(",")
        );
        Ok(out)
    } else {
        let per_bucket = (max_pos / 32).max(1);
        let mut counts = [0usize; 32];
        let mut out = Vec::new();
        let scanned = pareto_parse_frames_from(path, &mut out, Some(&mut counts), per_bucket)?;
        eprintln!(
            "pareto-eval: loaded {} ref positions from {path} (scanned {scanned}, per-bucket quota {per_bucket})",
            out.len()
        );
        Ok(out)
    }
}

fn ref_pack_move(m: Move) -> u16 {
    if m.is_clone() {
        ((62u16) << 6) | m.to as u16
    } else {
        (((m.from as u16) & 63) << 6) | m.to as u16
    }
}

fn ref_frame_bytes(c0: u64, c1: u64, turn: u8, moves: &[(Move, i32)]) -> Vec<u8> {
    let mut body = Vec::with_capacity(40 + moves.len() * 4);
    body.extend_from_slice(&c0.to_le_bytes());
    body.extend_from_slice(&c1.to_le_bytes());
    body.extend_from_slice(&c0.to_le_bytes());
    body.extend_from_slice(&c1.to_le_bytes());
    body.push(turn);
    body.push(turn);
    let nm = moves.iter().filter(|(m, _)| !m.is_pass()).take(u16::MAX as usize).count();
    body.extend_from_slice(&(nm as u16).to_le_bytes());
    for &(m, q) in moves.iter().filter(|(m, _)| !m.is_pass()).take(nm) {
        body.extend_from_slice(&ref_pack_move(m).to_le_bytes());
        body.extend_from_slice(&(q.clamp(-30000, 30000) as i16).to_le_bytes());
    }
    while body.len() % 4 != 0 {
        body.push(0);
    }
    let mut out = Vec::with_capacity(body.len() + 4);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn pareto_refgen_cmd(args: &[String]) -> ExitCode {
    use std::io::Read;
    titanium::search::set_root_trace(true);
    let shards_dir = match flag_str(args, "--shards-dir") {
        Some(s) => s,
        None => {
            eprintln!("pareto-refgen: --shards-dir <rootq_full> required");
            return ExitCode::FAILURE;
        }
    };
    let out_dir = match flag_str(args, "--out-dir") {
        Some(s) => s,
        None => {
            eprintln!("pareto-refgen: --out-dir <dir> required");
            return ExitCode::FAILURE;
        }
    };
    let shard_count = flag_int(args, "--shard-count").unwrap_or(128).max(1) as usize;
    let max_pos = flag_int(args, "--ref-positions").unwrap_or(4000).max(1) as usize;
    let depth = flag_int(args, "--depth").unwrap_or(14).clamp(2, 30) as u8;
    let frames_per_shard = flag_int(args, "--frames-per-shard").unwrap_or(3000).max(1) as usize;
    let seed = flag_int(args, "--seed").unwrap_or(0x1234_5678_9ABC_DEF).max(1) as u64;
    let best_only = args.iter().any(|x| x == "--best-only");
    let full_window = args.iter().any(|x| x == "--full-window");
    let win_floor = flag_int(args, "--window-floor").unwrap_or(800) as i32;
    let win_ceil = flag_int(args, "--window-ceil").unwrap_or(400) as i32;
    let threads = flag_int(args, "--threads").unwrap_or(8).clamp(1, 64) as usize;
    let nnue_spec = resolve_nnue_spec(&network_flag(args));
    let nn = match load_nnue_spec(&nnue_spec) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("pareto-refgen: {e}");
            return ExitCode::FAILURE;
        }
    };
    let per_bucket = (max_pos + 28) / 29;
    eprintln!(
        "pareto-refgen: net={}, shards={shard_count}, target={} (per_bucket={per_bucket}x15), depth={depth}, frames/shard={frames_per_shard}, threads={threads}",
        network_description(&nnue_spec),
        per_bucket * 15
    );
    // Deterministic reservoir sampling per bucket across all shards.
    let mut rng: u64 = seed;
    let mut next = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut counts = [0usize; 32];
    let mut slots: Vec<Vec<(u64, u64, u8)>> = vec![Vec::new(); 32];
    let mut seen: std::collections::HashSet<(u64, u64, u8)> = std::collections::HashSet::new();
    let mut scanned = 0usize;
    for sidx in 0..shard_count {
        let path = format!("{shards_dir}/s{sidx:04}.bin");
        let Ok(f) = std::fs::File::open(&path) else { continue };
        let mut rd = std::io::BufReader::with_capacity(1 << 20, f);
        let mut body = Vec::new();
        for _ in 0..frames_per_shard {
            let mut lb = [0u8; 4];
            if rd.read_exact(&mut lb).is_err() {
                break;
            }
            let len = u32::from_le_bytes(lb) as usize;
            if len < 36 || len > 8192 {
                break;
            }
            body.resize(len, 0);
            if rd.read_exact(&mut body).is_err() {
                break;
            }
            scanned += 1;
            let u64at = |o: usize| u64::from_le_bytes(body[o..o + 8].try_into().unwrap());
            let c0 = u64at(16);
            let c1 = u64at(24);
            let ct = body[33];
            let stones = (c0 | c1).count_ones();
            if stones < 5 || stones >= 49 || ct > 1 || !seen.insert((c0, c1, ct)) {
                continue;
            }
            let empties = 49 - stones as usize;
            let b = ((empties * 32) / 50).min(28);
            counts[b] += 1;
            if slots[b].len() < per_bucket {
                slots[b].push((c0, c1, ct));
            } else {
                let j = (next() % counts[b] as u64) as usize;
                if j < per_bucket {
                    slots[b][j] = (c0, c1, ct);
                }
            }
        }
    }
    let mut positions: Vec<(u64, u64, u8)> = Vec::new();
    for b in 0..29 {
        positions.extend_from_slice(&slots[b]);
    }
    eprintln!(
        "pareto-refgen: scanned {scanned} frames, sampled {} positions (bucket counts 0..28: {:?})",
        positions.len(),
        (0..29).map(|b| slots[b].len()).collect::<Vec<_>>()
    );
    if positions.is_empty() {
        eprintln!("pareto-refgen: no positions sampled");
        return ExitCode::FAILURE;
    }
    let _ = std::fs::create_dir_all(&out_dir);
    let chunk_size = 8usize;
    let nchunks = (positions.len() + chunk_size - 1) / chunk_size;
    let meta = format!(
        "magic=PAREREF4\ntrace=per_depth\nnet={:?}\ndepth={depth}\nshard_count={shard_count}\nseed={seed}\nframes_per_shard={frames_per_shard}\nper_bucket={per_bucket}\npositions={}\nchunk_size={chunk_size}\nchunks={nchunks}\n",
        nnue_spec,
        positions.len()
    );
    let mp = format!("{out_dir}/meta.txt");
    if let Ok(old) = std::fs::read_to_string(&mp) {
        if old != meta {
            eprintln!("pareto-refgen: {out_dir} meta differs; use a fresh --out-dir");
            return ExitCode::FAILURE;
        }
    } else if let Err(e) = std::fs::write(&mp, meta.as_bytes()) {
        eprintln!("pareto-refgen: write {mp}: {e}");
        return ExitCode::FAILURE;
    }
    let positions = std::sync::Arc::new(positions);
    let mut todo = Vec::new();
    for id in 0..nchunks {
        let p = format!("{out_dir}/chunk_{id:05}.bin");
        let ok = std::fs::metadata(&p).map(|m| m.len() > 0).unwrap_or(false);
        if !ok {
            todo.push(id);
        }
    }
    eprintln!(
        "pareto-refgen: {nchunks} chunks ({} cached, {} to compute), acc {out_dir}",
        nchunks - todo.len(),
        todo.len()
    );
    let todo = std::sync::Arc::new(todo);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let nt = threads.min(todo.len().max(1));
    let results: Vec<Result<(), String>> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..nt {
            let positions = std::sync::Arc::clone(&positions);
            let todo = std::sync::Arc::clone(&todo);
            let next = &next;
            let out_dir = &out_dir;
            let nn_ref = nn.as_ref();
            hs.push(s.spawn(move || -> Result<(), String> {
                let mut se = Searcher::new_unconfigured();
                se.set_nnue(nn_ref);
                loop {
                    let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= todo.len() {
                        break;
                    }
                    if std::path::Path::new("C:/gitProjects/STOP_ALL").exists() {
                        return Err("stopped by C:/gitProjects/STOP_ALL".into());
                    }
                    let id = todo[idx];
                    let lo = id * chunk_size;
                    let hi = (lo + chunk_size).min(positions.len());
                    let mut bytes = Vec::new();
                    bytes.extend_from_slice(b"PTUNEv3\0");
                    bytes.extend_from_slice(&((hi - lo) as u32).to_le_bytes());
                    for &(c0, c1, ct) in &positions[lo..hi] {
                        let b = Board::from_occ(c0, c1, 0, ct);
                        se.reset_for_new_game();
                        let r = se.search_bz(
                            &b,
                            &SearchLimits {
                                time: None,
                                max_nodes: None,
                                max_depth: depth,
                            },
                        );
                        let traces = r.root_trace;
                        if traces.is_empty() {
                            return Err(format!("refgen: chunk {id} has no root trace"));
                        }
                        bytes.extend_from_slice(&c0.to_le_bytes());
                        bytes.extend_from_slice(&c1.to_le_bytes());
                        bytes.push(ct);
                        bytes.extend_from_slice(&[0u8; 3]);
                        bytes.extend_from_slice(&(traces.len() as u32).to_le_bytes());
                        for tr in &traces {
                            bytes.push(tr.depth);
                            bytes.push(if tr.exact { 1 } else { 0 });
                            let ms: Vec<(Move, i32)> = tr
                                .moves
                                .iter()
                                .copied()
                                .filter(|(m, _)| !m.is_pass())
                                .take(u16::MAX as usize)
                                .collect();
                            bytes.extend_from_slice(&(ms.len() as u16).to_le_bytes());
                            bytes.extend_from_slice(&tr.nodes.to_le_bytes());
                            bytes.extend_from_slice(&tr.score.to_le_bytes());
                            let bk = tr.best.map(ref_move_key).unwrap_or(0);
                            bytes.extend_from_slice(&bk.to_le_bytes());
                            bytes.extend_from_slice(&0u32.to_le_bytes());
                            for (m, q) in ms {
                                bytes.extend_from_slice(&ref_pack_move(m).to_le_bytes());
                                bytes.extend_from_slice(&(q.clamp(-30000, 30000) as i16).to_le_bytes());
                            }
                        }
                    }
                    let p = format!("{out_dir}/chunk_{id:05}.bin");
                    let tmp = format!("{p}.tmp");
                    std::fs::write(&tmp, &bytes).map_err(|e| format!("{tmp}: {e}"))?;
                    std::fs::rename(&tmp, &p).map_err(|e| format!("{p}: {e}"))?;
                    eprintln!("pareto-refgen: chunk {}/{} saved ({} positions)", id + 1, nchunks, hi - lo);
                }
                Ok(())
            }));
        }
        hs.into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("refgen worker panicked".into())))
            .collect()
    });
    for r in results {
        if let Err(e) = r {
            eprintln!("pareto-refgen: {e}");
            return ExitCode::FAILURE;
        }
    }
    eprintln!("pareto-refgen: DONE {nchunks} chunks -> {out_dir}");
    ExitCode::SUCCESS
}

// ---------------- D3194 de-biased anchor diagnostic ----------------
fn pareto_unbiased_cmd(args: &[String]) -> ExitCode {
    let Some(shard) = flag_str(args, "--ref-shard") else {
        eprintln!("pareto-unbiased: --ref-shard <dir> required");
        return ExitCode::FAILURE;
    };
    let max_pos = flag_int(args, "--ref-positions").unwrap_or(300) as usize;
    let ref_depth_sel = flag_int(args, "--ref-depth").unwrap_or(0).clamp(0, 63) as u8;
    let ref_limit = flag_int(args, "--ref-limit").unwrap_or(300).max(0) as usize;
    let find_nodes = flag_int(args, "--find-nodes").unwrap_or(30000).max(1) as u64;
    let find_depth = flag_int(args, "--find-depth").unwrap_or(0).clamp(0, 63) as u8;
    let anchor_depth = flag_int(args, "--anchor-depth").unwrap_or(12).clamp(2, 20) as u8;
    let max_disagree = flag_int(args, "--max-disagree").unwrap_or(120).max(1) as usize;
    let threads = flag_int(args, "--threads").unwrap_or(8).clamp(1, 64) as usize;
    let dump_path = flag_str(args, "--dump");
    // Unbiased anchor is always policy-clamp-free.
    
    let nnue_spec = resolve_nnue_spec(&network_flag(args));
    let nn = match load_nnue_spec(&nnue_spec) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("pareto-unbiased: {e}");
            return ExitCode::FAILURE;
        }
    };
    let refs = match pareto_load_refs(&shard, max_pos, ref_depth_sel) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("pareto-unbiased: {e}");
            return ExitCode::FAILURE;
        }
    };
    if refs.is_empty() {
        eprintln!("pareto-unbiased: no clean reference frames loaded");
        return ExitCode::FAILURE;
    }
    let refs: Vec<RefFrame> = if ref_limit > 0 && ref_limit < refs.len() {
        let step = refs.len() as f64 / ref_limit as f64;
        (0..ref_limit)
            .map(|i| refs[((i as f64 + 0.5) * step) as usize % refs.len()].clone())
            .collect()
    } else {
        refs
    };
    eprintln!(
        "pareto-unbiased: refs={} find={} anchor_depth={} threads={threads} network={}",
        refs.len(),
        if find_depth > 0 {
            format!("depth:{find_depth}")
        } else {
            format!("nodes:{find_nodes}")
        },
        anchor_depth,
        network_description(&nnue_spec)
    );
    let base_knobs = titanium::search::bundled_knobs();
    let cand_knobs = titanium::search::knob_table();
    let relaxed = titanium::search::relaxed_knob_table();
    let refs = std::sync::Arc::new(refs);

    #[derive(Clone)]
    struct Dis {
        idx: usize,
        base: Move,
        cand: Move,
        base_nodes: u64,
        cand_nodes: u64,
    }
    // Phase 1: base (bundled champion) vs candidate (--tune) chosen moves.
    let per_thread = (refs.len() + threads - 1) / threads;
    let disagree: Vec<Dis> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for ti in 0..threads {
            let lo = ti * per_thread;
            if lo >= refs.len() {
                break;
            }
            let hi = (lo + per_thread).min(refs.len());
            let refs = std::sync::Arc::clone(&refs);
            let nn_ref = nn.as_ref();
            hs.push(s.spawn(move || -> Vec<Dis> {
                let find_limits = if find_depth > 0 {
                    SearchLimits {
                        time: None,
                        max_nodes: None,
                        max_depth: find_depth,
                    }
                } else {
                    SearchLimits {
                        time: None,
                        max_nodes: Some(find_nodes),
                        max_depth: 255,
                    }
                };
                let mut out = Vec::new();
                let mut sb = Searcher::new_unconfigured();
                sb.set_nnue(nn_ref);
                sb.set_knob_table(base_knobs);
                let mut sc = Searcher::new_unconfigured();
                sc.set_nnue(nn_ref);
                sc.set_knob_table(cand_knobs);
                for (off, fr) in refs[lo..hi].iter().enumerate() {
                    sb.reset_for_new_game();
                    let rb = sb.search_bz(&fr.board, &find_limits);
                    sc.reset_for_new_game();
                    let rc = sc.search_bz(&fr.board, &find_limits);
                    if let (Some(mb), Some(mc)) = (rb.best, rc.best) {
                        if ref_move_key(mb) != ref_move_key(mc) {
                            out.push(Dis {
                                idx: lo + off,
                                base: mb,
                                cand: mc,
                                base_nodes: rb.nodes,
                                cand_nodes: rc.nodes,
                            });
                        }
                    }
                }
                out
            }));
        }
        let mut all: Vec<Dis> = Vec::new();
        for h in hs {
            all.extend(h.join().unwrap());
        }
        all.sort_by_key(|d| d.idx);
        all
    });
    let total_dis = disagree.len();
    let todo: Vec<Dis> = disagree.into_iter().take(max_disagree).collect();

    #[derive(Clone)]
    struct EvalRow {
        idx: usize,
        base: Move,
        cand: Move,
        base_q: i32,
        cand_q: i32,
        nodes: u64,
    }
    // Phase 2: score both moves with the pruning-relaxed anchor (depth anchor_depth-1 child search).
    let todo_ref = &todo;
    let eval_rows: Vec<EvalRow> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        let n = todo_ref.len();
        let pt = (n + threads - 1) / threads;
        for ti in 0..threads {
            let lo = ti * pt;
            if lo >= n {
                break;
            }
            let hi = (lo + pt).min(n);
            let refs = std::sync::Arc::clone(&refs);
            let nn_ref = nn.as_ref();
            hs.push(s.spawn(move || -> Vec<EvalRow> {
                let mut sa = Searcher::new_unconfigured();
                sa.set_nnue(nn_ref);
                sa.set_knob_table(relaxed);
                sa.set_fut_sn_override(Some(false));
                let lim = SearchLimits {
                    time: None,
                    max_nodes: None,
                    max_depth: anchor_depth - 1,
                };
                let mut out = Vec::new();
                let mut score_move = |board: &Board, m: Move| -> (i32, u64) {
                    let child = board.make(m);
                    sa.reset_for_new_game();
                    let r = sa.search_bz(&child, &lim);
                    (-r.score, r.nodes)
                };
                for d in &todo_ref[lo..hi] {
                    let fr = &refs[d.idx];
                    let (qb, nb) = score_move(&fr.board, d.base);
                    let (qc, nc) = score_move(&fr.board, d.cand);
                    out.push(EvalRow {
                        idx: d.idx,
                        base: d.base,
                        cand: d.cand,
                        base_q: qb,
                        cand_q: qc,
                        nodes: nb + nc,
                    });
                }
                out
            }));
        }
        let mut all: Vec<EvalRow> = Vec::new();
        for h in hs {
            all.extend(h.join().unwrap());
        }
        all.sort_by_key(|r| r.idx);
        all
    });

    let mut ab = 0usize;
    let mut ac = 0usize;
    let mut at = 0usize;
    let mut rb = 0usize;
    let mut rc = 0usize;
    let mut rt = 0usize;
    let mut flip_b_to_c = 0usize;
    let mut flip_c_to_b = 0usize;
    let mut sum_margin: i64 = 0;
    let mut sum_abs: i64 = 0;
    let mut total_nodes: u64 = 0;
    let mut dump_lines: Vec<String> = Vec::new();
    for r in &eval_rows {
        let fr = &refs[r.idx];
        let kb = ref_move_key(r.base);
        let kc = ref_move_key(r.cand);
        let ref_qb = fr.moves.iter().find(|&&(k, _)| k == kb).map(|&(_, q)| q);
        let ref_qc = fr.moves.iter().find(|&&(k, _)| k == kc).map(|&(_, q)| q);
        let (rp, rqb_s, rqc_s) = match (ref_qb, ref_qc) {
            (Some(qb), Some(qc)) => {
                let p = if qb > qc {
                    rb += 1;
                    "base"
                } else if qc > qb {
                    rc += 1;
                    "cand"
                } else {
                    rt += 1;
                    "tie"
                };
                (p, qb.to_string(), qc.to_string())
            }
            _ => ("missing", "NA".to_string(), "NA".to_string()),
        };
        let ap = if r.base_q > r.cand_q {
            ab += 1;
            "base"
        } else if r.cand_q > r.base_q {
            ac += 1;
            "cand"
        } else {
            at += 1;
            "tie"
        };
        if rp == "base" && ap == "cand" {
            flip_b_to_c += 1;
        } else if rp == "cand" && ap == "base" {
            flip_c_to_b += 1;
        }
        let margin = r.base_q - r.cand_q;
        sum_margin += margin as i64;
        sum_abs += margin.abs() as i64;
        total_nodes += r.nodes;
        if dump_path.is_some() {
            dump_lines.push(format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                r.idx,
                kb,
                r.base_q,
                kc,
                r.cand_q,
                ap,
                rqb_s,
                rqc_s,
                r.nodes
            ));
        }
    }
    if let Some(p) = dump_path {
        let mut text = String::from("pos\tbase_key\tbase_anchor_q\tcand_key\tcand_anchor_q\tanchor_pref\tref_base_q\tref_cand_q\tanchor_nodes\n");
        for l in &dump_lines {
            text.push_str(l);
            text.push('\n');
        }
        if let Err(e) = std::fs::write(&p, text) {
            eprintln!("pareto-unbiased: write {p}: {e}");
            return ExitCode::FAILURE;
        }
    }
    let n = eval_rows.len().max(1);
    println!(
        "PARETO_UNBIASED refs={} find={} anchor_depth={} disagreements={} evaluated={} anchor_base_wins={} anchor_cand_wins={} anchor_ties={} ref_base={} ref_cand={} ref_ties={} flips_ref_base_to_cand={} flips_ref_cand_to_base={} mean_margin_base_minus_cand={:+.2} mean_abs_margin={:.2} anchor_nodes={}",
        refs.len(),
        if find_depth > 0 {
            format!("depth:{find_depth}")
        } else {
            format!("nodes:{find_nodes}")
        },
        anchor_depth,
        total_dis,
        eval_rows.len(),
        ab, ac, at, rb, rc, rt, flip_b_to_c, flip_c_to_b,
        sum_margin as f64 / n as f64,
        sum_abs as f64 / n as f64,
        total_nodes,
    );
    ExitCode::SUCCESS
}

// ---------------- D3195 mild-anchor PTUNE3 relabeler ----------------
fn pareto_relabel_cmd(args: &[String]) -> ExitCode {
    titanium::search::set_root_trace(true);
    
    let Some(in_dir) = flag_str(args, "--in-dir") else {
        eprintln!("pareto-relabel: --in-dir <ptune_dir> required");
        return ExitCode::FAILURE;
    };
    let Some(out_dir) = flag_str(args, "--out-dir") else {
        eprintln!("pareto-relabel: --out-dir <dir> required");
        return ExitCode::FAILURE;
    };
    let depth = flag_int(args, "--depth").unwrap_or(12).clamp(1, 30) as u8;
    let chunk_size = flag_int(args, "--chunk-size").unwrap_or(8).max(1) as usize;
    let max_chunks = flag_int(args, "--max-chunks").unwrap_or(0).max(0) as usize;
    let chunk_offset = flag_int(args, "--chunk-offset").unwrap_or(0).max(0) as usize;
    let chunk_stride = flag_int(args, "--chunk-stride").unwrap_or(1).max(1) as usize;
    let threads = flag_int(args, "--threads").unwrap_or(8).clamp(1, 64) as usize;
    let nnue_spec = resolve_nnue_spec(&network_flag(args));
    let nn = match load_nnue_spec(&nnue_spec) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("pareto-relabel: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut files: Vec<std::path::PathBuf> = match fs::read_dir(&in_dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("bin"))
            .collect(),
        Err(e) => {
            eprintln!("pareto-relabel: read_dir {in_dir}: {e}");
            return ExitCode::FAILURE;
        }
    };
    files.sort();
    let mut positions: Vec<(u64, u64, u8)> = Vec::new();
    for f in &files {
        let data = match fs::read(f) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("pareto-relabel: read {}: {e}", f.display());
                return ExitCode::FAILURE;
            }
        };
        if data.len() < 12 || &data[0..8] != b"PTUNEv3\0" {
            continue;
        }
        let npos = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let mut p = 12usize;
        for _ in 0..npos {
            if p + 20 > data.len() {
                break;
            }
            let c0 = u64::from_le_bytes(data[p..p + 8].try_into().unwrap());
            let c1 = u64::from_le_bytes(data[p + 8..p + 16].try_into().unwrap());
            let ct = data[p + 16];
            positions.push((c0, c1, ct));
            p += 20;
            if p + 4 > data.len() {
                break;
            }
            let ntr = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            for _ in 0..ntr {
                if p + 24 > data.len() {
                    break;
                }
                let nm = u16::from_le_bytes(data[p + 2..p + 4].try_into().unwrap()) as usize;
                p += 24 + nm * 4;
            }
        }
    }
    if positions.is_empty() {
        eprintln!("pareto-relabel: no PTUNEv3 positions found in {in_dir}");
        return ExitCode::FAILURE;
    }
    let n_chunks_total = (positions.len() + chunk_size - 1) / chunk_size;
    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("pareto-relabel: mkdir {out_dir}: {e}");
        return ExitCode::FAILURE;
    }
    let mut ids: Vec<usize> = (chunk_offset..n_chunks_total)
        .step_by(chunk_stride)
        .collect();
    if max_chunks > 0 && ids.len() > max_chunks {
        ids.truncate(max_chunks);
    }
    let n_chunks = ids.len();
    let mut todo: Vec<usize> = Vec::new();
    for id in ids {
        let p = format!("{out_dir}/chunk_{id:05}.bin");
        if !std::path::Path::new(&p).exists() {
            todo.push(id);
        }
    }
    eprintln!(
        "pareto-relabel: positions={} total_chunks={} selected_chunks={} todo={} depth={} chunk_size={} offset={} stride={} threads={} network={}",
        positions.len(),
        n_chunks_total,
        n_chunks,
        todo.len(),
        depth,
        chunk_size,
        chunk_offset,
        chunk_stride,
        threads,
        network_description(&nnue_spec)
    );
    if todo.is_empty() {
        eprintln!("pareto-relabel: all chunks already present");
        return ExitCode::SUCCESS;
    }
    let positions = std::sync::Arc::new(positions);
    let out_dir = std::sync::Arc::new(out_dir);
    let todo = std::sync::Arc::new(todo);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let relaxed = titanium::search::relaxed_knob_table();
    let results: Vec<Result<(), String>> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for _ in 0..threads.min(todo.len()).max(1) {
            let positions = std::sync::Arc::clone(&positions);
            let out_dir = std::sync::Arc::clone(&out_dir);
            let todo = std::sync::Arc::clone(&todo);
            let next = &next;
            let nn_ref = nn.as_ref();
            hs.push(s.spawn(move || -> Result<(), String> {
                let mut sa = Searcher::new_unconfigured();
                sa.set_nnue(nn_ref);
                sa.set_knob_table(relaxed);
                sa.set_fut_sn_override(Some(false));
                let limits = SearchLimits {
                    time: None,
                    max_nodes: None,
                    max_depth: depth,
                };
                loop {
                    let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= todo.len() {
                        break;
                    }
                    if std::path::Path::new("C:/gitProjects/STOP_ALL").exists() {
                        return Err("stopped by C:/gitProjects/STOP_ALL".into());
                    }
                    let id = todo[idx];
                    let lo = id * chunk_size;
                    let hi = (lo + chunk_size).min(positions.len());
                    let mut bytes = Vec::new();
                    bytes.extend_from_slice(b"PTUNEv3\0");
                    bytes.extend_from_slice(&((hi - lo) as u32).to_le_bytes());
                    for &(c0, c1, ct) in &positions[lo..hi] {
                        let b = Board::from_occ(c0, c1, 0, ct);
                        sa.reset_for_new_game();
                        let r = sa.search_bz(&b, &limits);
                        let traces = r.root_trace;
                        if traces.is_empty() {
                            return Err(format!("relabel: chunk {id} has no root trace"));
                        }
                        bytes.extend_from_slice(&c0.to_le_bytes());
                        bytes.extend_from_slice(&c1.to_le_bytes());
                        bytes.push(ct);
                        bytes.extend_from_slice(&[0u8; 3]);
                        bytes.extend_from_slice(&(traces.len() as u32).to_le_bytes());
                        for tr in &traces {
                            bytes.push(tr.depth);
                            bytes.push(if tr.exact { 1 } else { 0 });
                            let ms: Vec<(Move, i32)> = tr
                                .moves
                                .iter()
                                .copied()
                                .filter(|(m, _)| !m.is_pass())
                                .take(u16::MAX as usize)
                                .collect();
                            bytes.extend_from_slice(&(ms.len() as u16).to_le_bytes());
                            bytes.extend_from_slice(&tr.nodes.to_le_bytes());
                            bytes.extend_from_slice(&tr.score.to_le_bytes());
                            let bk = tr.best.map(ref_move_key).unwrap_or(0);
                            bytes.extend_from_slice(&bk.to_le_bytes());
                            bytes.extend_from_slice(&0u32.to_le_bytes());
                            for (m, q) in ms {
                                bytes.extend_from_slice(&ref_pack_move(m).to_le_bytes());
                                bytes.extend_from_slice(&(q.clamp(-30000, 30000) as i16).to_le_bytes());
                            }
                        }
                    }
                    let p = format!("{out_dir}/chunk_{id:05}.bin");
                    let tmp = format!("{p}.tmp");
                    fs::write(&tmp, &bytes).map_err(|e| format!("{tmp}: {e}"))?;
                    fs::rename(&tmp, &p).map_err(|e| format!("{p}: {e}"))?;
                    eprintln!(
                        "pareto-relabel: chunk {}/{} saved ({} positions)",
                        id + 1,
                        n_chunks,
                        hi - lo
                    );
                }
                Ok(())
            }));
        }
        hs.into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("relabel worker panicked".into())))
            .collect()
    });
    for r in results {
        if let Err(e) = r {
            eprintln!("pareto-relabel: {e}");
            return ExitCode::FAILURE;
        }
    }
    eprintln!("pareto-relabel: DONE {n_chunks} chunks -> {out_dir}");
    ExitCode::SUCCESS
}

fn sigmoid400(q: f64) -> f64 {
    1.0 / (1.0 + (-q / 400.0).exp())
}

fn huber_wdl(d: f64, delta: f64) -> f64 {
    let a = d.abs();
    if a <= delta {
        0.5 * a * a
    } else {
        delta * (a - 0.5 * delta)
    }
}

fn pareto_eval_one(
    se: &mut Searcher,
    fr: &RefFrame,
    max_nodes: Option<u64>,
    max_depth: u8,
) -> Option<EvalMetric> {
    se.reset_for_new_game();
    let limits = SearchLimits {
        time: None,
        max_nodes,
        max_depth,
    };
    let r = se.search_bz(&fr.board, &limits);
    let best = r.best?;
    let key = ref_move_key(best);
    let chosen_q = fr.moves.iter().find(|&&(k, _)| k == key).map(|&(_, q)| q)?;
    let wbest = sigmoid400(fr.best_q as f64);
    let wchosen = sigmoid400(chosen_q as f64);
    let regret = (wbest - wchosen).max(0.0);
    let wval = sigmoid400(r.score as f64);
    let verr = wval - wbest;
    Some(EvalMetric {
        regret,
        blunder: regret > 0.15,
        huber: huber_wdl(verr, 0.05),
        value_err: verr,
        nodes: r.nodes,
        depth: r.depth,
    })
}

fn pareto_compare_cmd(args: &[String]) -> ExitCode {
    use std::collections::HashMap;
    use std::io::Write as _;
    let base_p = match flag_str(args, "--base") {
        Some(p) => p,
        None => {
            eprintln!("pareto-compare: --base <dump.tsv> required");
            return ExitCode::FAILURE;
        }
    };
    let cand_p = match flag_str(args, "--cand") {
        Some(p) => p,
        None => {
            eprintln!("pareto-compare: --cand <dump.tsv> required");
            return ExitCode::FAILURE;
        }
    };
    #[derive(Clone, Copy)]
    struct Row {
        regret: f64,
        blunder: f64,
        huber: f64,
        nodes: f64,
    }
    let load = |path: &str| -> Result<HashMap<(String, u32), Row>, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut m = HashMap::new();
        for line in text.lines() {
            let t: Vec<&str> = line.split('\t').collect();
            if t.len() < 7 {
                continue;
            }
            let pos: u32 = t[1].parse().map_err(|_| format!("{path}: bad pos {}", t[1]))?;
            let row = Row {
                regret: t[2].parse().unwrap_or(0.0),
                blunder: t[3].parse().unwrap_or(0.0),
                huber: t[4].parse().unwrap_or(0.0),
                nodes: t[6].parse().unwrap_or(0.0),
            };
            m.insert((t[0].to_string(), pos), row);
        }
        Ok(m)
    };
    let base = match load(&base_p) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("pareto-compare: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cand = match load(&cand_p) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("pareto-compare: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut labels: Vec<String> = base
        .keys()
        .filter(|(k, _)| cand.contains_key(&(k.clone(), 0)) || cand.keys().any(|(ck, _)| ck == k))
        .map(|(k, _)| k.clone())
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();
    labels.sort();
    let mut rng: u64 = 0xC0FFEE_1234_5678;
    let mut next = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for label in labels {
        let mut diffs: Vec<f64> = Vec::new();
        let mut hdiffs: Vec<f64> = Vec::new();
        let (mut nb, mut nc, mut bb, mut bc) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut sb_nodes, mut sc_nodes) = (0.0f64, 0.0f64);
        let mut ratios: Vec<f64> = Vec::new();
        let mut cand_pos: Vec<u32> = cand.keys().filter(|(k, _)| *k == label).map(|(_, p)| *p).collect();
        cand_pos.sort();
        for pos in cand_pos {
            if let (Some(b), Some(c)) = (base.get(&(label.clone(), pos)), cand.get(&(label.clone(), pos))) {
                diffs.push(c.regret - b.regret);
                hdiffs.push(c.huber - b.huber);
                nb += 1.0;
                nc += 1.0;
                bb += b.blunder;
                bc += c.blunder;
                sb_nodes += b.nodes;
                sc_nodes += c.nodes;
                if b.nodes > 0.0 {
                    ratios.push(c.nodes / b.nodes);
                }
            }
        }
        if diffs.is_empty() {
            continue;
        }
        let n = diffs.len();
        let mean = diffs.iter().sum::<f64>() / n as f64;
        let mean_h = hdiffs.iter().sum::<f64>() / n as f64;
        let mut boots: Vec<f64> = Vec::with_capacity(1000);
        for _ in 0..1000 {
            let mut s = 0.0;
            for _ in 0..n {
                s += diffs[(next() % n as u64) as usize];
            }
            boots.push(s / n as f64);
        }
        boots.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let lo = boots[25];
        let hi = boots[974];
        let nodes_ratio = if sb_nodes > 0.0 { sc_nodes / sb_nodes } else { 0.0 };
        let ratio_mean = if ratios.is_empty() { 0.0 } else { ratios.iter().sum::<f64>() / ratios.len() as f64 };
        println!(
            "PARETO_PAIR cfg={label} n={n} delta_regret={mean:+.5} ci95=[{lo:+.5},{hi:+.5}] delta_huber={mean_h:+.6} blunder_base={:.4} blunder_cand={:.4} delta_blunder={:+.4} nodes_ratio={nodes_ratio:.4} mean_paired_node_ratio={ratio_mean:.4}",
            bb / nb.max(1.0),
            bc / nc.max(1.0),
            (bc - bb) / nb.max(1.0)
        );
    }
    let _ = std::io::stdout().flush();
    ExitCode::SUCCESS
}

fn pareto_eval_cmd(args: &[String]) -> ExitCode {
    let shard = match flag_str(args, "--ref-shard") {
        Some(s) => s,
        None => {
            eprintln!("pareto-eval: --ref-shard <rootq_full/s0000.bin> required");
            return ExitCode::FAILURE;
        }
    };
    let max_pos = flag_int(args, "--ref-positions").unwrap_or(800) as usize;
    let ref_depth_sel = flag_int(args, "--ref-depth").unwrap_or(0).clamp(0, 63) as u8;
    let ref_limit = flag_int(args, "--ref-limit").unwrap_or(0).max(0) as usize;
    let node_budgets: Vec<u64> = flag_str(args, "--nodes")
        .unwrap_or_else(|| "10000,30000,100000".into())
        .split(',')
        .filter_map(|x| x.trim().parse().ok())
        .collect();
    let depths: Vec<u8> = flag_str(args, "--depth")
        .unwrap_or_else(|| "10,12".into())
        .split(',')
        .filter_map(|x| x.trim().parse().ok())
        .collect();
    let threads = flag_int(args, "--threads").unwrap_or(8).clamp(1, 64) as usize;
    let nnue_spec = resolve_nnue_spec(&network_flag(args));
    let nn = match load_nnue_spec(&nnue_spec) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("pareto-eval: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "pareto-eval: network={}, positions={}, nodes={:?}, depths={:?}, threads={threads}",
        network_description(&nnue_spec),
        max_pos,
        node_budgets,
        depths
    );
    let refs = match pareto_load_refs(&shard, max_pos, ref_depth_sel) {
        Ok(r) => std::sync::Arc::new(r),
        Err(e) => {
            eprintln!("pareto-eval: {e}");
            return ExitCode::FAILURE;
        }
    };
    if refs.is_empty() {
        eprintln!("pareto-eval: no clean reference frames loaded");
        return ExitCode::FAILURE;
    }
    let refs = if ref_limit > 0 && ref_limit < refs.len() {
        // deterministic evenly-spaced subset across loaded positions
        let r = std::sync::Arc::try_unwrap(refs).unwrap_or_else(|_| panic!("refs shared"));
        let step = r.len() as f64 / ref_limit as f64;
        let sub: Vec<RefFrame> = (0..ref_limit)
            .map(|i| r[((i as f64 + 0.5) * step) as usize % r.len()].clone())
            .collect();
        eprintln!("pareto-eval: ref-limit {ref_limit}/{} positions", r.len());
        std::sync::Arc::new(sub)
    } else {
        refs
    };
    let n_cfg = node_budgets.len() + depths.len();
    let per_thread = (refs.len() + threads - 1) / threads;
    let metrics: Vec<Vec<Vec<Option<EvalMetric>>>> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for ti in 0..threads {
            let lo = ti * per_thread;
            if lo >= refs.len() {
                break;
            }
            let hi = (lo + per_thread).min(refs.len());
            let refs = std::sync::Arc::clone(&refs);
            let nn_ref = nn.as_ref();
            let budgets_ref = &node_budgets;
            let depths_ref = &depths;
            hs.push(s.spawn(move || -> Vec<Vec<Option<EvalMetric>>> {
                let mut se = Searcher::new_unconfigured();
                se.set_nnue(nn_ref);
                let mut local = vec![Vec::with_capacity(hi - lo); n_cfg];
                for fr in &refs[lo..hi] {
                    for (ci, &budget) in budgets_ref.iter().enumerate() {
                        local[ci].push(pareto_eval_one(&mut se, fr, Some(budget), 255));
                    }
                    for (di, &d) in depths_ref.iter().enumerate() {
                        let ci = budgets_ref.len() + di;
                        local[ci].push(pareto_eval_one(&mut se, fr, None, d));
                    }
                }
                local
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut dump_w = flag_str(args, "--dump").map(|p| {
        let f = std::fs::File::create(&p).unwrap_or_else(|e| panic!("dump {p}: {e}"));
        std::io::BufWriter::new(f)
    });
    // merge per-thread vectors preserving position order per config
    for ci in 0..n_cfg {
        let (mode, label) = if ci < node_budgets.len() {
            ("nodes", format!("{}", node_budgets[ci]))
        } else {
            ("depth", format!("{}", depths[ci - node_budgets.len()]))
        };
        let mut n = 0usize;
        let mut missing = 0usize;
        let mut sreg = 0.0f64;
        let mut shub = 0.0f64;
        let mut sverr = 0.0f64;
        let mut snodes = 0.0f64;
        let mut sdep = 0.0f64;
        let mut blunders = 0usize;
        let mut regrets: Vec<f64> = Vec::new();
        let mut b_n = [0usize; 32];
        let mut b_reg = [0.0f64; 32];
        let mut b_bl = [0usize; 32];
        // thread chunks preserve lo..hi; concatenating them aligns with refs order
        let mut pos_idx = 0usize;
        for (ti, th) in metrics.iter().enumerate() {
            for (_j, m) in th[ci].iter().enumerate() {
                let fr = &refs[pos_idx];
                pos_idx += 1;
                match m {
                    Some(m) => {
                        if let Some(w) = dump_w.as_mut() {
                            use std::io::Write as _;
                            let _ = writeln!(
                                w,
                                "{mode}:{label}\t{pos_idx}\t{:.6}\t{}\t{:.6}\t{:.6}\t{}\t{}\t{}",
                                m.regret,
                                if m.blunder { 1 } else { 0 },
                                m.huber,
                                m.value_err,
                                m.nodes,
                                m.depth,
                                fr.bucket
                            );
                        }
                        n += 1;
                        sreg += m.regret;
                        shub += m.huber;
                        sverr += m.value_err;
                        snodes += m.nodes as f64;
                        sdep += m.depth as f64;
                        if m.blunder {
                            blunders += 1;
                        }
                        regrets.push(m.regret);
                        b_n[fr.bucket] += 1;
                        b_reg[fr.bucket] += m.regret;
                        if m.blunder {
                            b_bl[fr.bucket] += 1;
                        }
                    }
                    None => {
                        missing += 1;
                        pos_idx += 0;
                    }
                }
            }
            let _ = ti;
        }
        regrets.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p95 = if regrets.is_empty() {
            0.0
        } else {
            regrets[((regrets.len() as f64 * 0.95) as usize).min(regrets.len() - 1)]
        };
        println!(
            "PARETO_SUMMARY mode={mode} value={label} n={n} missing={missing} mean_regret={:.5} p95_regret={:.5} blunder_rate={:.4} huber_wdl={:.5} mean_value_err={:+.4} mean_nodes={:.0} mean_depth={:.2}",
            if n > 0 { sreg / n as f64 } else { 0.0 },
            p95,
            if n > 0 { blunders as f64 / n as f64 } else { 0.0 },
            if n > 0 { shub / n as f64 } else { 0.0 },
            if n > 0 { sverr / n as f64 } else { 0.0 },
            if n > 0 { snodes / n as f64 } else { 0.0 },
            if n > 0 { sdep / n as f64 } else { 0.0 },
        );
        for b in 0..32 {
            if b_n[b] > 0 {
                println!(
                    "PARETO_BUCKET mode={mode} value={label} bucket={b} n={} mean_regret={:.5} blunder_rate={:.4}",
                    b_n[b],
                    b_reg[b] / b_n[b] as f64,
                    b_bl[b] as f64 / b_n[b] as f64
                );
            }
        }
    }
    ExitCode::SUCCESS
}

fn bench_cmd(
    depth: u8,
    tup_spec: Option<String>,
    tup_native: bool,
    nnue_spec: Option<String>,
) -> ExitCode {
    let nnue_spec = resolve_nnue_spec(&nnue_spec);
    let nn = match load_nnue_spec(&nnue_spec) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("Bench: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "bench: network={}, max-depth={}",
        network_description(&nnue_spec),
        depth
    );
    let tup_spec = eff_tuple_spec(&tup_spec, &nnue_spec);
    let tup = match load_tuple_preset(&tup_spec) {
        Ok(t) => {
            match &tup_spec {
                Some(s) if s != "none" && !s.is_empty() => println!("Bench: tuple ON ({s})"),
                _ => println!("Bench: hand eval (no tuple)"),
            }
            t
        }
        Err(e) => {
            eprintln!("Bench: {e}");
            return ExitCode::FAILURE;
        }
    };
    let b = Board::start();
    println!("Bench: start position, fixed depth {depth} (no time limit)");
    let limits = SearchLimits {
        time: None,
        max_nodes: None,
        max_depth: depth,
    };
    let mut searcher = Searcher::new_unconfigured();
    searcher.set_tuple(tup.as_ref());
    searcher.set_tuple_native(tup_native && tup.is_some());
    searcher.set_nnue(nn.as_ref());
    if tup_native {
        println!("Bench: tuple-NATIVE eval (no E2/E4 scans)");
    }
    let r = searcher.search(&b, &limits);
    let secs = r.elapsed.as_secs_f64();
    println!(
        "  best {}  score {}  depth {}  nodes {}  nps {:.0}",
        move_str(r.best),
        r.score,
        r.depth,
        r.nodes,
        r.nodes as f64 / secs
    );
    print_work(r.nodes, secs, searcher.work_stats());
    // exp/policy: BENCH_BOOK=<file of "<49 cells> <w|b>" lines> BENCH_N=<positions> BENCH_DEPTH=<fixed depth> [TI_POLICY=<TPOL1 file> TI_POLW TI_POLMIN]
    if let Ok(path) = std::env::var("BENCH_BOOK") {
        let n: usize = std::env::var("BENCH_N").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
        let d: u8 = std::env::var("BENCH_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let pol = std::env::var("TI_POLICY").ok().map(|p| titanium::policy::Policy::load(&p).expect("policy unreadable"));
        let pw: f32 = std::env::var("TI_POLW").ok().and_then(|v| v.parse().ok()).unwrap_or(1000.0);
        let pm: u32 = std::env::var("TI_POLMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let text = std::fs::read_to_string(&path).expect("BENCH_BOOK unreadable");
        let step = (text.lines().count() / n.max(1)).max(1);
        let (mut total, mut done, mut secs_tot) = (0u64, 0usize, 0f64);
        let mut firsts = Vec::new();
        let mut wsum = titanium::search::WorkStats::default();
        for line in text.lines().step_by(step).take(n) {
            let Some(pos) = Board::from_str(line) else { continue };
            let mut s = Searcher::new_unconfigured();
            s.set_tuple(tup.as_ref());
            s.set_tuple_native(tup_native && tup.is_some());
            s.set_nnue(nn.as_ref());
            if pol.is_some() { s.set_policy(pol.as_ref(), pw, pm); }
            let lim = SearchLimits { time: None, max_nodes: None, max_depth: d };
            let rr = s.search(&pos, &lim);
            total += rr.nodes;
            wsum.add(&s.work_stats());
            secs_tot += rr.elapsed.as_secs_f64();
            firsts.push(move_str(rr.best));
            done += 1;
        }
        println!("--- policy bench: {done} positions at depth {d}: nodes {total} time {secs_tot:.2}s nps {:.0} policy {} w {pw} min {pm}", total as f64 / secs_tot, pol.is_some());
        print_work(total, secs_tot, wsum);
        println!("bestmoves hash {:016x}", firsts.iter().fold(0xcbf29ce484222325u64, |h, s| s.bytes().fold(h, |h, c| (h ^ c as u64).wrapping_mul(0x100000001b3))));
    }
    ExitCode::SUCCESS
}

/// D1404/D1421: honest work readout next to nps: every visited position (entered nodes + children made, then scored
/// and pruned or dropped unscored) with its per-second rate, and the node-type breakdown.
fn print_work(nodes: u64, secs: f64, w: titanium::search::WorkStats) {
    let s = secs.max(1e-9);
    println!(
        "  work: nodes (made positions) {:.0}/s, entered {:.0}/s, big-net evals {:.0}/s ({:.2}/entered), smallnet bounds {:.2}/entered, eval cache hits {:.1}%",
        nodes as f64 / s,
        w.entered as f64 / s,
        w.big_evals as f64 / s,
        w.big_evals as f64 / w.entered.max(1) as f64,
        w.sn_bounds as f64 / w.entered.max(1) as f64,
        100.0 * w.ec_hits as f64 / w.ec_lookups.max(1) as f64
    );
    println!("  work: {}", w.breakdown(nodes));
}

// ---------- move text ----------

fn move_str(m: Option<Move>) -> String {
    match m {
        Some(m) => format!("{}{}", Board::sq_name(m.from), Board::sq_name(m.to)),
        None => "pass".into(),
    }
}

// ---------- label ----------
// Batch teacher-labeling for bootstrap training (S22): stdin lines of
// "<49-char board> <b|w>" (Board::from_str format), one "<score> <depth>
// <nodes>" per line on stdout, progress on stderr. ONE Searcher, NO reset
// between rows: TT entries are hash-verified so cross-row hits are
// impossible (different positions = different keys); the shared table just
// caches transpositions across rows. Killers/history carry as ordering
// hints only (matched moves are always legal here or ignored).
/// exp/nnue training dump. Input `<in>.occ0` / `<in>.occ1` (u64 LE) and `<in>.stm` (u8), one entry per dataset row.
/// Output `<out>.cnt` (u8, two per row: side to move first, then opponent) and `<out>.idx` (u16 LE feature indices,
/// concatenated in the same order). The trainer reads exactly what the engine computes (crate::nnfeat).
fn nndump_cmd(inp: Option<String>, out: Option<String>) -> ExitCode {
    use std::io::BufWriter;
    use titanium::nnfeat::{self, MAX_ACTIVE, NUM_FEATS};
    let (Some(inp), Some(out)) = (inp, out) else {
        eprintln!("nndump: --in PREFIX --out PREFIX required");
        return ExitCode::FAILURE;
    };
    assert!(NUM_FEATS <= u16::MAX as usize);
    let rd = |ext: &str| {
        fs::read(format!("{inp}.{ext}")).unwrap_or_else(|e| panic!("nndump: {inp}.{ext}: {e}"))
    };
    let (o0, o1, stm) = (rd("occ0"), rd("occ1"), rd("stm"));
    let n = stm.len();
    assert!(
        o0.len() == 8 * n && o1.len() == 8 * n,
        "nndump: occ/stm length mismatch"
    );
    let mut cnt = BufWriter::with_capacity(
        1 << 20,
        fs::File::create(format!("{out}.cnt")).expect("cnt"),
    );
    let mut idx = BufWriter::with_capacity(
        1 << 24,
        fs::File::create(format!("{out}.idx")).expect("idx"),
    );
    let mut buf = [0u32; MAX_ACTIVE];
    let mut total = 0u64;
    let t0 = Instant::now();
    for i in 0..n {
        let mut b = Board::start();
        b.occ = [
            u64::from_le_bytes(o0[8 * i..8 * i + 8].try_into().unwrap()),
            u64::from_le_bytes(o1[8 * i..8 * i + 8].try_into().unwrap()),
        ];
        b.blockers = 0;
        b.turn = stm[i];
        for side in [b.turn as usize, 1 - b.turn as usize] {
            let k = nnfeat::features(&b, side, nnfeat::ALL_GROUPS, &mut buf);
            cnt.write_all(&[k as u8]).unwrap();
            for &f in &buf[..k] {
                idx.write_all(&(f as u16).to_le_bytes()).unwrap();
            }
            total += k as u64;
        }
        if i % 5_000_000 == 0 && i > 0 {
            eprintln!("nndump: {i}/{n} rows, {:.0}s", t0.elapsed().as_secs_f64());
        }
    }
    cnt.flush().unwrap();
    idx.flush().unwrap();
    println!(
        "nndump: {n} rows, {total} indices ({:.1} per perspective), {:.0}s",
        total as f64 / (2.0 * n as f64),
        t0.elapsed().as_secs_f64()
    );
    ExitCode::SUCCESS
}

/// exp/nnue v2 skip input: the S57 eval EXACTLY as the engine computes it in games (full hand eval + tuple,
/// `search::evaluate(b, tup, false)`), side to move, for every row of an nndump prefix (.occ0/.occ1/.stm).
/// Writes little-endian f32 = cp / 400 (logit units), one per row, in row order. Blockers 0, like nndump.
fn s57dump_cmd(inp: Option<String>, out: Option<String>, tup_spec: Option<String>) -> ExitCode {
    use std::io::BufWriter;
    let (Some(inp), Some(out)) = (inp, out) else {
        eprintln!("s57dump: --in PREFIX --out FILE [--tuple TUP] required");
        return ExitCode::FAILURE;
    };
    let tup = match load_tuple_preset(&tup_spec) {
        Ok(Some(t)) => t,
        Ok(None) => {
            eprintln!("s57dump: a tuple net is required");
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("s57dump: {e}");
            return ExitCode::FAILURE;
        }
    };
    let rd = |ext: &str| {
        fs::read(format!("{inp}.{ext}")).unwrap_or_else(|e| panic!("s57dump: {inp}.{ext}: {e}"))
    };
    let (o0, o1, stm) = (rd("occ0"), rd("occ1"), rd("stm"));
    let n = stm.len();
    assert!(
        o0.len() == 8 * n && o1.len() == 8 * n,
        "s57dump: occ/stm length mismatch"
    );
    let tmp = format!("{out}.tmp");
    let mut w = BufWriter::with_capacity(1 << 22, fs::File::create(&tmp).expect("out"));
    let t0 = Instant::now();
    for i in 0..n {
        let b = Board::from_occ(
            u64::from_le_bytes(o0[8 * i..8 * i + 8].try_into().unwrap()),
            u64::from_le_bytes(o1[8 * i..8 * i + 8].try_into().unwrap()),
            0,
            stm[i],
        );
        let cp = titanium::search::evaluate(&b, Some(&tup), false);
        w.write_all(&(cp as f32 / 400.0).to_le_bytes()).unwrap();
        if i % 5_000_000 == 0 && i > 0 {
            eprintln!("s57dump: {i}/{n} rows, {:.0}s", t0.elapsed().as_secs_f64());
        }
    }
    w.flush().unwrap();
    drop(w);
    fs::rename(&tmp, &out).expect("rename");
    println!(
        "s57dump: {n} rows -> {out}, {:.0}s",
        t0.elapsed().as_secs_f64()
    );
    ExitCode::SUCCESS
}

/// exp/nnue parity check: lines "<49 chars> <b|w> <expected cp>" (export_nnue.py .ref.txt) -> max |diff|.
/// exp/nnue-speed: one fast-path eval per board line (bit-identity check across optimisations).
fn nnevaldump_cmd(nn: Option<String>, boards: Option<String>) -> ExitCode {
    let net = titanium::nnue::Nnue::load(&nn.expect("--nnue")).expect("nnue");
    let text = fs::read_to_string(boards.expect("--boards")).expect("boards");
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in text.lines() {
        let Some(b) = Board::from_str(line.trim()) else {
            continue;
        };
        use std::io::Write as _;
        let _ = writeln!(out, "{}", net.forward(&b, 0.0).to_bits());
    }
    ExitCode::SUCCESS
}

fn nneval_cmd(nn: Option<String>, boards: Option<String>, tup_spec: Option<String>) -> ExitCode {
    let (Some(nn), Some(boards)) = (nn, boards) else {
        eprintln!("nneval: --nnue FILE --boards FILE required");
        return ExitCode::FAILURE;
    };
    let net = match titanium::nnue::Nnue::load(&nn) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("nneval: {e}");
            return ExitCode::FAILURE;
        }
    };
    // v2 nets add the S57 tuple eval (full hand eval + tuple, as the gates run it) as a skip term
    let tup = if net.v2 {
        match load_tuple_preset(&tup_spec) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("nneval: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let text = fs::read_to_string(&boards).expect("boards");
    let (mut n, mut worst, mut sum) = (0, 0i32, 0i64);
    let (mut fworst, mut fsum) = (0i32, 0i64);
    for line in text.lines() {
        let mut parts: Vec<&str> = line.split_whitespace().collect();
        let Some(want) = parts.pop().and_then(|x| x.parse::<i32>().ok()) else {
            continue;
        };
        let Some(b) = Board::from_str(&parts.join(" ")) else {
            continue;
        };
        let s57 = if net.v2 {
            titanium::search::evaluate(&b, tup.as_ref(), false)
        } else {
            0
        };
        let d = (net.eval_f32(&b, s57) - want).abs();
        worst = worst.max(d);
        sum += d as i64;
        let df = (net.eval(&b, s57) - want).abs();
        fworst = fworst.max(df);
        fsum += df as i64;
        n += 1;
    }
    println!(
        "nneval: {n} positions, max |rust - torch| = {worst} cp, mean {:.3} cp",
        sum as f64 / n.max(1) as f64
    );
    println!(
        "nneval fast path (int16 FT, QA {}): max |fast - torch| = {fworst} cp, mean {:.3} cp",
        titanium::nnue::QA,
        fsum as f64 / n.max(1) as f64
    );
    if worst <= 1 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// exp/nnue speed probe: per-eval cost of each feature group, of an accumulator refresh (random int16 weights,
/// width 128 and 256, both perspectives) and of the current tuple eval, on real board lines (49 chars + b|w).
fn nnbench_cmd(boards: Option<String>, tup_spec: Option<String>, nnue: Option<String>) -> ExitCode {
    use std::hint::black_box;
    use titanium::nnfeat::{self, MAX_ACTIVE, NUM_FEATS};
    let Some(path) = boards else {
        eprintln!("nnbench: --boards FILE required");
        return ExitCode::FAILURE;
    };
    let text = match fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("nnbench: {e}");
            return ExitCode::FAILURE;
        }
    };
    let bs: Vec<Board> = text
        .lines()
        .filter_map(|l| Board::from_str(l.trim()))
        .collect();
    let n = bs.len() as f64;
    println!(
        "boards {} | features {} | max active {}",
        bs.len(),
        NUM_FEATS,
        MAX_ACTIVE
    );
    let time = |label: &str, f: &mut dyn FnMut() -> u64| {
        let _ = f();
        let t = Instant::now();
        let reps = 3;
        let mut s = 0u64;
        for _ in 0..reps {
            s = s.wrapping_add(f());
        }
        let ns = t.elapsed().as_nanos() as f64 / (n * reps as f64);
        println!("{label:<44} {ns:8.1} ns/eval   (chk {})", s % 1000);
    };
    if let Ok(Some(tup)) = load_tuple_preset(&tup_spec) {
        time("current tuple eval (forward)", &mut || {
            bs.iter().map(|b| black_box(tup.forward(b)) as u64).sum()
        });
    }
    if let Some(p) = &nnue {
        if let Ok(net) = titanium::nnue::Nnue::load(p) {
            time("full search eval S57 (hand eval + tuple)", &mut || {
                let t = load_tuple_preset(&tup_spec).ok().flatten();
                bs.iter()
                    .map(|b| black_box(titanium::search::evaluate(b, t.as_ref(), false)) as u64)
                    .sum()
            });
            time("NNUE eval f32 reference", &mut || {
                bs.iter()
                    .map(|b| black_box(net.eval_f32(b, 0)) as u64)
                    .sum()
            });
            time("NNUE features+accumulate only", &mut || {
                bs.iter().map(|b| black_box(net.bench_ft(b)) as u64).sum()
            });
            time("NNUE eval fast (int16 FT, sparse L1)", &mut || {
                bs.iter().map(|b| black_box(net.eval(b, 0)) as u64).sum()
            });
            // incremental-update potential: features changed by one move, per colour perspective (parent colour c
            // perspective vs child colour c perspective), over every legal move of every board
            let (mut tot, mut chg, mut nmv) = (0u64, 0u64, 0u64);
            for b in &bs {
                let (pu, pnu, pt, pnt) = titanium::nnfeat::both(b, net.groups);
                let mut list = titanium::board::MoveList::new();
                b.legal_moves_dedup_into(&mut list);
                for i in 0..list.len() {
                    let c = b.make(list.move_at(i));
                    let (cu, cnu, ct, cnt) = titanium::nnfeat::both(&c, net.groups);
                    // colour perspectives: parent us == child them (same colour), parent them == child us
                    for (pa, pn, ca, cn) in [(&pu, pnu, &ct, cnt), (&pt, pnt, &cu, cnu)] {
                        let ps: std::collections::HashSet<u32> = pa[..pn].iter().copied().collect();
                        let cs: std::collections::HashSet<u32> = ca[..cn].iter().copied().collect();
                        chg += ps.symmetric_difference(&cs).count() as u64;
                        tot += cn as u64;
                    }
                    nmv += 1;
                }
            }
            println!("incremental: {nmv} moves, mean active per perspective {:.1}, mean CHANGED rows per perspective {:.1} ({:.0}% of a refresh)",
                     tot as f64 / (2 * nmv) as f64, chg as f64 / (2 * nmv) as f64, 100.0 * chg as f64 / tot as f64);
        }
    }
    let mut buf = [0u32; MAX_ACTIVE];
    let mut active = 0u64;
    for (name, g) in [
        ("G1 square state", nnfeat::G1),
        ("G2 anchor", nnfeat::G2),
        ("G3 stone ring", nnfeat::G3),
        ("G5 2-ply exchange", nnfeat::G5),
        ("G6 global", nnfeat::G6),
        ("ALL groups", nnfeat::ALL_GROUPS),
    ] {
        let label = format!("features {name} (both perspectives)");
        time(&label, &mut || {
            let mut s = 0u64;
            for b in &bs {
                for side in 0..2 {
                    s += nnfeat::features(b, side, g, &mut buf) as u64;
                }
            }
            if g == nnfeat::ALL_GROUPS {
                active = s;
            }
            s
        });
    }
    println!(
        "mean active features per perspective (all groups): {:.1}",
        active as f64 / (2.0 * n)
    );
    for width in [128usize, 256] {
        let mut seed = 0x9E37_79B9u64;
        let w: Vec<i16> = (0..NUM_FEATS * width)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % 64) as i16 - 32
            })
            .collect();
        let label = format!("features ALL + refresh width {width} (both)");
        time(&label, &mut || {
            let mut s = 0u64;
            let mut acc = vec![0i16; width];
            for b in &bs {
                for side in 0..2 {
                    let k = nnfeat::features(b, side, nnfeat::ALL_GROUPS, &mut buf);
                    acc.iter_mut().for_each(|a| *a = 0);
                    for &f in &buf[..k] {
                        let row = &w[f as usize * width..(f as usize + 1) * width];
                        for (a, r) in acc.iter_mut().zip(row) {
                            *a = a.wrapping_add(*r);
                        }
                    }
                    s = s.wrapping_add(acc[7] as u64);
                }
            }
            black_box(s)
        });
    }
    ExitCode::SUCCESS
}

// ---------- bestmove ----------

fn bestmove_cmd(
    board: Option<String>,
    time_ms: Option<u64>,
    max_depth: u8,
    nnue_spec: Option<String>,
    bz: bool,
) -> ExitCode {
    let Some(text) = board else {
        eprintln!("bestmove: missing board string");
        return ExitCode::FAILURE;
    };
    let Some(b) = Board::from_str(&text) else {
        eprintln!("bestmove: invalid board string");
        return ExitCode::FAILURE;
    };
    println!("{}", b.pretty());
    let nnue_spec = resolve_nnue_spec(&nnue_spec);
    let nn = match load_nnue_spec(&nnue_spec) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("bestmove: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "bestmove: network={}, max-depth={}",
        network_description(&nnue_spec),
        max_depth
    );
    let mut searcher = Searcher::new_unconfigured();
    searcher.set_nnue(nn.as_ref());
    let limits = SearchLimits {
        time: time_ms.map(Duration::from_millis),
        max_nodes: None,
        max_depth,
    };
    let r = match serve_search(&mut searcher, &b, &[], true, bz, &limits) {
        Some(r) => r,
        None => {
            println!("game over: {}", outcome(&b));
            return ExitCode::SUCCESS;
        }
    };
    if r.best.is_none() {
        println!("bestmove pass (no legal moves)");
        return ExitCode::SUCCESS;
    }
    println!(
        "bestmove {}  score {}  depth {}  nodes {}  {:.0} ms",
        move_str(r.best),
        r.score,
        r.depth,
        r.nodes,
        r.elapsed.as_millis()
    );
    ExitCode::SUCCESS
}

fn outcome(b: &Board) -> String {
    let (bl, wh) = b.counts();
    match b.winner() {
        0 => format!("black wins {bl}-{wh}"),
        1 => format!("white wins {wh}-{bl}"),
        _ => format!("draw {bl}-{wh}"),
    }
}

// ---------- play ----------

fn parse_move(text: &str) -> Option<Move> {
    let t: String = text.chars().filter(|&c| c != '-').collect();
    if t.len() != 4 {
        return None;
    }
    let from = Board::parse_sq(&t[0..2])?;
    let to = Board::parse_sq(&t[2..4])?;
    Some(Move { from, to })
}

fn play_cmd(time_ms: u64, max_depth: u8, nnue_spec: Option<String>, bz: bool) -> ExitCode {
    println!("Titanium console game. You are black (x). Moves like e2e3, or: moves, quit");
    let mut b = Board::start();
    let human = 0u8;
    let stdin = io::stdin();
    let nnue_spec = resolve_nnue_spec(&nnue_spec);
    let nn = match load_nnue_spec(&nnue_spec) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("play: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "play: network={}, max-depth={}",
        network_description(&nnue_spec),
        max_depth
    );
    let mut searcher = Searcher::new_unconfigured();
    searcher.set_nnue(nn.as_ref());

    loop {
        println!("{}", b.pretty());
        if if bz { b.bz_over() } else { b.game_over() } {
            if bz {
                let (bl, wh) = b.bz_counts();
                println!("Game over (botzone): black {bl} - white {wh}");
            } else {
                println!("Game over: {}", outcome(&b));
            }
            return ExitCode::SUCCESS;
        }

        if b.turn == human {
            if !bz && !b.has_moves(human) {
                println!("You have no moves - pass.");
                b = b.make_pass();
                continue;
            }
            print!("your move: ");
            let _ = io::stdout().flush();
            let mut line = String::new();
            if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
                return ExitCode::SUCCESS;
            }
            let line = line.trim();
            match line {
                "quit" | "q" => return ExitCode::SUCCESS,
                "moves" => {
                    let mv: Vec<String> =
                        b.legal_moves().iter().map(|m| move_str(Some(m))).collect();
                    println!("{}", mv.join(" "));
                    continue;
                }
                _ => {}
            }
            match parse_move(line).filter(|m| b.legal_moves().contains(m)) {
                Some(m) => b = b.make(m),
                None => {
                    println!("illegal move, try again");
                    continue;
                }
            }
        } else {
            if !bz && !b.has_moves(1) {
                println!("engine passes.");
                b = b.make_pass();
                continue;
            }
            let limits = SearchLimits {
                time: Some(Duration::from_millis(time_ms)),
                max_nodes: None,
                max_depth,
            };
            let r = match serve_search(&mut searcher, &b, &[], true, bz, &limits) {
                Some(r) => r,
                None => {
                    println!("Game over: {}", outcome(&b));
                    return ExitCode::SUCCESS;
                }
            };
            match r.best {
                Some(m) => {
                    println!(
                        "engine plays {} (depth {}, {} nodes, {:.0} ms)",
                        move_str(Some(m)),
                        r.depth,
                        r.nodes,
                        r.elapsed.as_millis()
                    );
                    b = b.make(m);
                }
                None => {
                    println!("engine passes.");
                    b = b.make_pass();
                }
            }
        }
    }
}

// ---------- serve ----------

// ---------- serve (UAI) ----------

/// Minimal UAI engine loop so any titanium build (main/candidate snapshots)
/// can be driven by `match --opp "path\to\titanium-cli.exe serve"`.
fn out_line(s: &str) {
    use std::io::Write;
    let mut o = io::stdout().lock();
    let _ = writeln!(o, "{s}");
    let _ = o.flush();
}

fn serve_search(
    searcher: &mut Searcher,
    b: &Board,
    snaps: &[(u64, u64)],
    respect_401: bool,
    bz: bool,
    limits: &SearchLimits,
) -> Option<titanium::SearchResult> {
    if bz {
        if b.game_over() || !b.has_moves(b.turn) {
            return None;
        }
        // Fallback to classic when the opponent already has 0 moves while we still have moves
        // (possible only if `--bz` is driven under classic pass rules).
        let r = if b.bz_over() {
            searcher.search(b, limits)
        } else {
            searcher.search_bz_game(b, limits, &[], snaps, respect_401)
        };
        Some(r)
    } else {
        if b.game_over() || !b.has_moves(b.turn) {
            return None;
        }
        Some(searcher.search(b, limits))
    }
}

fn serve_cmd(
    tt_bits: usize,
    tup_spec: Option<String>,
    tup_native: bool,
    nnue_spec: Option<String>,
    max_depth: u8,
    bz: bool,
) -> ExitCode {
    let stdin = io::stdin();
    let mut searcher = Searcher::with_tt_bits_unconfigured(tt_bits);
    let nnue_spec = resolve_nnue_spec(&nnue_spec);
    let owned_nn = match load_nnue_spec(&nnue_spec) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("serve: nnue: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "serve: network={}, max-depth={}{}",
        network_description(&nnue_spec),
        max_depth,
        if bz { ", rules=botzone" } else { "" }
    );
    let tup_spec = eff_tuple_spec(&tup_spec, &nnue_spec);
    let owned_tup = match load_tuple_preset(&tup_spec) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("serve: {e}");
            return ExitCode::FAILURE;
        }
    };
    searcher.set_tuple(owned_tup.as_ref());
    searcher.set_tuple_native(tup_native && owned_tup.is_some());
    searcher.set_nnue(owned_nn.as_ref());
    let mut current: Option<Board> = None;
    let mut bz_snaps: Vec<(u64, u64)> = Vec::new();
    let mut respect_401 = false;
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let t = line.trim().to_string();
        if t.is_empty() {
            continue;
        }
        if t == "quit" {
            break;
        }
        if t == "uai" {
            out_line(&format!(
                "id name Titanium Ataxx ({})",
                network_description(&nnue_spec)
            ));
            out_line("id author titaniummachine1");
            out_line("uaiok");
        } else if t == "isready" {
            out_line("readyok");
        } else if t == "uainewgame" {
            searcher.reset_for_new_game();
            bz_snaps.clear();
            respect_401 = false;
        } else if let Some(args) = t.strip_prefix("position ") {
            if bz {
                match Board::from_uai_position_bz(args) {
                    Some((b, snaps, r401)) => {
                        current = Some(b);
                        bz_snaps = snaps;
                        respect_401 = r401;
                    }
                    None => {
                        current = None;
                        bz_snaps.clear();
                        respect_401 = false;
                        out_line(&format!("info string bad position: {args}"));
                    }
                }
            } else {
                current = Board::from_uai_position(args);
                if current.is_none() {
                    out_line(&format!("info string bad position: {args}"));
                }
            }
        } else if t.starts_with("go") {
            let mut nodes = None;
            let mut movetime = None;
            let mut depth = None;
            let toks: Vec<&str> = t.split_whitespace().collect();
            for (i, k) in toks.iter().enumerate() {
                match *k {
                    "nodes" => nodes = toks.get(i + 1).and_then(|v| v.parse().ok()),
                    "movetime" => movetime = toks.get(i + 1).and_then(|v| v.parse().ok()),
                    "depth" => depth = toks.get(i + 1).and_then(|v| v.parse().ok()),
                    _ => {}
                }
            }
            let current_buf_reply = current
                .as_ref()
                .map(|b| {
                    let explicit_depth = depth.is_some();
                    let depth = depth
                        .unwrap_or(u32::from(max_depth))
                        .clamp(1, u32::from(max_depth));
                    let time = movetime
                        .filter(|ms| *ms > 0)
                        .map(Duration::from_millis)
                        .or_else(|| {
                            (nodes.is_none() && !explicit_depth)
                                .then(|| Duration::from_millis(1000))
                        });
                    let limits = SearchLimits {
                        time,
                        max_nodes: nodes,
                        max_depth: depth as u8,
                    };
                    let Some(r) = serve_search(&mut searcher, b, &bz_snaps, respect_401, bz, &limits) else {
                        return ("0000".to_string(), None);
                    };
                    // mandatory for gate analysis: what the engine thought of the move it played (buffered flush at end)
                    let final_pv = searcher.pv(b, r.best, 16);
                    let mut uai_buf = String::with_capacity(512);
                    if r.iters.is_empty() {
                        let ms = r.elapsed.as_millis().max(1);
                        uai_buf.push_str(&uai_info_line(r.depth, r.score, r.nodes, ms, 0, false, &final_pv));
                        uai_buf.push('\n');
                    } else {
                        let last_i = r.iters.len() - 1;
                        for (idx, it) in r.iters.iter().enumerate() {
                            if idx == last_i {
                                let ms = r.elapsed.as_millis().max(1);
                                uai_buf.push_str(&uai_info_line(
                                    u32::from(it.depth),
                                    r.score,
                                    r.nodes,
                                    ms,
                                    it.rfh,
                                    it.mirage,
                                    &final_pv,
                                ));
                            } else {
                                let pv_slice = &it.pv[..usize::from(it.pv_len)];
                                uai_buf.push_str(&uai_info_line(
                                    u32::from(it.depth),
                                    it.score,
                                    it.nodes,
                                    u128::from(it.ms),
                                    it.rfh,
                                    it.mirage,
                                    pv_slice,
                                ));
                            }
                            uai_buf.push('\n');
                        }
                    }
                    let reply = r.best.map(fmt_uai_move).unwrap_or_else(|| "0000".to_string());
                    uai_buf.push_str("bestmove ");
                    uai_buf.push_str(&reply);
                    uai_buf.push('\n');
                    (reply, Some(uai_buf))
                })
                .unwrap_or_else(|| ("0000".to_string(), None));
            if let Some(buf) = current_buf_reply.1 {
                use std::io::Write as _;
                let mut stdout = io::stdout().lock();
                let _ = stdout.write_all(buf.as_bytes());
                let _ = stdout.flush();
            } else {
                out_line(&format!("bestmove {}", current_buf_reply.0));
            }
        }
        // "stop" ignored: searches are synchronous.
    }
    ExitCode::SUCCESS
}

// ---------- match ----------

fn fmt_uai_move(m: Move) -> String {
    if m.is_clone() {
        Board::sq_name(m.to)
    } else {
        format!("{}{}", Board::sq_name(m.from), Board::sq_name(m.to))
    }
}

/// UAI `info` line for an iteration or finished search (`score mate N` in moves for proven results, else `score cp`).
/// `pv` is placed last so key-value parsers reading to end-of-line consume the principal variation cleanly.
fn uai_info_line(
    depth: u32,
    raw_score: i32,
    nodes: u64,
    ms: u128,
    rfh: u8,
    mirage: bool,
    pv: &[Move],
) -> String {
    let mate = titanium::search::MATE;
    let score = if raw_score.abs() >= mate - 2000 {
        let plies = mate - raw_score.abs();
        format!("mate {}", raw_score.signum() * (plies + 1) / 2)
    } else {
        format!("cp {raw_score}")
    };
    let ms_safe = ms.max(1);
    let mir_s = if mirage { " mir 1" } else { "" };
    let pv_s: String = pv.iter().map(|&m| fmt_uai_move(m)).collect::<Vec<_>>().join(" ");
    if pv_s.is_empty() {
        format!("info depth {depth} score {score} nodes {nodes} time {ms} nps {} rfh {rfh}{mir_s}", nodes as u128 * 1000 / ms_safe)
    } else {
        format!("info depth {depth} score {score} nodes {nodes} time {ms} nps {} rfh {rfh}{mir_s} pv {pv_s}", nodes as u128 * 1000 / ms_safe)
    }
}

// ---------- show ----------

fn show_cmd() -> ExitCode {
    let b = Board::start();
    println!("{}", b.pretty());
    println!("engine string: \"{}\"", b.to_string());
    println!("ataxx fen:     \"{}\"", b.to_ataxx_fen());
    ExitCode::SUCCESS
}

// ---------- sperft ----------

/// Fixed deterministic benchmark suite: start position + mid-game playouts.
fn sperft_positions(n: usize) -> Vec<Board> {
    let mut rng = Rng(0x5DEECE66D);
    let mut suite = vec![Board::start()];
    for plies in [8u32, 14, 20, 26, 30, 34, 38] {
        suite.push(random_position(&mut rng, plies));
    }
    suite.truncate(n.max(1));
    suite
}

/// Search-throughput benchmark ("perft for the search"): fixed depth, no
/// time limit, deterministic position suite. Node counts are reproducible,
/// nps tracks search optimizations (TT, ordering, eval).
fn sperft_cmd(
    depth: u8,
    positions: usize,
    tup_spec: Option<String>,
    tup_native: bool,
    network: Option<String>,
) -> ExitCode {
    let network = resolve_nnue_spec(&network);
    let nn = match load_nnue_spec(&network) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("sperft: {e}");
            return ExitCode::FAILURE;
        }
    };
    let suite = sperft_positions(positions);
    let tup = match load_tuple_preset(&tup_spec) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("sperft: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "Search benchmark: fixed depth {depth}, {} positions, 1M-entry TT\n",
        suite.len()
    );

    {
        let mut total_nodes = 0u64;
        let mut total_time = 0.0f64;
        for (i, b) in suite.iter().enumerate() {
            let mut searcher = Searcher::with_tt_bits_unconfigured(20);
            searcher.set_tuple(tup.as_ref());
            searcher.set_tuple_native(tup_native && tup.is_some());
            searcher.set_nnue(nn.as_ref());
            let limits = SearchLimits {
                time: None,
                max_nodes: None,
                max_depth: depth,
            };
            let t = Instant::now();
            let r = searcher.search(b, &limits);
            let dt = t.elapsed().as_secs_f64();
            total_nodes += r.nodes;
            total_time += dt;
            let _ = i;
        }
        println!(
            "  {:>12} nodes  {:>8.2} s  {:>8.2} Mnps",
            total_nodes,
            total_time,
            total_nodes as f64 / total_time / 1_000_000.0
        );
    }
    ExitCode::SUCCESS
}

// ---------- genbench ----------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Walk random playouts to reach varied mid-game positions.
fn random_position(rng: &mut Rng, plies: u32) -> Board {
    let mut b = Board::start();
    for _ in 0..plies {
        if b.game_over() {
            break;
        }
        let moves = b.legal_moves();
        if moves.is_empty() {
            b = b.make_pass();
            continue;
        }
        b = b.make(moves.move_at((rng.next() % moves.len() as u64) as usize));
    }
    b
}

fn genbench_cmd(iters: u64) -> ExitCode {
    let mut rng = Rng(0x243F6A8885A308D3);
    println!("Movegen benchmark, ~{iters} iterations per item\n");

    // Pre-generate a varied position pool (not part of the timed loops).
    let pool: Vec<Board> = (0..256).map(|_| random_position(&mut rng, 30)).collect();
    let pick = |i: u64| &pool[(i % 256) as usize];

    // 1) bulk target generation (the core bitboard op)
    let t = Instant::now();
    let mut acc = 0u64;
    for i in 0..iters {
        let b = pick(i);
        acc |= b.targets(0) | b.targets(1);
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "  targets x2          {:>10.0} /s   (acc {acc:x})",
        iters as f64 / dt
    );

    // 2) full legal move list fill
    let t = Instant::now();
    let mut total = 0u64;
    for i in 0..iters {
        total += pick(i).legal_moves().len() as u64;
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "  legal_moves fill    {:>10.0} /s   (avg {:.1} moves)",
        iters as f64 / dt,
        total as f64 / iters as f64
    );

    // 3) make(): direct AND vs INFECT_LUT
    let b = pick(7);
    let moves = b.legal_moves();
    let n = iters.min(4_000_000);
    let t = Instant::now();
    let mut sink = 0u64;
    for i in 0..n {
        let m = moves.move_at((i % moves.len() as u64) as usize);
        let next = b.make(m);
        sink ^= next.occ[0] ^ next.occ[1];
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "  make (AND)          {:>10.0} /s   (sink {sink:x})",
        n as f64 / dt
    );

    let t = Instant::now();
    let mut sink2 = 0u64;
    for i in 0..n {
        let m = moves.move_at((i % moves.len() as u64) as usize);
        let next = b.make_via_lut(m);
        sink2 ^= next.occ[0] ^ next.occ[1];
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "  make_via_lut        {:>10.0} /s   (sink {sink2:x})",
        n as f64 / dt
    );

    // 4) extraction: portable loop vs BMI2 PEXT
    let opp = b.opp();
    let t = Instant::now();
    let mut k = 0u64;
    for i in 0..2_000_000u64 {
        k += titanium::extract8(opp, (i % 49) as u8) as u64;
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "  extract8 (loop)     {:>10.0} /s   (k {k})",
        2_000_000.0 / dt
    );

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("bmi2") {
            let t = Instant::now();
            let mut k = 0u64;
            for i in 0..2_000_000u64 {
                k += unsafe { titanium::extract8_pext(opp, (i % 49) as u8) } as u64;
            }
            let dt = t.elapsed().as_secs_f64();
            println!(
                "  extract8 (PEXT)     {:>10.0} /s   (k {k})",
                2_000_000.0 / dt
            );
        } else {
            println!("  extract8 (PEXT)     not supported on this CPU");
        }
    }

    // 5) perft throughput for reference (raw bitboard movegen)
    let b0 = Board::start();
    let t = Instant::now();
    let nodes = titanium::perft_bb(b0.occ[0], b0.occ[1], b0.blockers, 4);
    let dt = t.elapsed().as_secs_f64();
    println!(
        "  perft(4)            {:>10.0} knps  ({nodes} nodes)",
        nodes as f64 / dt / 1000.0
    );

    ExitCode::SUCCESS
}

/// exp/fut-sn: compiled-in futility small net vs the torch reference (training/smallnet_export.py <out>.ref.txt), and
/// its speed on those inputs.
fn snparity_cmd(refp: Option<String>) -> ExitCode {
    let Some(p) = refp else {
        eprintln!("snparity: --ref FILE required");
        return ExitCode::FAILURE;
    };
    let text = fs::read_to_string(&p).unwrap_or_default();
    let net = titanium::smallnet::SmallNet::builtin();
    let rows: Vec<(u64, u64, u64, i32, i32, f64)> = text
        .lines()
        .filter_map(|l| {
            let t: Vec<&str> = l.split_whitespace().collect();
            (t.len() == 6).then(|| {
                (
                    u64::from_str_radix(t[0], 16).unwrap(),
                    u64::from_str_radix(t[1], 16).unwrap(),
                    u64::from_str_radix(t[2], 16).unwrap(),
                    t[3].parse().unwrap(),
                    t[4].parse().unwrap(),
                    t[5].parse().unwrap(),
                )
            })
        })
        .collect();
    let mut worst = 0f64;
    for r in &rows {
        worst = worst.max((net.bound(r.0, r.1, r.2, r.3, r.4) as f64 - r.5).abs());
    }
    let t = Instant::now();
    let mut s = 0i64;
    for _ in 0..200 {
        for r in &rows {
            s += std::hint::black_box(net.bound(r.0, r.1, r.2, r.3, r.4)) as i64;
        }
    }
    let ns = t.elapsed().as_nanos() as f64 / (200.0 * rows.len().max(1) as f64);
    let t2 = Instant::now();
    let mut s2 = 0f32;
    for _ in 0..200 {
        for r in &rows {
            s2 += std::hint::black_box(net.acc(r.0, r.1))[7] as f32;
        }
    }
    let ns_acc = t2.elapsed().as_nanos() as f64 / (200.0 * rows.len().max(1) as f64);
    let accs: Vec<titanium::smallnet::Acc> = rows.iter().map(|r| net.acc(r.0, r.1)).collect();
    let t3 = Instant::now();
    for _ in 0..200 {
        for (r, a) in rows.iter().zip(&accs) {
            s += std::hint::black_box(net.bound_acc(std::hint::black_box(a), 20, r.3, r.4)) as i64;
        }
    }
    let ns_head = t3.elapsed().as_nanos() as f64 / (200.0 * rows.len().max(1) as f64);
    println!(
        "snparity parts: full refresh {ns_acc:.0} ns, head {ns_head:.0} ns (chk {})",
        s2 as i64 % 7
    );
    println!("snparity: {} rows, max |rust - torch| = {:.2} cp (rounding <= 0.5), {:.0} ns/eval (chk {})", rows.len(), worst, ns, s % 7);
    if worst <= 1.0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}


// ---------- treebook ----------

/// Canonical key of a position's symmetry class: the minimum over the 8
/// square symmetries of (side-to-move stones, opponent stones, blockers).
/// Side-relative, so a colour-swapped twin maps to the same key too.
fn symmetry_key(b: &Board) -> (u64, u64, u64) {
    fn map(bb: u64, t: usize) -> u64 {
        let mut out = 0u64;
        let mut rest = bb;
        while rest != 0 {
            let sq = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let (r, c) = (sq / 7, sq % 7);
            let (r2, c2) = match t {
                0 => (r, c),
                1 => (r, 6 - c),
                2 => (6 - r, c),
                3 => (6 - r, 6 - c),
                4 => (c, r),
                5 => (c, 6 - r),
                6 => (6 - c, r),
                _ => (6 - c, 6 - r),
            };
            out |= 1u64 << (r2 * 7 + c2);
        }
        out
    }
    (0..8)
        .map(|t| (map(b.me(), t), map(b.opp(), t), map(b.blockers, t)))
        .min()
        .unwrap()
}

fn treebook_cmd(
    target: usize,
    max_ply: usize,
    nodes: u64,
    margin_cp: i32,
    max_abs_cp: i32,
    nnue_spec: Option<String>,
    out_path: Option<String>,
) -> ExitCode {
    if out_path.is_none() {
        eprintln!("treebook: --out <file> is required (never overwrite a live book by default)");
        return ExitCode::FAILURE;
    }
    let nnue_spec = resolve_nnue_spec(&nnue_spec);
    let net = match load_nnue_spec(&nnue_spec) {
        Ok(Some(n)) => n,
        Ok(None) => {
            eprintln!("treebook: no NNUE network specified or bundled");
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("treebook: failed to load NNUE: {e}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "treebook: target={target}, max-ply={max_ply}, nodes={nodes}, margin={margin_cp} cp, max-abs={max_abs_cp} cp, net={}",
        network_description(&nnue_spec)
    );

    let mut searcher = Searcher::new_unconfigured();
    searcher.set_nnue(Some(&net));

    let limits = SearchLimits {
        time: None,
        max_nodes: Some(nodes),
        max_depth: 30,
    };

    // Dedup on the symmetry class (8 board symmetries, side-to-move relative):
    // the standard start is symmetric, so raw hashes keep mirror twins and
    // every paired gate line would be played several times.
    let mut queue = std::collections::VecDeque::new();
    let mut visited = std::collections::HashSet::new();
    let mut book_keys = std::collections::HashSet::new();
    let mut scored: Vec<(i32, i32, i32, usize, String)> = Vec::new();

    let start = Board::start();
    visited.insert(symmetry_key(&start));
    queue.push_back((start, 0));

    let t0 = Instant::now();
    let mut positions_evaluated = 0usize;

    while let Some((b, ply)) = queue.pop_front() {
        if b.game_over() || !b.has_moves(b.turn) {
            continue;
        }

        // Balance = search score at the node (side to move), not static eval.
        let first = searcher.search_excluding(&b, &limits, &[]);
        let Some(first_mv) = first.best else { continue };
        positions_evaluated += 1;
        let eval_cp = first.score;
        let abs_eval = eval_cp.abs();
        let (b_cnt, w_cnt) = b.counts();
        let diff = (b_cnt as i32 - w_cnt as i32).abs();

        if ply >= 4 && diff <= 1 && abs_eval <= max_abs_cp {
            let fen = b.to_string();
            if book_keys.insert(symmetry_key(&b)) {
                let penalty = abs_eval + diff * 35;
                scored.push((penalty, abs_eval, eval_cp, diff as usize, fen));
                if scored.len() % 5000 == 0 || scored.len() == target {
                    println!(
                        "  [{:>5.1}s] Generated {:>6} / {} openings (queue: {:>5}, evaluated: {})",
                        t0.elapsed().as_secs_f64(),
                        scored.len(),
                        target,
                        queue.len(),
                        positions_evaluated
                    );
                }
                if scored.len() >= target {
                    break;
                }
            }
        }

        if ply >= max_ply {
            continue;
        }

        // Multi-PV: up to 4 distinct children (by symmetry class) within
        // margin of the best line; twins and duplicate clone sources are
        // banned without spending a branch slot.
        if first.score.abs() > 3000 {
            continue;
        }
        let mut banned: Vec<Move> = Vec::new();
        let mut kept = 0;
        let mut res_mv = Some(first_mv);
        let mut res_score = first.score;
        for _ in 0..12 {
            let Some(mv) = res_mv else { break };
            if first.score - res_score > margin_cp {
                break;
            }
            banned.push(mv);
            let next_b = b.make(mv);
            if visited.insert(symmetry_key(&next_b)) {
                queue.push_back((next_b, ply + 1));
                kept += 1;
                if kept == 4 {
                    break;
                }
            }
            let res = searcher.search_excluding(&b, &limits, &banned);
            positions_evaluated += 1;
            res_mv = res.best;
            res_score = res.score;
        }
    }

    println!(
        "\nExpansion finished in {:.2}s. Total openings collected: {}",
        t0.elapsed().as_secs_f64(),
        scored.len()
    );

    scored.sort_by_key(|x| x.0);

    let Some(out_file) = out_path else {
        eprintln!("treebook: --out <file> is required (never overwrite a live book by default)");
        return ExitCode::FAILURE;
    };
    println!("Writing sorted openings to {out_file}...");
    if let Some(parent) = std::path::Path::new(&out_file).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut writer = std::io::BufWriter::new(std::fs::File::create(&out_file).expect("create book file"));
    for (_, _, _, _, fen) in &scored {
        use std::io::Write as _;
        let _ = writeln!(writer, "{fen}");
    }

    println!("\nTop 5 openings generated:");
    for (i, (pen, _, ev, diff, fen)) in scored.iter().take(5).enumerate() {
        println!("  #{i}: penalty={pen:3} | eval={ev:+5} cp | diff={diff} | {fen}");
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serve_bz_falls_back_when_opponent_stuck_under_classic() {
        // White has no legal moves, Black is mobile -> bz_over() is true even though Black has a move.
        // `serve_search` in `--bz` mode must still return a legal Black move (never 0000 forfeit).
        let fen = "oxx4/xxx4/xxx4/7/7/7/6x x 0 1";
        let (b, snaps, r401) = Board::from_uai_position_bz(&format!("fen {fen}")).unwrap();
        assert!(b.has_moves(0) && !b.has_moves(1) && b.bz_over());
        let mut se = Searcher::with_tt_bits_unconfigured(14);
        let nn = titanium::nnue::Nnue::bundled();
        se.set_nnue(Some(&nn));
        let lim = SearchLimits { time: None, max_nodes: None, max_depth: 3 };
        let res = serve_search(&mut se, &b, &snaps, r401, true, &lim).expect("must return search result");
        let mv = res.best.expect("must not forfeit when side-to-move has legal moves");
        assert!(b.legal_moves().contains(&mv));
    }

    /// Botzone rules are the DEFAULT of every CLI search (the dataset is Botzone); `--classic` is the opt-out.
    /// This test exists so the default cannot silently flip back to classic (2026-11-23 incident: a measurement
    /// ran under classic rules because `bestmove` had no rule mode at all).
    #[test]
    fn botzone_rules_are_the_cli_default() {
        assert!(bz_default(&["bestmove".to_string(), "board".to_string()]));
        assert!(bz_default(&["play".to_string()]));
        assert!(bz_default(&["serve".to_string()]));
        assert!(!bz_default(&["bestmove".to_string(), "--classic".to_string()]));
        // the two rule sets really differ on a stuck-side position, so the default is not cosmetic
        let fen = "oxx4/xxx4/xxx4/7/7/7/6x x 0 1";
        let (b, _, _) = Board::from_uai_position_bz(&format!("fen {fen}")).unwrap();
        assert!(b.bz_over() && !b.game_over(), "botzone ends the game, classic would pass");
    }

    #[test]
    fn uai_info_line_places_pv_last() {
        let m1 = Move { from: 0, to: 1 };
        let m2 = Move { from: 48, to: 34 };
        let line = uai_info_line(7, 42, 12345, 25, 2, true, &[m1, m2]);
        assert!(line.starts_with("info depth 7 score cp 42 nodes 12345 time 25 nps "));
        assert!(line.contains(" rfh 2 mir 1 pv "));
        assert!(line.ends_with(&format!("pv {} {}", fmt_uai_move(m1), fmt_uai_move(m2))));
    }
}
