#!/usr/bin/env python3
"""Generate the single-file CodinGame Ataxx bot from the codigame-branch engine sources.

Modules board/pat3/nnfeat/tnn5 are embedded verbatim (cfg(test) blocks stripped);
config::fingerprint is stubbed (id only). Weights (t5b4p_routea.tnn) are base64-embedded.
Output: codingame/ataxx_titanium.rs  (compile: rustc -O ataxx_titanium.rs)
"""
import base64, pathlib, re, sys

ROOT = pathlib.Path(r"C:\gitProjects\codigame-ataxx")
SRC = ROOT / "crates" / "titanium" / "src"
WEIGHTS = pathlib.Path(r"C:\gitProjects\titanium-ataxx\data\nnue\t5b4p_routea.tnn")
OUT = ROOT / "codingame" / "ataxx_titanium.rs"

def strip_cfg_test(src: str) -> str:
    lines = src.splitlines()
    out, i, n = [], 0, len(lines)
    while i < n:
        if lines[i].strip() == "#[cfg(test)]":
            # find the item: skip blank lines, then decide use vs block item
            j = i + 1
            while j < n and lines[j].strip() == "":
                j += 1
            head = lines[j].strip() if j < n else ""
            if head.startswith("use "):
                i = j + 1
                continue
            # brace-match the item from its first '{'
            depth, started, k = 0, False, j
            while k < n:
                for ch in lines[k]:
                    if ch == "{":
                        depth += 1; started = True
                    elif ch == "}":
                        depth -= 1
                k += 1
                if started and depth == 0:
                    break
            i = k
            continue
        out.append(lines[i]); i += 1
    return "\n".join(out)

BOT_MAIN = r'''
// ===================== CodinGame adapter + search (generated bot) =====================
use crate::board::{Board, Move, MoveList};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::time::Instant;

fn b64decode(s: &str) -> Vec<u8> {
    fn val(c: u8) -> u8 {
        match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() * 3 / 4 + 3);
    let mut i = 0;
    while i + 4 <= b.len() {
        let v = ((val(b[i]) as u32) << 18) | ((val(b[i + 1]) as u32) << 12)
            | ((val(b[i + 2]) as u32) << 6) | val(b[i + 3]) as u32;
        out.push((v >> 16) as u8);
        if b[i + 2] != b'=' { out.push((v >> 8) as u8); }
        if b[i + 3] != b'=' { out.push(v as u8); }
        i += 4;
    }
    out
}

#[inline]
fn cg_file(sq: u8) -> u8 { b'a' + (sq % 7) }
#[inline]
fn cg_rank(sq: u8) -> u8 { b'1' + (6 - (sq / 7)) } // engine rank0 = top row = CodinGame rank 7
#[inline]
fn sq_to_cg(sq: u8) -> String { String::from_utf8(vec![cg_file(sq), cg_rank(sq)]).unwrap() }
#[inline]
fn cg_to_sq(file: u8, rank: u8) -> Option<u8> {
    if !(b'a'..=b'g').contains(&file) || !(b'1'..=b'7').contains(&rank) { return None; }
    let col = file - b'a';
    let eng_row = 7 - (rank - b'1') - 1;
    Some(eng_row * 7 + col)
}
fn move_to_cg(m: Move) -> String {
    if m.is_clone() { sq_to_cg(m.to) } else { sq_to_cg(m.from) + &sq_to_cg(m.to) }
}
fn cg_to_move(b: &Board, a: &str) -> Option<Move> {
    let al = a.as_bytes();
    let mut list = MoveList::new();
    b.legal_moves_dedup_into(&mut list);
    if al.len() == 2 {
        let to = cg_to_sq(al[0], al[1])?;
        for m in list.iter() { if m.to == to && m.is_clone() { return Some(m); } }
        None
    } else if al.len() == 4 {
        let from = cg_to_sq(al[0], al[1])?;
        let to = cg_to_sq(al[2], al[3])?;
        for m in list.iter() { if m.from == from && m.to == to { return Some(m); } }
        None
    } else { None }
}

#[inline]
fn eval_cp(net: &tnn5::Tnn5, b: &Board) -> i32 {
    let (logit, _) = net.forward_with_dis(b);
    (logit * 400.0) as i32
}

struct Searcher<'a> {
    net: &'a tnn5::Tnn5,
    tt: HashMap<u64, (i32, i32, u8, Move)>,
    nodes: u64,
    deadline: Instant,
    stopped: bool,
}
impl<'a> Searcher<'a> {
    fn negamax(&mut self, b: &Board, depth: i32, alpha: i32, beta: i32, ply: i32) -> i32 {
        if (self.nodes & 1023) == 0 && Instant::now() > self.deadline { self.stopped = true; }
        if self.stopped { return 0; }
        self.nodes += 1;
        if depth <= 0 { return eval_cp(self.net, b); }
        let us = b.turn as usize;
        let own_cnt = b.occ[us].count_ones() as i32;
        let opp_cnt = b.occ[1 - us].count_ones() as i32;
        if own_cnt == 0 { return -30000 + ply; }
        if opp_cnt == 0 { return 30000 - ply; }
        // TT probe
        let key = b.hash;
        let mut tt_move: Option<Move> = None;
        if depth >= 2 {
            if let Some(&(s, d, flag, mv)) = self.tt.get(&key) {
                tt_move = Some(mv);
                if d >= depth {
                    match flag {
                        0 => return s,
                        1 => { if s > alpha { /* fallthrough with bound */ let _ = s; } }
                        _ => {}
                    }
                }
            }
        }
        let mut list = MoveList::new();
        b.legal_moves_dedup_into(&mut list);
        if list.is_empty() {
            // Pass if opponent can move; else terminal piece diff.
            let other = Board::from_occ(b.occ[0], b.occ[1], b.blockers, 1 - b.turn);
            let mut ol = MoveList::new();
            other.legal_moves_dedup_into(&mut ol);
            if ol.is_empty() {
                return match own_cnt.cmp(&opp_cnt) { std::cmp::Ordering::Greater => 29000, std::cmp::Ordering::Less => -29000, std::cmp::Ordering::Equal => 0 };
            }
            return -self.negamax(&other, depth, -beta, -alpha, ply + 1);
        }
        for i in 0..list.len() {
            let m = list.move_at(i);
            let mut s = (b.captures(m.to) as i32) * 16;
            if Some(m) == tt_move { s += 1_000_000; }
            list.set_score(i, s);
        }
        let mut best = Move::PASS;
        let mut best_score = i32::MIN / 2;
        let mut a = alpha;
        while !list.is_empty() {
            let m = list.pop_best();
            let child = b.make(m);
            let sc = -self.negamax(&child, depth - 1, -beta, -a, ply + 1);
            if self.stopped { return 0; }
            if sc > best_score { best_score = sc; best = m; }
            if sc > a { a = sc; }
            if a >= beta { break; }
        }
        if best_score > -30000 && depth >= 2 {
            let flag = if best_score <= alpha { 2 } else if best_score >= beta { 1 } else { 0 };
            self.tt.insert(key, (best_score, depth, flag, best));
        }
        best_score
    }
}

fn main() {
    let t0 = Instant::now();
    let weights = b64decode(WEIGHTS_B64);
    let net = tnn5::Tnn5::parse(&weights).ok();
    if let Some(n) = &net { let _ = n.forward_with_dis(&Board::start()); } // build pat3 tables now
    eprintln!("init_ms={} net_ok={}", t0.elapsed().as_millis(), net.is_some());
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let id_line = match lines.next() { Some(Ok(s)) => s, _ => return };
    let id: i32 = id_line.trim().parse().unwrap_or(0);
    let mut first = true;
    loop {
        let turn_start = Instant::now();
        let mut occ = [0u64; 2];
        let mut blockers = 0u64;
        let mut ok = true;
        for r in 0..7usize {
            // CodinGame rows arrive bottom-to-top (r=0 is rank 1); engine rank 0 is the TOP row.
            let eng_row = 6 - r;
            match lines.next() {
                Some(Ok(s)) => {
                    for (x, ch) in s.trim().chars().take(7).enumerate() {
                        let sq = (eng_row * 7 + x) as u8;
                        let bit = 1u64 << sq;
                        match ch { '0' => occ[0] |= bit, '1' => blockers |= bit, '#' => blockers |= bit,
                                   _ => { if ch == '#' { blockers |= bit; } } }
                        if ch == '1' { occ[1] |= bit; blockers &= !bit; }
                    }
                }
                _ => { ok = false; break; }
            }
        }
        if !ok { break; }
        let _last = lines.next();
        let cnt_line = match lines.next() { Some(Ok(s)) => s, _ => break };
        let n: usize = cnt_line.trim().parse().unwrap_or(0);
        let mut actions: Vec<String> = Vec::new();
        for _ in 0..n { match lines.next() { Some(Ok(s)) => actions.push(s.trim().to_string()), _ => break } }
        if actions.is_empty() { break; }
        let board = Board::from_occ(occ[0], occ[1], blockers, id as u8);
        let answer: String = if actions.len() == 1 {
            actions[0].clone()
        } else if let Some(net) = &net {
            let legal_set: HashSet<&str> = actions.iter().map(|s| s.as_str()).collect();
            let mut list = MoveList::new();
            board.legal_moves_dedup_into(&mut list);
            let mut cands: Vec<Move> = list.iter().filter(|m| legal_set.contains(move_to_cg(*m).as_str())).collect();
            if cands.is_empty() {
                actions[0].clone()
            } else if cands.len() == 1 {
                move_to_cg(cands[0])
            } else {
                let budget_ms = if first { 850 } else { 85 };
                let deadline = if first { t0 + std::time::Duration::from_millis(880) } else { turn_start + std::time::Duration::from_millis(budget_ms) };
                let mut searcher = Searcher { net, tt: HashMap::with_capacity(1 << 15), nodes: 0, deadline, stopped: false };
                let mut best_move = cands[0];
                let mut completed_depth = 0;
                for depth in 1..64i32 {
                    let mut iter_best = best_move;
                    let mut iter_score = i32::MIN / 2;
                    let mut alpha = i32::MIN / 2;
                    let mut aborted = false;
                    for &m in &cands {
                        let child = board.make(m);
                        let sc = -searcher.negamax(&child, depth - 1, i32::MIN / 2, -alpha, 1);
                        if searcher.stopped { aborted = true; break; }
                        if sc > iter_score { iter_score = sc; iter_best = m; }
                        if sc > alpha { alpha = sc; }
                    }
                    if aborted { break; }
                    best_move = iter_best;
                    completed_depth = depth;
                    // order candidates: moved-to-front via swap with first
                    if let Some(pos) = cands.iter().position(|&m| m == best_move) { cands.swap(0, pos); }
                    if Instant::now() > deadline { break; }
                }
                eprintln!("bot turn nodes={} depth={} move={}", searcher.nodes, completed_depth, move_to_cg(best_move));
                let s = move_to_cg(best_move);
                if legal_set.contains(s.as_str()) { s } else {
                    // Safety: best-by-1ply among referee actions mapped to engine moves.
                    let mut fb = actions[0].clone();
                    let mut fb_sc = i32::MIN;
                    for a in &actions {
                        if let Some(m) = cg_to_move(&board, a) {
                            let sc = eval_cp(net, &board.make(m));
                            if sc > fb_sc { fb_sc = sc; fb = a.clone(); }
                        }
                    }
                    fb
                }
            }
        } else {
            actions[0].clone()
        };
        writeln!(out, "{}", answer).unwrap();
        out.flush().unwrap();
        first = false;
    }
}
'''

def main() -> int:
    mods = []
    for name in ["board", "pat3", "nnfeat", "tnn5"]:
        src = (SRC / f"{name}.rs").read_text(encoding="utf-8").replace("core::arch", "std::arch")
        mods.append(f"mod {name} {{\n{strip_cfg_test(src)}\n}}\n")
    stub = ("mod config {\n    pub fn fingerprint(d: &[u8]) -> u64 {\n"
            "        let mut h: u64 = 0xcbf29ce4; for &x in d { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); } h\n    }\n}\n"
            "mod search {\n    pub fn eval_profile_on() -> bool { false }\n"
            "    pub fn prof_ticks() -> u64 { 0 }\n"
            "    pub fn prof_add(_slot: u32, _v: u64) {}\n}\n")
    b64 = base64.b64encode(WEIGHTS.read_bytes()).decode()
    chunks = [b64[i:i+100] for i in range(0, len(b64), 100)]
    b64_expr = "concat!(\n" + ",\n".join(f'"{c}"' for c in chunks) + "\n)"
    main_src = BOT_MAIN.replace("WEIGHTS_B64", f"({b64_expr})")
    header = "// GENERATED by codingame/gen_bot.py — single-file CodinGame bot. Do not edit by hand.\n// Engine modules verbatim from crates/titanium/src (branch codigame); weights = t5b4p_routea.tnn (E6F490BA) base64.\n// Tuples IGNORE blockers/outside (pat3 status quo, D2400); movegen respects blockers (Board).\n"
    OUT.write_text(header + "".join(mods) + stub + main_src, encoding="utf-8")
    print(f"wrote {OUT} bytes={OUT.stat().st_size:,} weights_b64_chars={len(b64):,}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
