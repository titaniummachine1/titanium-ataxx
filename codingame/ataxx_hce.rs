// CodinGame Ataxx HCE bot (branch codigame): compact Titanium-style board/movegen/search
// with heuristic eval. Learned-net weights cannot fit the 100000-char code limit and the
// sandbox has no internet (probe D2404), so v1 plays on HCE. Tuples: none (no pat3);
// movegen respects walls (blk bits are never targets). Internal sq = y*7+x, y=0 is rank 1.
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::time::Instant;

const MASK49: u64 = (1u64 << 49) - 1;

#[derive(Clone, Copy)]
struct Board {
    occ: [u64; 2],
    blk: u64,
    turn: usize,
    hash: u64,
}
impl Board {
    #[inline]
    fn empty(&self) -> u64 { !(self.occ[0] | self.occ[1] | self.blk) & MASK49 }
    #[inline]
    fn me(&self) -> u64 { self.occ[self.turn] }
    #[inline]
    fn opp(&self) -> u64 { self.occ[1 - self.turn] }
}

struct Geom {
    r1: [u64; 49],
    r2: [u64; 49],
    corner: u64,
    edge: u64,
    pst: [i32; 49],
    zob_p: [[u64; 49]; 2],
    zob_side: u64,
    zob_blk: [u64; 49],
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn build_geom() -> Geom {
    let mut g = Geom {
        r1: [0; 49], r2: [0; 49], corner: 0, edge: 0, pst: [0; 49],
        zob_p: [[0; 49]; 2], zob_side: 0, zob_blk: [0; 49],
    };
    let mut seed = 0x2545F4914F6CDD1Du64;
    for sq in 0..49usize {
        let x = (sq % 7) as i32;
        let y = (sq / 7) as i32;
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || nx > 6 || ny < 0 || ny > 6 { continue; }
                let d = dx.abs().max(dy.abs());
                let bit = 1u64 << ((ny * 7 + nx) as usize);
                if d == 1 { g.r1[sq] |= bit; }
                if d == 2 && dx.abs() == dy.abs() || d == 2 && (dx == 0 || dy == 0) { g.r2[sq] |= bit; }
            }
        }
        let on_edge = x == 0 || x == 6 || y == 0 || y == 6;
        let is_corner = on_edge && (x == 0 || x == 6) && (y == 0 || y == 6);
        if is_corner { g.corner |= 1u64 << sq; }
        if on_edge && !is_corner { g.edge |= 1u64 << sq; }
        let dc = (x - 3).abs().max((y - 3).abs());
        g.pst[sq] = if is_corner { 3 } else if on_edge { 1 } else if dc <= 1 { -1 } else { 0 };
        for c in 0..2 { g.zob_p[c][sq] = splitmix(&mut seed); }
        g.zob_blk[sq] = splitmix(&mut seed);
    }
    g.zob_side = splitmix(&mut seed);
    g
}

#[inline]
fn dilate(bits: u64, tab: &[u64; 49]) -> u64 {
    let mut out = 0u64;
    let mut b = bits;
    while b != 0 {
        let sq = b.trailing_zeros() as usize;
        out |= tab[sq];
        b &= b - 1;
    }
    out
}

fn gen_moves(g: &Geom, b: &Board, out: &mut Vec<(u8, u8)>) {
    out.clear();
    let me = b.me();
    let empty = b.empty();
    // Clones deduplicated by destination (identical child for any source).
    let mut cd = dilate(me, &g.r1) & empty;
    while cd != 0 {
        let to = cd.trailing_zeros() as u8;
        let from = (me & g.r1[to as usize]).trailing_zeros() as u8;
        out.push((from, to));
        cd &= cd - 1;
    }
    // Jumps: one per (source, dest).
    let mut srcs = me;
    while srcs != 0 {
        let from = srcs.trailing_zeros() as u8;
        let mut ds = g.r2[from as usize] & empty;
        while ds != 0 {
            let to = ds.trailing_zeros() as u8;
            out.push((from, to));
            ds &= ds - 1;
        }
        srcs &= srcs - 1;
    }
}

#[inline]
fn is_clone(g: &Geom, m: (u8, u8)) -> bool {
    (g.r1[m.0 as usize] >> m.1) & 1 == 1
}

fn make_move(g: &Geom, b: &Board, m: (u8, u8)) -> Board {
    let us = b.turn;
    let mut occ = b.occ;
    let mut hash = b.hash ^ g.zob_side;
    let (from, to) = (m.0 as usize, m.1 as usize);
    if !is_clone(g, m) {
        occ[us] &= !(1u64 << from);
        hash ^= g.zob_p[us][from];
    }
    occ[us] |= 1u64 << to;
    hash ^= g.zob_p[us][to];
    let mut flips = occ[1 - us] & g.r1[to];
    while flips != 0 {
        let sq = flips.trailing_zeros() as usize;
        hash ^= g.zob_p[1 - us][sq] ^ g.zob_p[us][sq];
        flips &= flips - 1;
    }
    occ[us] |= occ[1 - us] & g.r1[to];
    occ[1 - us] &= !g.r1[to];
    Board { occ, blk: b.blk, turn: 1 - us, hash }
}

fn board_hash(g: &Geom, occ: [u64; 2], blk: u64, turn: usize) -> u64 {
    let mut h: u64 = 0;
    for c in 0..2 {
        let mut bb = occ[c];
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            h ^= g.zob_p[c][sq];
            bb &= bb - 1;
        }
    }
    let mut bb = blk;
    while bb != 0 {
        let sq = bb.trailing_zeros() as usize;
        h ^= g.zob_blk[sq];
        bb &= bb - 1;
    }
    if turn == 1 { h ^= g.zob_side; }
    h
}

fn territory(g: &Geom, b: &Board) -> i32 {
    let _ = g;
    let empty = b.empty();
    let mut dm = [-1i16; 49];
    let mut dop = [-1i16; 49];
    let mut q: [u8; 49] = [0; 49];
    for side in 0..2 {
        let src = b.occ[side];
        let dist = if side == b.turn { &mut dm } else { &mut dop };
        let (mut qh, mut qt) = (0usize, 0usize);
        let mut bb = src;
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            dist[sq] = 0;
            q[qt] = sq as u8; qt += 1;
            bb &= bb - 1;
        }
        while qh < qt {
            let sq = q[qh] as usize; qh += 1;
            let d = dist[sq] + 1;
            let mut nb = g.r1[sq] & empty;
            while nb != 0 {
                let t = nb.trailing_zeros() as usize;
                if dist[t] < 0 { dist[t] = d; q[qt] = t as u8; qt += 1; }
                nb &= nb - 1;
            }
        }
    }
    let mut score = 0i32;
    let mut e = empty;
    while e != 0 {
        let sq = e.trailing_zeros() as usize;
        if dm[sq] >= 0 && (dop[sq] < 0 || dm[sq] < dop[sq]) { score += 1; }
        else if dop[sq] >= 0 && (dm[sq] < 0 || dop[sq] < dm[sq]) { score -= 1; }
        e &= e - 1;
    }
    score
}

fn eval_cp(g: &Geom, b: &Board) -> i32 {
    let us = b.turn;
    let me = b.occ[us];
    let op = b.occ[1 - us];
    let empty = b.empty();
    let empties = empty.count_ones() as i32;
    let matw = 14 + (30 - empties.min(30)) / 2;
    let diff = me.count_ones() as i32 - op.count_ones() as i32;
    let mob_me = (dilate(me, &g.r1) | dilate(me, &g.r2)) & empty;
    let mob_op = (dilate(op, &g.r1) | dilate(op, &g.r2)) & empty;
    let mob = mob_me.count_ones() as i32 - mob_op.count_ones() as i32;
    let corner = (me & g.corner).count_ones() as i32 - (op & g.corner).count_ones() as i32;
    let edge = (me & g.edge).count_ones() as i32 - (op & g.edge).count_ones() as i32;
    let mut pst = 0i32;
    let mut bb = me;
    while bb != 0 { let sq = bb.trailing_zeros() as usize; pst += g.pst[sq]; bb &= bb - 1; }
    bb = op;
    while bb != 0 { let sq = bb.trailing_zeros() as usize; pst -= g.pst[sq]; bb &= bb - 1; }
    let mut flip_pot = 0i32;
    let mut ds = mob_me;
    while ds != 0 { let t = ds.trailing_zeros() as usize; flip_pot += (op & g.r1[t]).count_ones() as i32; ds &= ds - 1; }
    ds = mob_op;
    while ds != 0 { let t = ds.trailing_zeros() as usize; flip_pot -= (me & g.r1[t]).count_ones() as i32; ds &= ds - 1; }
    let mut stuck = 0i32;
    bb = me;
    while bb != 0 {
        let sq = bb.trailing_zeros() as usize;
        if (g.r1[sq] | g.r2[sq]) & empty == 0 { stuck -= 1; }
        bb &= bb - 1;
    }
    bb = op;
    while bb != 0 {
        let sq = bb.trailing_zeros() as usize;
        if (g.r1[sq] | g.r2[sq]) & empty == 0 { stuck += 1; }
        bb &= bb - 1;
    }
    diff * matw + mob * 7 + corner * 28 + edge * 6 + pst * 3 + flip_pot * 3 + stuck * 10
        + territory(g, b) * 5
}

struct Searcher<'a> {
    g: &'a Geom,
    tt: HashMap<u64, (i32, i32, u8, (u8, u8))>,
    nodes: u64,
    deadline: Instant,
    stopped: bool,
}
impl<'a> Searcher<'a> {
    fn negamax(&mut self, b: &Board, depth: i32, alpha: i32, beta: i32, ply: i32) -> i32 {
        if (self.nodes & 1023) == 0 && Instant::now() > self.deadline { self.stopped = true; }
        if self.stopped { return 0; }
        self.nodes += 1;
        if depth <= 0 { return eval_cp(self.g, b); }
        let us = b.turn;
        let own_cnt = b.occ[us].count_ones() as i32;
        let opp_cnt = b.occ[1 - us].count_ones() as i32;
        if own_cnt == 0 { return -30000 + ply; }
        if opp_cnt == 0 { return 30000 - ply; }
        let mut tt_move: Option<(u8, u8)> = None;
        if depth >= 2 {
            if let Some(&(s, d, flag, mv)) = self.tt.get(&b.hash) {
                tt_move = Some(mv);
                if d >= depth && flag == 0 { return s; }
            }
        }
        let mut moves: Vec<(u8, u8)> = Vec::with_capacity(48);
        gen_moves(self.g, b, &mut moves);
        if moves.is_empty() {
            let other = Board { occ: b.occ, blk: b.blk, turn: 1 - us, hash: b.hash ^ self.g.zob_side };
            let mut om: Vec<(u8, u8)> = Vec::new();
            gen_moves(self.g, &other, &mut om);
            if om.is_empty() {
                return match own_cnt.cmp(&opp_cnt) {
                    std::cmp::Ordering::Greater => 29000,
                    std::cmp::Ordering::Less => -29000,
                    std::cmp::Ordering::Equal => 0,
                };
            }
            return -self.negamax(&other, depth, -beta, -alpha, ply + 1);
        }
        let opp_bb = b.opp();
        let mut scored: Vec<(i32, (u8, u8))> = moves
            .iter()
            .map(|&m| {
                let mut s = (opp_bb & self.g.r1[m.1 as usize]).count_ones() as i32 * 16;
                if Some(m) == tt_move { s += 1_000_000; }
                (s, m)
            })
            .collect();
        scored.sort_unstable_by(|a, b2| b2.0.cmp(&a.0));
        let mut best = scored[0].1;
        let mut best_score = i32::MIN / 2;
        let mut a = alpha;
        for &(_, m) in &scored {
            let child = make_move(self.g, b, m);
            let sc = -self.negamax(&child, depth - 1, -beta, -a, ply + 1);
            if self.stopped { return 0; }
            if sc > best_score { best_score = sc; best = m; }
            if sc > a { a = sc; }
            if a >= beta { break; }
        }
        if depth >= 2 {
            let flag = if best_score <= alpha { 2 } else if best_score >= beta { 1 } else { 0 };
            self.tt.insert(b.hash, (best_score, depth, flag, best));
        }
        best_score
    }
}

#[inline]
fn sq_to_cg(sq: u8) -> String {
    let mut s = String::with_capacity(2);
    s.push((b'a' + (sq % 7)) as char);
    s.push((b'1' + (sq / 7)) as char);
    s
}
#[inline]
fn cg_to_sq(a: &[u8]) -> Option<u8> {
    if a.len() < 2 || !(b'a'..=b'g').contains(&a[0]) || !(b'1'..=b'7').contains(&a[1]) { return None; }
    Some((a[1] - b'1') * 7 + (a[0] - b'a'))
}
fn move_to_cg(g: &Geom, m: (u8, u8)) -> String {
    if is_clone(g, m) { sq_to_cg(m.1) } else { sq_to_cg(m.0) + &sq_to_cg(m.1) }
}
fn cg_to_move(g: &Geom, b: &Board, a: &str) -> Option<(u8, u8)> {
    let al = a.as_bytes();
    let mut moves: Vec<(u8, u8)> = Vec::new();
    gen_moves(g, b, &mut moves);
    if al.len() == 2 {
        let to = cg_to_sq(al)?;
        moves.iter().copied().find(|&m| m.1 == to && is_clone(g, m))
    } else if al.len() == 4 {
        let from = cg_to_sq(&al[0..2])?;
        let to = cg_to_sq(&al[2..4])?;
        moves.iter().copied().find(|&m| m == (from, to))
    } else { None }
}

fn main() {
    let t0 = Instant::now();
    let g = build_geom();
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let id_line = match lines.next() { Some(Ok(s)) => s, _ => return };
    let id: usize = id_line.trim().parse().unwrap_or(0);
    let mut first = true;
    loop {
        let turn_start = Instant::now();
        let mut occ = [0u64; 2];
        let mut blk = 0u64;
        let mut ok = true;
        for y in 0..7usize {
            match lines.next() {
                Some(Ok(s)) => {
                    for (x, ch) in s.trim().chars().take(7).enumerate() {
                        let bit = 1u64 << (y * 7 + x);
                        if ch == '0' { occ[0] |= bit; }
                        else if ch == '1' { occ[1] |= bit; }
                        else if ch == '#' { blk |= bit; }
                    }
                }
                _ => { ok = false; break; }
            }
        }
        if !ok { break; }
        let _last = match lines.next() { Some(Ok(s)) => s, _ => break };
        let cnt_line = match lines.next() { Some(Ok(s)) => s, _ => break };
        let n: usize = cnt_line.trim().parse().unwrap_or(0);
        let mut actions: Vec<String> = Vec::new();
        for _ in 0..n {
            match lines.next() { Some(Ok(s)) => actions.push(s.trim().to_string()), _ => break }
        }
        if actions.is_empty() { break; }
        let hash = board_hash(&g, occ, blk, id);
        let board = Board { occ, blk, turn: id, hash };
        let answer: String = if actions.len() == 1 {
            actions[0].clone()
        } else {
            let legal_set: HashSet<&str> = actions.iter().map(|s| s.as_str()).collect();
            let mut moves: Vec<(u8, u8)> = Vec::new();
            gen_moves(&g, &board, &mut moves);
            let mut cands: Vec<(u8, u8)> = moves
                .iter().copied()
                .filter(|&m| legal_set.contains(move_to_cg(&g, m).as_str()))
                .collect();
            if cands.is_empty() {
                actions[0].clone()
            } else if cands.len() == 1 {
                move_to_cg(&g, cands[0])
            } else {
                let deadline = if first {
                    t0 + std::time::Duration::from_millis(880)
                } else {
                    turn_start + std::time::Duration::from_millis(85)
                };
                let mut searcher = Searcher {
                    g: &g, tt: HashMap::with_capacity(1 << 15), nodes: 0, deadline, stopped: false,
                };
                let mut best_move = cands[0];
                let mut completed = 0i32;
                for depth in 1..64i32 {
                    let mut iter_best = best_move;
                    let mut iter_score = i32::MIN / 2;
                    let mut alpha = i32::MIN / 2;
                    let mut aborted = false;
                    for &m in &cands {
                        let child = make_move(&g, &board, m);
                        let sc = -searcher.negamax(&child, depth - 1, i32::MIN / 2, -alpha, 1);
                        if searcher.stopped { aborted = true; break; }
                        if sc > iter_score { iter_score = sc; iter_best = m; }
                        if sc > alpha { alpha = sc; }
                    }
                    if aborted { break; }
                    best_move = iter_best;
                    completed = depth;
                    if let Some(pos) = cands.iter().position(|&m| m == best_move) { cands.swap(0, pos); }
                    if Instant::now() > deadline { break; }
                }
                eprintln!("hce turn nodes={} depth={} move={}", searcher.nodes, completed, move_to_cg(&g, best_move));
                let s = move_to_cg(&g, best_move);
                if legal_set.contains(s.as_str()) {
                    s
                } else {
                    let mut fb = actions[0].clone();
                    let mut fb_sc = i32::MIN;
                    for a in &actions {
                        if let Some(m) = cg_to_move(&g, &board, a) {
                            let sc = eval_cp(&g, &make_move(&g, &board, m));
                            if sc > fb_sc { fb_sc = sc; fb = a.clone(); }
                        }
                    }
                    fb
                }
            }
        };
        writeln!(out, "{}", answer).unwrap();
        out.flush().unwrap();
        first = false;
    }
}
