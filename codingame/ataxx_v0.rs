// CodinGame Ataxx v0 bot (pipeline proof): greedy 1-ply over the referee's legal actions.
// Board cells: 0 empty, 1 = player0, 2 = player1, 3 = wall. idx = x + y*7, y=0 is rank 1 (bottom).
// BLOCKER RULE (D2391): '#' is cell 3 here — a distinct non-empty, non-playable state, never
// read as empty. The v1 champion port must keep the trained equivalent: nnfeat BLOCKER_CODE
// (261, both perspectives; nnfeat.rs g1_scalar/g1_avx2), with off-board squares simply absent
// from features. pat3/T5B extraction reads blockers as empty (pat3.rs: "ignoring rare
// blockers") — do NOT deploy pat3 features on walled boards until the trunk is retrained
// for blocker-as-outside (Antigravity lane, see HANDOFFS top / DECISIONS D2392-D2393).
use std::io::{BufRead, Write};

fn parse_sq(b: &[u8]) -> Option<(usize, usize)> {
    if b.len() < 2 {
        return None;
    }
    let x = (b[0] as i32 - 'a' as i32) as usize;
    let y = (b[1] as i32 - '1' as i32) as usize;
    if x < 7 && y < 7 {
        Some((x, y))
    } else {
        None
    }
}

fn apply(cells: &[u8; 49], action: &str, own: u8, enemy: u8) -> Option<[u8; 49]> {
    let b = action.as_bytes();
    let mut c = *cells;
    let flip = |c: &mut [u8; 49], x: usize, y: usize| {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if (0..7).contains(&nx) && (0..7).contains(&ny) {
                    let i = nx as usize + ny as usize * 7;
                    if c[i] == enemy {
                        c[i] = own;
                    }
                }
            }
        }
    };
    if b.len() == 2 {
        let (x, y) = parse_sq(b)?;
        if c[x + y * 7] != 0 {
            return None;
        }
        c[x + y * 7] = own;
        flip(&mut c, x, y);
    } else if b.len() == 4 {
        let (sx, sy) = parse_sq(&b[0..2])?;
        let (dx, dy) = parse_sq(&b[2..4])?;
        if c[sx + sy * 7] != own || c[dx + dy * 7] != 0 {
            return None;
        }
        c[sx + sy * 7] = 0;
        c[dx + dy * 7] = own;
        flip(&mut c, dx, dy);
    } else {
        return None;
    }
    Some(c)
}

fn main() {
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let id_line = match lines.next() {
        Some(Ok(s)) => s,
        _ => return,
    };
    let id: i32 = id_line.trim().parse().unwrap_or(0);
    let own: u8 = if id == 0 { 1 } else { 2 };
    let enemy: u8 = if id == 0 { 2 } else { 1 };
    loop {
        let mut cells = [0u8; 49];
        let mut ok = true;
        for y in 0..7 {
            match lines.next() {
                // Protocol rows arrive bottom-to-top: first line is rank 1 (y=0).
                Some(Ok(s)) => {
                    let b = s.trim().as_bytes();
                    for x in 0..7 {
                        cells[x + y * 7] = match b.get(x) {
                            Some(b'0') => 1,
                            Some(b'1') => 2,
                            Some(b'#') => 3,
                            _ => 0,
                        };
                    }
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            break;
        }
        let _last = lines.next(); // lastAction, unused: board is authoritative
        let cnt_line = match lines.next() {
            Some(Ok(s)) => s,
            _ => break,
        };
        let n: usize = cnt_line.trim().parse().unwrap_or(0);
        let mut actions: Vec<String> = Vec::new();
        for _ in 0..n {
            match lines.next() {
                Some(Ok(s)) => actions.push(s.trim().to_string()),
                _ => break,
            }
        }
        if actions.is_empty() {
            break;
        }
        if actions.len() == 1 {
            // Covers pass (exact spelling is the referee's) and any forced move.
            writeln!(out, "{}", actions[0]).unwrap();
            out.flush().unwrap();
            continue;
        }
        let mut best: Option<&String> = None;
        let mut best_score = i32::MIN;
        for a in &actions {
            if let Some(c) = apply(&cells, a, own, enemy) {
                let score: i32 = c
                    .iter()
                    .map(|&v| if v == own { 1 } else if v == enemy { -1 } else { 0 })
                    .sum();
                if score > best_score {
                    best_score = score;
                    best = Some(a);
                }
            }
        }
        writeln!(out, "{}", best.unwrap_or(&actions[0])).unwrap();
        out.flush().unwrap();
    }
}
