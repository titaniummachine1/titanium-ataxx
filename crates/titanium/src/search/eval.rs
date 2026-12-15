//! Hand-crafted evaluation (also serves as the v2 NNUE skip feature).

use crate::board::{box1, reach_union, Board};
use crate::tuple::TupleTable;

const MATERIAL: i32 = 100;
const TEMPO: i32 = 150;
const CONTACT_PEN: i32 = 15;
const MULTICAP_PEN: i32 = 20;

#[inline]
fn enemy_landings(b: &Board, them: u8) -> u64 {
    b.empty() & reach_union(b.occ[them as usize])
}

/// E2: own stones adjacent (ring-1) to an enemy-reachable empty square.
#[inline]
fn endangered_count(b: &Board, side: u8, landings_them: u64) -> u32 {
    (b.occ[side as usize] & box1(landings_them)).count_ones()
}

/// E4: extra own stones beyond the first converted at each enemy-reachable landing square.
#[inline]
fn multicapture_penalty(b: &Board, side: u8, landings_them: u64) -> i32 {
    if landings_them == 0 {
        return 0;
    }
    let [p0, p1, p2, p3] = crate::nnfeat::victim_planes(b.occ[side as usize]);
    let active = landings_them & (p1 | p2 | p3);
    if active == 0 {
        return 0;
    }
    let extra = (active & p0).count_ones()
        + 2 * (active & p1).count_ones()
        + 4 * (active & p2).count_ones()
        + 8 * (active & p3).count_ones()
        - active.count_ones();
    extra as i32 * MULTICAP_PEN
}

/// Side-to-move hand evaluation (material + PST + tempo + E2 contact + E4 multicapture + optional tuples).
/// On the exp/codingame-squeezed branch the D991 model (d991.rs) takes
/// precedence when loaded: it is the trained HCE+pairs evaluator in cp units.
pub fn evaluate(b: &Board, tup: Option<&TupleTable>, native_tup: bool) -> i32 {
    if let Some(t) = crate::tuple22::global_tuple22() {
        return t.eval_cp(b).round().clamp(-30000.0, 30000.0) as i32;
    }
    if let Some(t) = crate::tuple32::global_tuple32() {
        return t.eval_cp(b).round().clamp(-30000.0, 30000.0) as i32;
    }
    static D991: std::sync::OnceLock<Option<crate::d991::D991Table>> = std::sync::OnceLock::new();
    let t = D991.get_or_init(crate::d991::D991Table::load);
    if let Some(t) = t {
        return t.eval_cp(b).round().clamp(-30000.0, 30000.0) as i32;
    }
    let mut score = MATERIAL * (b.piece_cnt[0] as i32 - b.piece_cnt[1] as i32) + b.pst;
    if native_tup {
        if b.turn == 0 {
            score += TEMPO;
        } else {
            score -= TEMPO;
        }
        let out = if b.turn == 0 { score } else { -score };
        if let Some(t) = tup {
            return out + t.forward(b);
        }
        return out;
    }
    let land_b = enemy_landings(b, 1);
    let land_w = enemy_landings(b, 0);
    score -= CONTACT_PEN * endangered_count(b, 0, land_b) as i32;
    score += CONTACT_PEN * endangered_count(b, 1, land_w) as i32;
    score -= multicapture_penalty(b, 0, land_b);
    score += multicapture_penalty(b, 1, land_w);
    if b.turn == 0 {
        score += TEMPO;
    } else {
        score -= TEMPO;
    }
    let mut out = if b.turn == 0 { score } else { -score };
    if let Some(t) = tup {
        let land_me = if b.turn == 0 { land_w } else { land_b };
        let land_opp = if b.turn == 0 { land_b } else { land_w };
        out += t.forward_fast(b, land_me, land_opp);
    }
    out
}
