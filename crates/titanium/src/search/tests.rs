use super::*;
use super::bz::*;
use super::knobs::*;
use super::order::*;
use super::tt::*;
use crate::board::RING1;

#[test]
fn bundled_knob_table_is_the_tuned_one() {
    // D1369: the shipped per-stage table parses, is complete (17 knobs x 16 buckets) and differs from the plain constants.
    let t = bundled_knobs();
    assert!(t.iter().any(|k| *k != KNOB_DEFAULT));
    assert_eq!(t[0].v[K_RFP], 232); // rfp1@0 of theta_800
    assert_eq!(knob_table(), t);
}

#[test]
fn knob_spec_parses_and_refuses() {
    let t = parse_knobs("").unwrap();
    assert!(t.iter().all(|k| *k == KNOB_DEFAULT));
    let t = parse_knobs("fut_div=60, rfp1@3=200").unwrap();
    assert_eq!(t[0].v[K_FUT_DIV], 60);
    assert_eq!(t[15].v[K_FUT_DIV], 60);
    assert_eq!(t[3].v[K_RFP], 200);
    assert_eq!(t[4].v[K_RFP], RFP_MARGINS[0]);
    assert!(parse_knobs("nope=1").is_err());
    assert!(parse_knobs("fut_div=0").is_err());
    assert!(parse_knobs("rfp1@16=1").is_err());
    assert!(parse_knobs("pc_r=6").is_err());
    assert_eq!(bundled_knobs()[0].v[K_SN_D1], 55);
    assert_eq!(bundled_knobs()[0].v[K_SN_BIAS], 75);
    assert_eq!(bundled_knobs()[15].v[K_SN_D1], 55);
    assert_eq!(bundled_knobs()[15].v[K_SN_BIAS], 75);
    let z = parse_knobs("sn_d1=0,sn_bias=0").unwrap();
    assert_eq!(z[0].v[K_SN_D1], 0);
    assert_eq!(z[0].v[K_SN_BIAS], 0);
    assert!(parse_knobs("sn_d1=501").is_err());
    assert!(parse_knobs("sn_bias=301").is_err());
    let ext = parse_knobs("imp_rfp=60,imp_lmr=8,lmr_hist=50,lmr_pv=1,cont_hist=4,asp_w=40,root_pvs=1").unwrap();
    assert_eq!(ext[0].v[K_IMP_RFP], 60);
    assert_eq!(ext[0].v[K_IMP_LMR], 8);
    assert_eq!(ext[0].v[K_LMR_HIST], 50);
    assert_eq!(ext[0].v[K_LMR_PV], 1);
    assert_eq!(ext[0].v[K_CONT_HIST], 4);
    assert_eq!(ext[0].v[K_ASP_W], 40);
    assert_eq!(ext[0].v[K_ROOT_PVS], 1);
    assert!(parse_knobs("lmr_pv=2").is_err());
    assert!(parse_knobs("root_pvs=2").is_err());
    assert!(parse_knobs("imp_rfp=1001").is_err());
    assert_eq!(knob_bucket(49), 15);
    assert_eq!(knob_bucket(0), 0);
    assert_eq!(knob_bucket(4), 1);
}
use crate::board::Board;

fn no_time(depth: u8) -> SearchLimits {
    SearchLimits {
        time: None,
        max_nodes: None,
        max_depth: depth,
    }
}

/// Cutting the search mid-iteration (partial adoption) must always leave a legal move, a real score and a depth.
#[test]
fn partial_iteration_adoption_keeps_a_legal_move() {
    let mut seed = 0x51ed_270b_0f13_a7c9u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut list = crate::board::MoveList::new();
    let mut b = Board::start();
    let mut checked = 0;
    for _ in 0..40 {
        b.legal_moves_dedup_into(&mut list);
        if list.len() == 0 {
            break;
        }
        for nodes in [20u64, 60, 150, 400, 1200, 3000] {
            let mut se = Searcher::with_tt_bits(16);
            let lim = SearchLimits { time: None, max_nodes: Some(nodes), max_depth: u8::MAX };
            let r = se.search(&b, &lim);
            let m = r.best.expect("a move must always come back");
            assert!((0..list.len()).any(|i| list.move_at(i) == m), "illegal move at {nodes} nodes");
            assert!(r.depth >= 1 && r.score != i32::MIN);
            checked += 1;
        }
        let i = (next() % list.len() as u64) as usize;
        b = b.make(list.move_at(i));
    }
    assert!(checked >= 60);
}

/// A killer clone depends on its destination only; a jump keeps its origin (the child differs per origin).
#[test]
fn killer_key_clone_ignores_source_jump_does_not() {
    use crate::board::Move;
    // destination 16 = (row 2, col 2): sources 8 and 9 are both adjacent (clones), 0 and 2 are two away (jumps)
    let (c1, c2) = (Move { from: 8, to: 16 }, Move { from: 15, to: 16 });
    assert!(c1.is_clone() && c2.is_clone());
    assert_eq!(kill_key(c1), kill_key(c2));
    let (j1, j2) = (Move { from: 0, to: 16 }, Move { from: 2, to: 16 });
    assert!(!j1.is_clone() && !j2.is_clone());
    assert_ne!(kill_key(j1), kill_key(j2));
    assert_ne!(kill_key(c1), kill_key(j1));
}

#[test]
fn finds_capture() {
    // Black g5 clones next to the lone white piece on f4 and converts it.
    let board = ".......
                 .......
                 .......
                 .....o.
                 ......x
                 .......
                 ....... b";
    let b = Board::from_str(board).unwrap();
    let r = best_move(&b, &no_time(4));
    let m = r.best.expect("must find a move");
    let after = b.make(m);
    let (black, white) = after.counts();
    assert_eq!(white, 0, "white piece must be captured, move {:?}", m);
    assert!(black >= 2, "black must not lose pieces");
}

#[test]
fn prefers_big_infection() {
    // Whites on d7 and d5; jumping d4->c6/d6/e6 converts both at once.
    let board = "...o...
                 .......
                 ...o...
                 ...x...
                 .......
                 .......
                 ....... b";
    let b = Board::from_str(board).unwrap();
    let r = best_move(&b, &no_time(3));
    let m = r.best.expect("must find a move");
    let caps = b.captures(m.to);
    assert_eq!(caps, 2, "should convert both whites, got {:?}", m);
    assert!(matches!(m.to as usize, 9 | 10 | 11), "landing {:#?}", m);
}

#[test]
fn handles_pass_position() {
    // Black is fully enclosed (ring1 + ring2 all occupied): no legal move,
    // but white can still move, so search must handle the pass.
    let board = ".......
                 .......
                 .......
                 .......
                 .ooooo.
                 .ooooo.
                 .ooxoo. b";
    let b = Board::from_str(board).unwrap();
    assert!(!b.has_moves(0));
    assert!(b.has_moves(1));
    let r = best_move(&b, &no_time(4));
    assert!(r.best.is_none());
    assert!(r.score < 0); // black is buried
}

#[test]
fn search_terminates() {
    let b = Board::start();
    let r = best_move(&b, &no_time(6));
    assert!(r.best.is_some());
    assert!(r.nodes > 0);
}

#[test]
fn node_budget_stops_first() {
    // A 1000-node budget must stay close to the budget (overshoot
    // bounded by the last node expansion) and still return a move.
    let b = Board::start();
    let limits = SearchLimits {
        time: None,
        max_nodes: Some(1000),
        max_depth: 20,
    };
    let r = best_move(&b, &limits);
    assert!(r.nodes < 3000, "nodes {}", r.nodes);
    assert!(r.best.is_some());
}

#[test]
fn lazy_ordering_finds_valid_move() {
    // Lazy selection must return some legal move from the start.
    let b = Board::start();
    let mut s = Searcher::with_tt_bits(16);
    let r = s.search(&b, &no_time(5));
    let m = r.best.expect("lazy ordering must find a move");
    assert!(b.legal_moves().contains(&m), "{m:?} illegal");
}

// ---- Botzone-rules search (ported from the Botzone bundle) ----

#[test]
fn bz_full_board_is_instant_terminal() {
    let rows: Vec<String> = (0..7)
        .map(|r| {
            (0..7)
                .map(|f| if (r + f) % 2 == 0 { 'x' } else { 'o' })
                .collect()
        })
        .collect();
    let s = rows.join(
        "
",
    ) + " b";
    let b = Board::from_str(&s).unwrap();
    assert_eq!(b.counts(), (25, 24));
    assert!(b.bz_over());
    assert_eq!(b.bz_counts(), (25, 24)); // both stuck -> raw counts
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search_bz(&b, &no_time(6));
    assert_eq!(r.nodes, 0, "full board must search nothing");
    assert_eq!(r.score, MATE, "black up 25-24");
    assert!(r.best.is_none());
}

#[test]
fn bz_stuck_opponent_is_instant_terminal() {
    // White boxed into the corner (no legal reply), black mobile: game over,
    // black gets every empty square: 48v1 -> MATE, zero nodes.
    let s = "oxx....
xxx....
xxx....
.......
.......
.......
......x b";
    let b = Board::from_str(s).unwrap();
    assert!(b.has_moves(0));
    assert!(!b.has_moves(1));
    assert!(b.bz_over());
    assert_eq!(b.bz_counts(), (48, 1));
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search_bz(&b, &no_time(6));
    assert_eq!(r.nodes, 0, "finished game must search nothing");
    assert_eq!(r.score, MATE);
    assert!(r.best.is_none());
}

#[test]
fn bz_stuck_side_to_move_loses_by_count() {
    let board = ".......
.......
.......
.......
.ooooo.
.ooooo.
.ooxoo. b";
    let b = Board::from_str(board).unwrap();
    assert!(!b.has_moves(0));
    assert!(b.has_moves(1));
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search_bz(&b, &no_time(4));
    assert!(r.best.is_none());
    assert!(r.score < 0, "buried black loses, score {}", r.score);
}

#[test]
fn classic_oracle_stuck_opponent_tiebreak_prefers_clone() {
    // White boxed in (no reply to any black move): every root move reaches the
    // ply>0 Botzone-oracle terminal at the same mate distance, so scores tie.
    // Tiebreak must prefer a clone (fills board) over a jump (vacates source).
    let s = "oxx....
xxx....
xxx....
.......
.......
.......
......x b";
    let b = Board::from_str(s).unwrap();
    assert!(b.has_moves(0));
    assert!(!b.has_moves(1));
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search(&b, &no_time(1));
    let m = r.best.expect("classic search must still play a legal move");
    assert!(b.legal_moves().contains(&m), "{m:?} illegal");
    assert!(r.score > MATE - 2000, "oracle mate expected, got {}", r.score);
    assert!(m.is_clone(), "depth-1 terminal tie must prefer clone, got {m:?}");
    let mut se6 = Searcher::with_tt_bits(16);
    let r6 = se6.search(&b, &no_time(6));
    let m6 = r6.best.expect("deep search must still play a legal move");
    assert!(b.legal_moves().contains(&m6), "{m6:?} illegal");
    assert!(r6.score > MATE - 2000, "deep oracle mate expected, got {}", r6.score);
}

#[test]
fn classic_oracle_white_wall_clones_fill_not_jump_break() {
    // White on the right wall, 2 wide (files f,g); black wall 2 wide (d,e) to
    // its left; empty board (a,b,c) beyond. White has no moves while the wall
    // is intact. A black jump vacates a wall square and frees white; clones
    // keep the blockade and fill the board. Best move must be a clone.
    let row = "...xxoo";
    let s = (0..7).map(|_| row).collect::<Vec<_>>().join("\n") + " b";
    let b = Board::from_str(&s).unwrap();
    assert!(b.has_moves(0));
    assert!(!b.has_moves(1), "white must be boxed in at the root");
    assert!(b.bz_over());
    assert_eq!(b.counts(), (14, 14));
    // One-ply check only: clone passes, jump fails (depth 1 is enough here).
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search(&b, &no_time(1));
    let m = r.best.expect("must play a move");
    assert!(b.legal_moves().contains(&m), "{m:?} illegal");
    assert!(r.score > MATE - 2000, "oracle mate expected, got {}", r.score);
    assert!(m.is_clone(), "must clone-fill, not jump-break: {m:?}");
}

#[test]
fn classic_oracle_hole_plug_or_lose_clone() {
    // Wall position with one hole (e4) in the black wall next to white.
    // Black to move must clone d4->e4 plugging the hole; any other move lets
    // white clone into e4 and flip 5 wall stones (d3,d4,d5,e3,e5).
    let mut rows: Vec<String> = (0..7).map(|_| "...xxoo".to_string()).collect();
    rows[3] = "...x.oo".to_string(); // rank4: hole at e4 (file e)
    let s = rows.join("\n") + " b";
    let b = Board::from_str(&s).unwrap();
    assert!(b.has_moves(0) && b.has_moves(1), "both mobile while hole open");
    assert!(!b.bz_over());
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search(&b, &no_time(4));
    let m = r.best.expect("must play a move");
    assert!(b.legal_moves().contains(&m), "{m:?} illegal");
    assert!(m.is_clone(), "must plug hole with a clone, got {m:?}");
    assert_eq!(m.to, 25, "clone must land on e4 hole, got {m:?}");
    assert!(r.score > MATE - 2000, "plug leads to oracle mate, got {}", r.score);
}

#[test]
fn classic_oracle_white_takes_hole() {
    // Same hole, white to move: white clone into e4 flips 5 black wall stones.
    let mut rows: Vec<String> = (0..7).map(|_| "...xxoo".to_string()).collect();
    rows[3] = "...x.oo".to_string();
    let s = rows.join("\n") + " w";
    let b = Board::from_str(&s).unwrap();
    assert_eq!(b.turn, 1);
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search(&b, &no_time(4));
    let m = r.best.expect("must play a move");
    assert!(b.legal_moves().contains(&m), "{m:?} illegal");
    assert!(m.is_clone(), "white take-back must be the clone into the hole, got {m:?}");
    assert_eq!(m.to, 25, "clone must land on e4 hole, got {m:?}");
    assert!(b.captures(m.to) >= 5, "hole clone flips the wall, caps {}", b.captures(m.to));
}

// Play-out to termination at the played clock: 100 ms/move budget, but search
// ends early once the oracle terminal is found (nothing more to search).
#[test]
fn classic_oracle_clone_fill_playout() {
    // Intact wall, black to move: play out with engine moves (classic exterior,
    // white passes while stuck). Every black move must be a clone filling the
    // board; final counts 35-14 when full.
    let row = "...xxoo";
    let s = (0..7).map(|_| row).collect::<Vec<_>>().join("\n") + " b";
    let mut b = Board::from_str(&s).unwrap();
    let mut se = Searcher::with_tt_bits(16);
    for _ in 0..100 {
        if b.empty() == 0 {
            break;
        }
        if !b.has_moves(b.turn) {
            b = b.make_pass();
            continue;
        }
        #[cfg(debug_assertions)]
        let limits = SearchLimits {
            time: Some(std::time::Duration::from_millis(1000)),
            max_nodes: None,
            max_depth: 255,
        };
        #[cfg(not(debug_assertions))]
        let limits = SearchLimits {
            time: Some(std::time::Duration::from_millis(100)),
            max_nodes: None,
            max_depth: 255,
        };
        let r = se.search(&b, &limits);
        #[cfg(debug_assertions)]
        assert!(
            r.depth == 1 && r.elapsed.as_millis() < 1000,
            "search must finish early at depth 1 on oracle terminal, depth={} took {} ms",
            r.depth,
            r.elapsed.as_millis()
        );
        #[cfg(not(debug_assertions))]
        assert!(
            r.elapsed.as_millis() < 100,
            "search must finish early on oracle terminal, took {} ms",
            r.elapsed.as_millis()
        );
        let m = r.best.expect("mobile side must have a move");
        if b.turn == 0 {
            assert!(m.is_clone(), "black must clone-fill, got {m:?}");
        }
        b = b.make(m);
    }
    assert_eq!(b.empty(), 0, "board must fill completely");
    assert_eq!(b.counts(), (35, 14));
}

#[test]
fn classic_oracle_white_wall_hole_black_clones_fill() {
    // Same wall as classic_oracle_white_wall_clones_fill_not_jump_break, but one
    // WHITE piece in the corner (g7, top-right) is removed. The hole gives white
    // legal moves again (clone/jump into g7) while it is otherwise stuck. Black
    // to move must start filling the empty side with clones; any jump vacates a
    // wall square (directly, or the e7->g7 plug-jump vacating e7) and frees
    // white to flip the wall. Best move must be a clone.
    let mut rows: Vec<String> = (0..7).map(|_| "...xxoo".to_string()).collect();
    rows[0] = "...xxo.".to_string(); // rank7: g7 (top-right corner) empty
    let s = rows.join("\n") + " b";
    let b = Board::from_str(&s).unwrap();
    assert!(b.has_moves(0), "black must be mobile");
    assert!(b.has_moves(1), "hole must give white legal moves");
    assert!(!b.bz_over());
    // Played clock: 100 ms/move (B9), not fixed depth. At fixed depth 4 the
    // engine still plug-jumps e7g7 (horizon: white's g5e7 flip-5 refutation
    // lands beyond the leaf eval's favour); by depth 6+ / 100 ms it correctly
    // clone-fills instead (CLI sweep: depth10 in 40 ms).
    let mut se = Searcher::with_tt_bits(16);
    #[cfg(debug_assertions)]
    let limits = no_time(6);
    #[cfg(not(debug_assertions))]
    let limits = SearchLimits {
        time: Some(std::time::Duration::from_millis(100)),
        max_nodes: None,
        max_depth: 255,
    };
    let r = se.search(&b, &limits);
    let m = r.best.expect("must play a move");
    assert!(b.legal_moves().contains(&m), "{m:?} illegal");
    assert!(m.is_clone(), "must clone-fill, not jump/blunder: {m:?}");
}

#[test]
fn bz_rules_still_terminates_from_start() {
    let b = Board::botzone_start();
    assert_eq!(b.counts(), (2, 2));
    assert_eq!(
        b.legal_moves().len(),
        16 * 1 + 0,
        "2 stones x (3 clones + 5 jumps)"
    );
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search_bz(&b, &no_time(4));
    assert!(r.best.is_some());
    assert!(r.nodes > 0);
}

#[test]
fn external_stop_flag_cuts_the_search() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    let flag = Arc::new(AtomicBool::new(false));
    let b = Board::botzone_start();
    let mut se = Searcher::with_tt_bits(16);
    se.set_stop_flag(Some(flag.clone()));
    // unflagged: depth-8 search runs well past 2048 nodes
    let free = se.search(&b, &no_time(10));
    // (was depth 8 > 20000: the engine got leaner since; the test only needs a search far longer than one poll)
    assert!(free.nodes > 8_000, "baseline nodes {}", free.nodes);
    // flagged from the start: stops at the first poll (<= 2048 nodes) but still returns a move
    flag.store(true, Ordering::Relaxed);
    se.reset_for_new_game();
    let cut = se.search(&b, &no_time(30));
    assert!(cut.nodes <= 4096, "stopped late: {} nodes", cut.nodes);
    assert!(cut.best.is_some());
}

#[test]
fn winning_mate_stops_at_mate_depth_not_max_depth() {
    // Black can wipe out white in 1 ply with a clone next to the lone white stone.
    // Even with max_depth = u8::MAX (255), iterative deepening must stop at depth 1.
    let board = ".......
                 .......
                 .......
                 .....o.
                 ......x
                 .......
                 ....... b";
    let b = Board::from_str(board).unwrap();
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search_bz(&b, &no_time(u8::MAX));
    assert_eq!(r.score, MATE - 1, "must find mate in 1 ply");
    assert_eq!(r.depth, 1, "must stop at depth 1 instead of looping to 255, got {}", r.depth);
    assert_eq!(r.stopped_by, Some(StopReason::Completed));
}

#[test]
fn losing_mate_picks_longest_delay_and_does_not_spin_to_255() {
    // White dominates the board; only two empty squares remain (a7 and g7).
    // Black has one stone at b7 and one at g5:
    // - If black clones to a7 (filling a7), white immediately fills g7 on ply 2 -> mate in 2 (-MATE + 2).
    // - If black jumps b7->a7 (vacating b7), white still has to fill more squares; or we test
    //   two concrete legal moves with different terminal lengths.
    // Here: 1 empty square at a7 (sq 0), except black can either clone to a7 (fills board in 1 ply -> -MATE + 1)
    // or jump c7->a7 (leaves c7 empty, so white must move on ply 2 -> -MATE + 2).
    let board = ".oxoooo
                 ooooooo
                 ooooooo
                 ooooooo
                 ooooooo
                 ooooooo
                 ooooooo b";
    let b = Board::from_str(board).unwrap();
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search_bz(&b, &no_time(u8::MAX));
    let mv = r.best.expect("must return a delaying move");
    assert!(!mv.is_clone(), "black must jump c7->a7 to delay loss to 2 plies instead of cloning (1 ply), got {mv:?}");
    assert_eq!(r.score, -MATE + 2, "longest delay is 2 plies (-MATE + 2), got {}", r.score);
    assert!(r.depth <= 3, "exhausted terminal tree must stop without spinning to 255, got depth {}", r.depth);
}

#[test]
fn in_tree_circular_repetition_is_pruned() {
    // Two stones separated by blockers so no captures or immediate wipeouts occur.
    // Jump moves can shuffle, but in-tree circular repetitions are pruned so search completes cleanly.
    let board = "x.##.o.
                 .......
                 .......
                 .......
                 .......
                 .......
                 ....... b";
    let b = Board::from_str(board).unwrap();
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search_bz(&b, &no_time(6));
    assert!(r.best.is_some());
    assert_eq!(r.depth, 6);
    assert_eq!(r.stopped_by, Some(StopReason::Completed));
}

#[test]
fn bz_ply_401_cuts_off_after_black_201st_move() {
    // Black has 4 stones and trails White (5 stones), EXCEPT c5->d6 (clone) captures e6 to lead 5-3.
    // At game_ply == 400 (Black's 201st move, snaps.len() == 401), the judge terminates immediately after
    // ply 401, so that 1-ply capture solves to +MATE - 1 at depth 1. At game_ply == 401 the game is over (0 nodes).
    let board = ".....oo
                 ....o..
                 ..x....
                 .......
                 .......
                 x....o.
                 xx...o. b";
    let b = Board::from_str(board).unwrap();
    assert_eq!(b.counts(), (4, 5));

    let mut se = Searcher::with_tt_bits(16);
    let snaps_400 = vec![(b.occ[0], b.occ[1]); 401];
    let r400 = se.search_bz_game(&b, &no_time(6), &[], &snaps_400, true);
    assert_eq!(r400.score, MATE - 1, "ply-401 winning flip must solve at MATE - 1, got {}", r400.score);
    assert_eq!(r400.depth, 1, "401-ply endgame must stop at depth 1, got {}", r400.depth);
    let mv = r400.best.expect("must return move at game_ply 400");
    let (fb, fw) = b.make(mv).bz_counts();
    assert!(fb > fw, "must play capturing move to win ply 401, got ({fb}, {fw})");

    // Solving near the ply-401 wall must not pollute TT for non-401 searches of the same board.
    let r_unbounded = se.search_bz_game(&b, &no_time(2), &[], &[], false);
    assert!(r_unbounded.score.abs() < MATE_BOUND, "horizon taint leaked into non-401 search: {}", r_unbounded.score);

    // At game_ply == 399 (White's 200th move, bz_max_plies == 2), White must avoid letting Black
    // reach a winning ply-401 board: exact 2-ply horizon finishes at depth 2 with no TT leakage.
    let bw = Board::from_str(
        ".....oo
         ....o..
         ..x....
         .......
         .......
         x....o.
         xx...o. w",
    )
    .unwrap();
    let snaps_399 = vec![(bw.occ[0], bw.occ[1]); 400];
    let mut sew = Searcher::with_tt_bits(16);
    let r399 = sew.search_bz_game(&bw, &no_time(6), &[], &snaps_399, true);
    assert_eq!(r399.depth, 2, "ply-399 exact 401 horizon should complete at depth 2, got {}", r399.depth);
    assert!(r399.score >= MATE_BOUND, "White up 5-4 can preserve ply-401 win in 2 plies, got {}", r399.score);
    let rw_clean = sew.search_bz_game(&bw, &no_time(2), &[], &[], false);
    assert!(rw_clean.score.abs() < MATE_BOUND, "ply-399 horizon leaked into TT: {}", rw_clean.score);

    // At game_ply == 401 (snaps.len() == 402), game already ended on ply 401 -> 0 nodes.
    let snaps_401 = vec![(b.occ[0], b.occ[1]); 402];
    let r401 = se.search_bz_game(&b, &no_time(6), &[], &snaps_401, true);
    assert_eq!(r401.nodes, 0, "past ply 401 must search 0 nodes");
    assert_eq!(r401.score, -MATE, "trailing 4-5 scores as loss at terminal 401");
}

#[test]
fn bz_forces_opponent_into_circular_move_forfeit_trap() {
    // White has 15 stones vs Black's 1 stone, so White wins by massive material EXCEPT its only
    // mobile piece is walled into {a7 (0), c7 (2)}, while Black jumps among {f7 (5), d5 (17), f5 (19)}.
    // After (x@f7,o@a7)->(x@f5,o@a7)->(x@f5,o@c7)->(x@d5,o@c7)->(x@d5,o@a7), Black's jump d5->f5
    // puts White into (x@f5, o@a7) where White's SOLE move a7->c7 repeats (snaps[1], snaps[2])
    // and forfeits White by CIRCULAR_MOVE regardless of stone count.
    let root0 = Board::from_str(
        "o#.##x#
         #######
         ###.#.#
         #######
         #######
         ooooooo
         ooooooo b",
    )
    .unwrap();
    // Moves on root0: f7(5) jumps to d5(17) or f5(19). White a7(0) jumps ONLY to c7(2).
    let j_f7_f5 = Move { from: 5, to: 19 };
    let j_a7_c7 = Move { from: 0, to: 2 };
    let j_f5_d5 = Move { from: 19, to: 17 };
    let j_c7_a7 = Move { from: 2, to: 0 };
    let j_d5_f5 = Move { from: 17, to: 19 };

    let mut cur = root0;
    let mut snaps = vec![(cur.occ[0], cur.occ[1])];
    for mv in [j_f7_f5, j_a7_c7, j_f5_d5, j_c7_a7] {
        assert!(cur.legal_moves().contains(&mv), "illegal setup move {mv:?}");
        snaps.push(placement_snap(&cur, mv));
        cur = cur.make(mv);
    }
    // Now at `cur` (x@d5, o@a7, snaps.len()==5): Black's turn.
    // snaps = [0:(f7,a7), 1:(f5,a7), 2:(f5,c7), 3:(d5,c7), 4:(d5,a7)].
    // If Black plays d5->f5 (cur->(f5,a7) == snaps[1]), White MUST play a7->c7 ((f5,c7) == snaps[2]),
    // which repeats (snaps[1], snaps[2]) and forfeits White by CIRCULAR_MOVE!
    // Note: Black's `d5->f5` is tested both at max_depth=1 (hitting the depth==0 check) and max_depth=3.
    let mut se = Searcher::with_tt_bits(16);
    let r1 = se.search_bz_game(&cur, &no_time(1), &[], &snaps, true);
    assert_eq!(r1.best, Some(j_d5_f5), "depth-1 search must spot forced CIRCULAR_MOVE trap");
    assert_eq!(r1.score, MATE - 1, "depth-1 trap score must be MATE - 1, got {}", r1.score);

    let r3 = se.search_bz_game(&cur, &no_time(3), &[], &snaps, true);
    assert_eq!(r3.best, Some(j_d5_f5), "depth-3 search must spot forced CIRCULAR_MOVE trap");
    assert_eq!(r3.score, MATE - 1, "depth-3 trap score must be MATE - 1, got {}", r3.score);

    // Clean search on the SAME board `cur` without prior trap history must NOT see a cached +MATE!
    let r_clean = se.search_bz_game(&cur, &no_time(2), &[], &[], false);
    assert!(r_clean.score < 0, "TT poisoned by trap search! clean score = {}", r_clean.score);
}

#[test]
fn bz_allows_legal_revisit_when_prior_move_differs() {
    // White (15 stones vs Black's 1) can cycle a7<->c7; Black can jump between f7(5), d5(17), f5(19)
    // with NO clone moves anywhere.
    // At depth 4 from b0 = (x@f7, o@a7):
    //   ply0 B: f7->f5 (s1), ply1 W: a7->c7 (s2), ply2 B: f5->f7 (s3), ply3 W: c7->a7 (s4 == s0).
    // Old path_hash banned ply3 (W c7->a7) 1 ply too early, giving Black a fake +MATE-3!
    // Botzone judge PERMITS s4 because s3=(f7,c7) never appeared before, so White does not forfeit on ply 3.
    let b0 = Board::from_str(
        "o#.##x#
         #######
         ###.#.#
         #######
         #######
         ooooooo
         ooooooo b",
    )
    .unwrap();
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search_bz_game(&b0, &no_time(4), &[], &[], false);
    assert!(
        r.score < 0,
        "legal 4-ply revisit s4 must not trigger fake repetition forfeit mate: score = {}",
        r.score
    );
}

#[test]
fn bz_ban_collector_matches_naive_across_distances_and_overflow() {
    // 1. Random legal jump-heavy BZ sequences from random positions: verify that no alternating
    // non-pass placement-snap sequence ever repeats at distance 1, 2, or 3 even across captures.
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut list = MoveList::new();
    for _case in 0..80 {
        let mut b = Board::botzone_start();
        let warmup = (next_u64() % 18) as usize;
        for _ in 0..warmup {
            b.legal_moves_dedup_into(&mut list);
            if list.is_empty() || b.bz_over() {
                break;
            }
            let idx = (next_u64() as usize) % list.len();
            b = b.make(list.move_at(idx));
        }
        if b.bz_over() {
            continue;
        }
        let mut snaps = vec![(b.occ[0], b.occ[1])];
        let mut rbase = 0usize;
        for _step in 0..40 {
            b.legal_moves_dedup_into(&mut list);
            if list.is_empty() || b.bz_over() {
                break;
            }
            // Bias heavily toward jumps so same-epoch sequences happen often.
            let mut jumps = Vec::new();
            for i in 0..list.len() {
                let m = list.move_at(i);
                if !m.is_clone() {
                    jumps.push(m);
                }
            }
            let m = if !jumps.is_empty() && (next_u64() % 10 != 0) {
                jumps[(next_u64() as usize) % jumps.len()]
            } else {
                list.move_at((next_u64() as usize) % list.len())
            };
            snaps.push(placement_snap(&b, m));
            b = b.make(m);
            let cur = snaps.len() - 1;
            if m.is_clone() {
                rbase = cur;
            } else if cur >= rbase + 1 {
                let last = snaps[cur];
                for prev in rbase..cur {
                    let dist = cur - prev;
                    if dist <= 3 {
                        assert_ne!(
                            snaps[prev], last,
                            "unexpected snapshot repeat at distance {dist}"
                        );
                    }
                }
            }
        }
    }

    // 2. Directly verify collect_bz_bans_cold + is_bz_snap_banned on >32 banned successors (overflow path)
    // and stack-preserving child truncation.
    let mut se = Searcher::with_tt_bits(12);
    let root_snap = (0x1u64, 0x2u64);
    se.bz_snaps.clear();
    for i in 0..40u64 {
        se.bz_snaps.push(root_snap);
        se.bz_snaps.push((0x100u64 + i, 0x200u64));
    }
    // Final spacing >= 4 before current snapshot.
    se.bz_snaps.push((0x999u64, 0x888u64));
    se.bz_snaps.push((0x99Au64, 0x889u64));
    se.bz_snaps.push((0x99Bu64, 0x88Au64));
    se.bz_snaps.push(root_snap);
    let cur_v = se.bz_snaps.len() - 1;
    // Pre-seed ancestor entry at index 0..1 to ensure child truncation never clobbers ancestors.
    se.bz_banned.clear();
    se.bz_banned.push((0xDEAD, 0xBEEF));
    let (n, overflow) = se.collect_bz_bans_cold(cur_v, 0, 1);
    assert_eq!(n, 32);
    assert!(overflow);
    assert_eq!(se.bz_banned[0], (0xDEAD, 0xBEEF));
    for i in 0..40u64 {
        assert!(
            se.is_bz_snap_banned(cur_v, 0, 1, n, overflow, (0x100u64 + i, 0x200u64)),
            "overflow ban {i} must still be caught"
        );
    }
    assert!(!se.is_bz_snap_banned(cur_v, 0, 1, n, overflow, (0x100u64 + 99, 0x200u64)));
}

#[test]
fn bz_step1c_depth0_unbanned_and_clean_cutoff_stay_untainted() {
    let mut se = Searcher::with_tt_bits(12);
    let b = Board::botzone_start();
    let root_snap = (b.occ[0], b.occ[1]);
    let moves = b.legal_moves();
    let banned_jump = moves
        .iter()
        .find(|m| !m.is_clone())
        .expect("startpos has legal jumps");
    let banned_snap = placement_snap(&b, banned_jump);

    // Set up history at ply=1 (`cur_v = 4`, `rbase = 0`, `bz_start_ply = 4`) where `banned_jump`
    // repeats `bz_snaps[0] -> bz_snaps[1]`, while clones & other jumps remain unbanned.
    se.bz_base_offset = 3;
    se.bz_start_ply = 4;
    se.bz_max_plies = 400;
    se.bz_snaps.clear();
    se.bz_snaps.push(root_snap);
    se.bz_snaps.push(banned_snap);
    se.bz_snaps.push((0xAA, 0xBB));
    se.bz_snaps.push((0xCC, 0xDD));
    se.bz_snaps.push(root_snap); // index 4 == cur_v for ply 1
    se.bz_snaps.resize(4 + MAX_PLY + 2, (0, 0));
    se.bz_ply[1] = BzPly {
        rep_base: 0,
        ban_start: 0,
        tainted: false,
    };

    // 1. Depth-0 leaf with unbanned legal moves must NOT set `tainted = true`.
    let d0_score = se.negamax::<true>(&b, -MATE, MATE, 0, 1, true);
    assert!(d0_score > -MATE_BOUND, "unbanned depth-0 leaf returns static_eval");
    assert!(
        !se.bz_ply[1].tainted,
        "depth-0 static_eval with unbanned moves must not taint parent"
    );

    // 2. Depth-1 search with a clean beta cutoff on an unbanned move must clear taint and store FLAG_LOWER in TT.
    se.tt.clear();
    se.bz_ply[1] = BzPly {
        rep_base: 0,
        ban_start: 0,
        tainted: false,
    };
    let d1_cut = se.negamax::<true>(&b, -25000, -24999, 1, 1, true);
    assert!(d1_cut >= -24999, "must fail high against -24999 beta");
    assert!(
        !se.bz_ply[1].tainted,
        "clean beta cutoff on unbanned move must leave node untainted"
    );
    let tt_hit = se
        .tt
        .probe_e(b.hash, b.empty().count_ones() as u8)
        .expect("clean beta cutoff under n_banned > 0 must store into TT");
    assert_eq!(tt_hit.flag, FLAG_LOWER);
}

#[test]
fn tt_aging_and_fail_low_preservation() {
    let mut tt = Tt::new(10);
    let key = 123456789u64;
    // a real jump (a1 -> c1): the TT hands back its ttcodec move code
    let mv_good = Move { from: 0, to: 2 }.to_u32();
    let code_good = crate::ttcodec::code_of_u32(mv_good) as u32;
    assert!(code_good >= 50);

    // 1. Store an exact bound with a good move
    tt.store_e(key, mv_good, 150, 6, FLAG_EXACT, 30, 1);
    assert_eq!(tt.probe_e(key, 30).unwrap().mv, code_good);
    assert_eq!(tt.probe_e(key, 30).unwrap().score, 150);

    // 2. A deeper search on the same position fails low (FLAG_UPPER)
    tt.store_e(key, 0xFFFF, 50, 8, FLAG_UPPER, 30, 1);
    // The good move must be preserved!
    assert_eq!(tt.probe_e(key, 30).unwrap().mv, code_good, "refutation move must be preserved on fail-low");
    assert_eq!(tt.probe_e(key, 30).unwrap().score, 50);

    // 3. Test age replacement: position from old turn gets evicted by fresh search
    tt.step_age();
    tt.step_age();
    let other_key = key ^ (1 << 40); // same bucket, different check bits
    tt.store_e(other_key, 99, 200, 3, FLAG_EXACT, 30, 1);
    assert_eq!(tt.probe_e(other_key, 30).unwrap().score, 200);
}

#[test]
fn packed_tt_bucket_round_trips_every_field() {
    let mk = |i: usize| TtE2 {
        chk: 0xDEAD_BEEFu32 ^ (i as u32).wrapping_mul(0x0101_0101),
        score: if i == 3 { MATE - 17 } else if i == 4 { -MATE + 250 } else { -12345 + i as i32 * 7000 },
        code: 529 - i as u16 * 77,
        depth: 250 - i as u8,
        flag: (i % 3) as u8 + 1,
        imp: (i % 4) as u8,
        age: (i * 3 % 16) as u8,
        empties: 49 - i as u8 * 8,
        ext: ((i * 5 + 1) & 31) as u8,
    };
    let mut bk = TtBucket::EMPTY;
    for i in 0..TT_MAX_WAYS {
        assert_eq!(bk.flag(i), 0, "an all-zero slot is empty");
        bk.set(i, &mk(i));
    }
    let check = |bk: &TtBucket| {
        for i in 0..TT_MAX_WAYS {
            let (g, w) = (bk.get(i), mk(i));
            assert_eq!((g.chk, g.score, g.code, g.depth), (w.chk, w.score, w.code, w.depth), "slot {i}");
            assert_eq!((g.flag, g.imp, g.age, g.empties, g.ext), (w.flag, w.imp, w.age, w.empties, w.ext), "slot {i}");
        }
    };
    check(&bk);
    // rewriting the age of one slot and the whole of another leaves the neighbours alone
    bk.set_age(2, 13);
    assert_eq!(bk.age(2), 13);
    let mut e = bk.get(2);
    e.age = mk(2).age;
    bk.set(2, &e);
    check(&bk);
    bk.set(5, &mk(5));
    check(&bk);
}

#[test]
fn warm_tt_reduces_search_nodes() {
    let b = Board::start();
    let mut se = Searcher::with_tt_bits(16);
    // Initial search to depth 6
    let r1 = se.search(&b, &no_time(6));
    assert_eq!(r1.depth, 6);
    let nodes1 = r1.nodes;

    // In a persistent session, searching the same root position again
    // starts from depth 1 but TT cutoffs massively prune the tree.
    let r2 = se.search(&b, &no_time(6));
    assert_eq!(r2.depth, 6);
    assert!(r2.nodes < nodes1, "warm start nodes ({}) must be fewer than cold start ({})", r2.nodes, nodes1);
}

#[test]
fn pack_and_unpack_eval_dis_roundtrips_without_sentinel_collision() {
    for eval_cp in [-30000, -12345, -1, 0, 1, 420, 30000] {
        for dis_cp in [0, 1, 75, 450, 2500, 30000] {
            let packed = pack_eval_dis(eval_cp, dis_cp);
            assert_ne!(packed, i32::MIN, "packed value must never collide with i32::MIN sentinel");
            let (e, d) = unpack_eval_dis(packed);
            assert_eq!(e, eval_cp.clamp(-16384, 16383));
            assert_eq!(d, dis_cp.clamp(0, 16383));
        }
    }
}

#[test]
fn gen_and_score_matches_reference() {
    let mut x: u64 = 0xD1B5_4A32_D192_ED03;
    let next_u64 = |s: &mut u64| {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    };
    let mut killers = [(0u32, 0u32); MAX_PLY];
    let mut history = Box::new([[[0i32; 49]; 49]; 2]);
    for s in 0..2 {
        for f in 0..49 {
            for t in 0..49 {
                history[s][f][t] = ((next_u64(&mut x) % (2 * HIST_MAX as u64)) as i64 - HIST_MAX as i64) as i32;
            }
        }
    }
    let pol = crate::policy::bundled().expect("bundled policy");
    // synthetic TPOL3 head (the bundled one is the real played head; both go through the one ordering path)
    let pol3 = {
        let mut raw = b"TPOL3\0\0\0".to_vec();
        raw.extend_from_slice(&0u32.to_le_bytes());
        for i in 0..crate::policy::SLOTS { raw.extend_from_slice(&(((i as i32 - 49) as f32) * 0.03125).to_le_bytes()); }
        for i in 0..crate::policy::NSCAL { raw.extend_from_slice(&(((i as i32 - 20) as f32) * 0.0625).to_le_bytes()); }
        for i in 0..(27 * 6561) { raw.extend_from_slice(&(((i as i32 * 17) % 1000 - 500) as f32 / 2048.0).to_le_bytes()); }
        crate::policy::Policy::from_bytes(&raw).expect("TPOL3")
    };
    let pol_w = 100_000.0f32;
    let mut ref_list = MoveList::new();
    let mut new_list = MoveList::new();

    for n in 0..200 {
        let mut b = Board::start();
        for _ in 0..(n % 22) {
            b.legal_moves_dedup_into(&mut ref_list);
            if ref_list.is_empty() || b.game_over() {
                break;
            }
            let idx = (next_u64(&mut x) as usize) % ref_list.len();
            b = b.make(ref_list.move_at(idx));
        }
        if b.game_over() {
            continue;
        }
        let ply = (n % 16) as u32;
        b.legal_moves_dedup_into(&mut ref_list);
        if ref_list.is_empty() {
            continue;
        }
        let tt_mv = if n % 3 == 0 {
            0
        } else {
            crate::ttcodec::move_code(ref_list.move_at((next_u64(&mut x) as usize) % ref_list.len())) as u32
        };
        let k1 = kill_key(ref_list.move_at((next_u64(&mut x) as usize) % ref_list.len()));
        let k2 = kill_key(ref_list.move_at((next_u64(&mut x) as usize) % ref_list.len()));
        killers[ply as usize] = (k1, k2);

        for mode in [0u8, 1u8, 2u8] {
            let active_pol = match mode {
                1 => Some(pol),
                2 => Some(&pol3),
                _ => None,
            };
            let mut kc = crate::policy::KCache::new();
            let mut expected: Vec<(Move, i32)> = Vec::new();
            let opp = b.opp();
            let me = b.occ[b.turn as usize];
            let hist = &history[b.turn as usize];
            let mut tt_pos = None;
            for m in ref_list.iter() {
                if tt_mv != 0 && crate::ttcodec::move_code(m) as u32 == tt_mv {
                    tt_pos = Some(expected.len());
                    expected.push((m, ORD_TT));
                    continue;
                }
                let mut sc = (opp & RING1[m.to as usize]).count_ones() as i32 * ORD_CAPTURE_UNIT;
                if m.is_clone() {
                    sc += ORD_CLONE_BONUS;
                } else {
                    let conn = (me & RING1[m.from as usize]).count_ones() as i32;
                    sc -= ORD_JUMP_PEN + conn * ORD_JUMP_CONN;
                }
                let kk = kill_key(m);
                if kk == k1 || kk == k2 {
                    sc += ORD_KILLER;
                }
                let (hf, ht) = hist_key(m);
                sc += hist[hf][ht] / HIST_DIV;
                if let Some(p) = active_pol {
                    let add = (p.logit_k(&b, m, &mut kc) * pol_w) as i32;
                    sc = sc.saturating_add(add);
                }
                expected.push((m, sc));
            }

            // Check SKIP_TT = true (all non-TT moves in identical order with identical scores)
            match active_pol {
                Some(p) => gen_and_score_into::<true, true>(&b, &mut new_list, tt_mv, ply, &killers, &history, None, Some((p.head(&b), pol_w))),
                None => gen_and_score_into::<true, false>(&b, &mut new_list, tt_mv, ply, &killers, &history, None, None),
            }
            let expected_skip: Vec<(Move, i32)> = expected.iter().copied().enumerate().filter(|(i, _)| Some(*i) != tt_pos).map(|(_, v)| v).collect();
            let actual_skip: Vec<(Move, i32)> = (0..new_list.len()).map(|i| (new_list.move_at(i), new_list.score_at(i))).collect();
            assert_eq!(actual_skip, expected_skip, "SKIP_TT=true mismatch n={n} mode={mode}");

            // Check SKIP_TT = false (TT swapped to index 0)
            if mode == 0 {
                gen_and_score_into::<false, false>(&b, &mut new_list, tt_mv, ply, &killers, &history, None, None);
                let mut expected_noskip = expected.clone();
                if let Some(tp) = tt_pos {
                    if tp != 0 {
                        expected_noskip.swap(tp, 0);
                    }
                }
                let actual_noskip: Vec<(Move, i32)> = (0..new_list.len()).map(|i| (new_list.move_at(i), new_list.score_at(i))).collect();
                assert_eq!(actual_noskip, expected_noskip, "SKIP_TT=false mismatch n={n}");
            }
        }
    }
}

#[test]
fn pv_and_iters_are_readonly_and_node_identical() {
    let b = Board::start();
    let nn = crate::nnue::Nnue::bundled();
    let mut s1 = Searcher::with_tt_bits_unconfigured(16);
    s1.set_nnue(Some(&nn));
    let mut s2 = Searcher::with_tt_bits_unconfigured(16);
    s2.set_nnue(Some(&nn));

    let lim5 = SearchLimits { time: None, max_nodes: None, max_depth: 5 };
    let r1 = s1.search(&b, &lim5);
    assert_eq!(r1.iters.len(), 5);
    for w in r1.iters.windows(2) {
        assert!(w[0].depth < w[1].depth && w[0].nodes <= w[1].nodes);
    }
    let pv = s1.pv(&b, r1.best, 16);
    assert!(!pv.is_empty() && pv[0] == r1.best.unwrap());
    let mut cur = b;
    for &m in &pv {
        assert!(cur.legal_moves().contains(&m));
        cur = cur.make(m);
    }

    // Calling pv() must not perturb subsequent searches on the warm TT.
    let lim6 = SearchLimits { time: None, max_nodes: None, max_depth: 6 };
    let n1 = s1.search(&b, &lim6).nodes;
    let _r2 = s2.search(&b, &lim5);
    let n2 = s2.search(&b, &lim6).nodes;
    assert_eq!(n1, n2);
}
#[test]
fn refactor_bit_identical_to_origin_main() {
    let lim = no_time(5);
    let mut s = Searcher::with_tt_bits(16);
    for kb in &mut s.knobs {
        kb.v[K_ASP_W] = 0;
        kb.v[K_ROOT_PVS] = 0;
        kb.v[K_ROOT_POL] = 0;
        kb.v[K_ROOT_LMR] = 0;
        kb.v[K_ROOT_TT] = 0;
        kb.v[K_SE_D] = 0;
        kb.v[K_SLMR] = 0;
    }
    let b0 = Board::start();
    let r0 = s.search(&b0, &lim);
    let w0 = s.work_stats();

    s.reset_for_new_game();
    let rb = s.search_bz(&b0, &lim);
    let wb = s.work_stats();

    let mut mid = b0;
    let mut rng = 0xA7A0_5EED_1234_5678u64;
    for _ in 0..12 {
        let mvs = mid.legal_moves();
        if mvs.is_empty() {
            mid = mid.make_pass();
            continue;
        }
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        mid = mid.make(mvs.move_at((rng as usize) % mvs.len()));
    }
    s.reset_for_new_game();
    let rm = s.search(&mid, &lim);
    let wm = s.work_stats();

    let snap = |r: &SearchResult, w: WorkStats| {
        (
            r.nodes,
            r.score,
            r.best.map(|m| (m.from, m.to)),
            w.leaves,
            w.rfp_cuts,
            w.tt_cuts,
            w.big_evals,
            w.sn_bounds,
        )
    };
    assert_eq!(snap(&r0, w0), (2178, 34, Some((48, 40)), 554, 0, 83, 581, 1279));
    assert_eq!(snap(&rb, wb), (2178, 34, Some((48, 40)), 554, 0, 83, 581, 1279));
    assert_eq!(snap(&rm, wm), (1991, 36, Some((3, 5)), 686, 1, 74, 683, 1186));
}

#[test]
fn exp_search_knobs_default_zero_and_enabled_smoke() {
    let b = Board::start();
    let nn = crate::nnue::Nnue::bundled();
    let mut s_def = Searcher::with_tt_bits_unconfigured(16);
    s_def.set_nnue(Some(&nn));
    let lim = no_time(5);

    let r_c1 = s_def.search(&b, &lim);
    s_def.reset_for_new_game();
    let r_c2 = s_def.search(&b, &lim);
    assert_eq!((r_c1.nodes, r_c1.score, r_c1.best), (r_c2.nodes, r_c2.score, r_c2.best));

    s_def.reset_for_new_game();
    let r_b1 = s_def.search_bz(&b, &lim);
    s_def.reset_for_new_game();
    let r_b2 = s_def.search_bz(&b, &lim);
    assert_eq!((r_b1.nodes, r_b1.score, r_b1.best), (r_b2.nodes, r_b2.score, r_b2.best));

    let mut s_on = Searcher::with_tt_bits_unconfigured(16);
    s_on.set_nnue(Some(&nn));
    s_on.knobs = parse_knobs("imp_rfp=60,imp_lmr=8,lmr_hist=50,lmr_pv=1,cont_hist=4,asp_w=40,root_pvs=1").unwrap();
    let rc = s_on.search(&b, &lim);
    assert!(rc.best.is_some() && rc.depth == 5);
    s_on.reset_for_new_game();
    let rb = s_on.search_bz(&b, &lim);
    assert!(rb.best.is_some() && rb.depth == 5);

    // Regression: deep endgame searches reaching depth >= 34 must never index K_RFP out of bounds.
    let end40 = Board::from_ataxx_fen("xxxxxxx/xxxxxxx/xxxxxxx/xxxxxxx/xxxxxxx/xxxxxxx/oooo3 x 0 1").unwrap();
    s_on.reset_for_new_game();
    let re = s_on.search(&end40, &no_time(40));
    assert!(re.best.is_some());
}

#[test]
fn exp_search_fixes_v2_default_parity_and_smoke() {
    let b = Board::start();
    let mut s_def = Searcher::with_tt_bits(16);
    let mut s_exp = Searcher::with_tt_bits(16);
    for kb in &mut s_exp.knobs {
        kb.v[K_ROOT_POL] = 1;
        kb.v[K_ROOT_LMR] = 1;
        kb.v[K_ROOT_TT] = 1;
        kb.v[K_SE_D] = 7;
        kb.v[K_SE_M] = 2;
    }
    let lim5 = no_time(5);
    let rc1 = s_def.search(&b, &lim5);
    let rc2 = s_exp.search(&b, &lim5);
    assert_eq!((rc1.nodes, rc1.score, rc1.best), (rc2.nodes, rc2.score, rc2.best));
    s_def.reset_for_new_game();
    s_exp.reset_for_new_game();
    let rb1 = s_def.search_bz(&b, &lim5);
    let rb2 = s_exp.search_bz(&b, &lim5);
    assert_eq!((rb1.nodes, rb1.score, rb1.best), (rb2.nodes, rb2.score, rb2.best));

    let nn = crate::nnue::Nnue::bundled();
    let mut s_on = Searcher::with_tt_bits_unconfigured(16);
    s_on.set_nnue(Some(&nn));
    s_on.knobs = parse_knobs("root_pol=1,root_lmr=1,root_tt=1,se_d=5,se_m=2").unwrap();
    let rc = s_on.search(&b, &no_time(8));
    assert!(rc.best.is_some() && rc.depth == 8);
    s_on.reset_for_new_game();
    let rb = s_on.search_bz(&b, &no_time(8));
    assert!(rb.best.is_some() && rb.depth == 8);

    let end40 = Board::from_ataxx_fen("xxxxxxx/xxxxxxx/xxxxxxx/xxxxxxx/xxxxxxx/xxxxxxx/oooo3 x 0 1").unwrap();
    s_on.reset_for_new_game();
    let re = s_on.search_bz(&end40, &no_time(40));
    assert!(re.best.is_some());
}

#[test]
fn smart_lmr_default_parity_and_smoke() {
    let b = Board::start();
    let mut s_def = Searcher::with_tt_bits(16);
    let mut s_exp = Searcher::with_tt_bits(16);
    assert_eq!(
        parse_knobs("slmr=1,slmr_base=20,slmr_div=220,slmr_pol=20,slmr_hist=32,slmr_pv=64,slmr_imp=32,slmr_dis=16,slmr_dsoft=12,slmr_cap=0")
            .unwrap(),
        [KNOB_DEFAULT; KNOB_BUCKETS]
    );
    for kb in &mut s_exp.knobs {
        assert_eq!(kb.v[K_SLMR], 1);
        kb.v[K_SLMR] = 1;
        kb.v[K_SLMR_BASE] = 20;
        kb.v[K_SLMR_DIV] = 220;
        kb.v[K_SLMR_POL] = 20;
        kb.v[K_SLMR_HIST] = 32;
        kb.v[K_SLMR_PV] = 64;
        kb.v[K_SLMR_IMP] = 32;
        kb.v[K_SLMR_DIS] = 16;
        kb.v[K_SLMR_DSOFT] = 12;
        kb.v[K_SLMR_CAP] = 0;
    }

    let lim5 = no_time(5);
    let rc1 = s_def.search(&b, &lim5);
    let rc2 = s_exp.search(&b, &lim5);
    assert_eq!((rc1.nodes, rc1.score, rc1.best), (rc2.nodes, rc2.score, rc2.best));
    s_def.reset_for_new_game();
    s_exp.reset_for_new_game();
    let rb1 = s_def.search_bz(&b, &lim5);
    let rb2 = s_exp.search_bz(&b, &lim5);
    assert_eq!((rb1.nodes, rb1.score, rb1.best), (rb2.nodes, rb2.score, rb2.best));

    // Monotonicity checks on smart_reduction + depth softening & relative cap.
    let base_p = super::lmr::SmartLmrParams {
        mode: 1,
        base: 16,
        div: 240,
        half: 47,
        pol: 28,
        hist: 64,
        pv: 64,
        imp: 32,
        dis: 24,
        dsoft: 0,
        cap: 0,
    };
    let r_low_gap = super::lmr::smart_reduction(base_p, 8, 6, 0, 0, false, false, 100, false);
    let r_hi_gap = super::lmr::smart_reduction(base_p, 8, 6, 192, 0, false, false, 100, false);
    assert!(r_hi_gap >= r_low_gap, "higher policy gap should reduce >= low gap");
    let r_pos_h = super::lmr::smart_reduction(base_p, 8, 6, 64, 8192, false, false, 100, false);
    let r_neg_h = super::lmr::smart_reduction(base_p, 8, 6, 64, -8192, false, false, 100, false);
    assert!(r_pos_h <= r_neg_h, "good history should reduce <= bad history");
    let r_pv = super::lmr::smart_reduction(base_p, 8, 6, 64, 0, true, false, 100, false);
    let r_npv = super::lmr::smart_reduction(base_p, 8, 6, 64, 0, false, false, 100, false);
    assert!(r_pv <= r_npv);
    let r_kill = super::lmr::smart_reduction(base_p, 8, 6, 64, 0, false, false, 100, true);
    assert!(r_kill <= r_npv);

    let dsoft_p = super::lmr::SmartLmrParams { dsoft: 24, ..base_p };
    assert_eq!(
        super::lmr::smart_reduction(dsoft_p, 9, 12, 128, 0, false, true, 0, false),
        super::lmr::smart_reduction(base_p, 9, 12, 128, 0, false, true, 0, false),
        "dsoft must be exact at depth <= 9"
    );
    assert!(
        super::lmr::smart_reduction(dsoft_p, 16, 20, 128, 0, false, true, 0, false)
            <= super::lmr::smart_reduction(base_p, 16, 20, 128, 0, false, true, 0, false),
        "dsoft must reduce <= base_p at depth >= 14"
    );
    let cap_p = super::lmr::SmartLmrParams { cap: 34, ..base_p };
    assert!(super::lmr::smart_reduction(cap_p, 14, 30, 256, 0, false, true, 0, false) <= (14 * 34) / 100);
    assert!(super::lmr::smart_reduction(cap_p, 28, 30, 256, 0, false, true, 0, false) <= (28 * 34) / 100);

    let sat_p = super::lmr::SmartLmrParams { hist: 48, ..base_p };
    let r_zero_h = super::lmr::smart_reduction(sat_p, 12, 12, 128, 0, false, false, 0, false);
    let r_max_h = super::lmr::smart_reduction(
        sat_p,
        12,
        12,
        128,
        super::lmr::STAT_HIST_MAX as i16,
        false,
        false,
        0,
        false,
    );
    assert!(r_zero_h - r_max_h <= 2, "saturated stat_hist must reduce LMR by <= 2 plies");

    let nn = crate::nnue::Nnue::bundled();
    let mut s_on = Searcher::with_tt_bits_unconfigured(16);
    s_on.set_nnue(Some(&nn));
    let lim8 = no_time(8);
    let end40 = Board::from_ataxx_fen("xxxxxxx/xxxxxxx/xxxxxxx/xxxxxxx/xxxxxxx/xxxxxxx/oooo3 x 0 1").unwrap();
    for spec in [
        "slmr=1,slmr_base=24,slmr_div=220,slmr_pv=64,slmr_imp=32",
        "slmr=1,slmr_base=16,slmr_div=240,slmr_pol=28,slmr_hist=64,slmr_pv=64,slmr_imp=32,slmr_dis=24",
        "slmr=1,slmr_base=28,slmr_div=190,slmr_pol=36,slmr_hist=80,slmr_pv=64,slmr_imp=48,slmr_dis=24,slmr_dsoft=20,slmr_cap=35",
        "slmr=2,slmr_base=0,slmr_pol=28,slmr_hist=64,slmr_pv=64,slmr_imp=32,slmr_dis=24",
    ] {
        s_on.knobs = parse_knobs(spec).unwrap();
        s_on.reset_for_new_game();
        let rc = s_on.search(&b, &lim8);
        assert!(rc.best.is_some() && rc.depth == 8 && b.legal_moves().contains(&rc.best.unwrap()), "classic failed on {spec}");
        s_on.reset_for_new_game();
        let rb = s_on.search_bz(&b, &lim8);
        assert!(rb.best.is_some() && rb.depth == 8 && b.legal_moves().contains(&rb.best.unwrap()), "bz failed on {spec}");
        s_on.reset_for_new_game();
        let re = s_on.search_bz(&end40, &no_time(40));
        assert!(re.best.is_some(), "end40 bz failed on {spec}");
    }
}

#[test]
fn classic_tiebreak_requires_non_bz_and_verified_winning_terminal() {
    // 1. Winning stuck-opponent board in classic (!BZ): must pick a clone whose child
    // is a verified winning terminal matching best_score (`+MATE - 1`).
    let win_s = "oxx....\nxxx....\nxxx....\n.......\n.......\n.......\n......x b";
    let bw = Board::from_str(win_s).unwrap();
    let mut se = Searcher::with_tt_bits(16);
    let rw = se.search(&bw, &no_time(1));
    let mw = rw.best.expect("classic win best");
    assert!(rw.score >= MATE - 2000 && mw.is_clone(), "expected winning clone, score={} mv={mw:?}", rw.score);
    let chw = bw.make(mw);
    let (over, hm0, hm1) = chw.bz_status();
    assert!(
        over
            && Searcher::classic_terminal_exact(&chw, hm0, hm1)
            && -Searcher::classic_terminal_score(&chw, hm0, hm1, 1) == rw.score
    );

    // 2. Losing 1-empty board in classic (!BZ): best_score <= -MATE_BOUND
    // must NOT trigger the winning-clone tiebreak (regression guard for 56fc3e0).
    let lose_s = "ooooooo\nooooooo\nooooooo\nooooooo\nooooooo\nxoooooo\n.xooooo b";
    let bl = Board::from_str(lose_s).unwrap();
    assert_eq!(bl.empty().count_ones(), 1);
    assert!(bl.has_moves(0));
    se.reset_for_new_game();
    let rl = se.search(&bl, &no_time(1));
    assert!(rl.score <= -(MATE - 2000), "expected losing terminal score, got {}", rl.score);
    assert!(bl.legal_moves().contains(&rl.best.unwrap()));

    // 3. Under BZ == true, stuck-opponent root is an instant terminal (best == None).
    se.reset_for_new_game();
    let rz = se.search_bz(&bw, &no_time(1));
    assert!(bw.bz_over() && rz.best.is_none(), "expected instant BZ root terminal, got {:?}", rz.best);
    assert!(rz.score >= MATE - 2000, "expected BZ win score, got {}", rz.score);
}

#[test]
fn classic_mobile_to_move_with_stuck_opponent_plays_winning_move() {
    // White boxed into a1 (no legal moves), black mobile to move. In CLASSIC rules the
    // game is NOT over: black must search its legal moves and play a winning clone-fill
    // move (jumping a stone next to white would vacate a square and un-stick white).
    let s = "oxx....
xxx....
xxx....
.......
.......
.......
......x b";
    let b = Board::from_str(s).unwrap();
    assert!(b.has_moves(0) && !b.has_moves(1) && !b.game_over());
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search(&b, &no_time(2));
    assert!(r.nodes > 0, "classic root with legal moves must search");
    let mv = r.best.expect("classic root must play a move, not return terminal");
    assert!(mv.is_clone(), "best must be a clone-fill winning move, got {:?} score {}", mv, r.score);
    assert!(r.score >= MATE - 2000, "winning score expected, got {}", r.score);
    se.reset_for_new_game();
    let rb = se.search_bz(&b, &no_time(2));
    assert_eq!(rb.nodes, 0);
    assert_eq!(rb.score, MATE);
    assert!(rb.best.is_none());
}

#[test]
fn classic_stuck_side_to_move_passes_into_fill_loss() {
    let board = ".......
.......
.......
.......
.ooooo.
.ooooo.
.ooxoo. b";
    let b = Board::from_str(board).unwrap();
    assert!(!b.has_moves(0) && b.has_moves(1) && !b.game_over());
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search(&b, &no_time(4));
    assert!(r.best.is_none(), "stuck side has no move and passes");
    assert!(r.score < 0 && r.score <= -MATE + 2000, "stuck side loses by fill oracle, score {}", r.score);
    se.reset_for_new_game();
    let rb = se.search_bz(&b, &no_time(4));
    assert!(rb.best.is_none() && rb.score < 0);
}

#[test]
fn classic_semiterminal_mate_distance_counts_remaining_fill_plies() {
    // White stuck rows0-1; black mobile rows2-3; rows4-6 empty (21 empties).
    // Mobile black is strictly ahead by fill-all (35 vs 14). At root (depth 1) a
    // clone-fill move leaves white stuck with 20 empties: at that semi-terminal
    // child (white to move, so mobile is not to move) 2*20 = 40 formality plies
    // remain, plus root ply 1 -> root score MATE - 41 (no eval/network run).
    let s = "ooooooo
ooooooo
xxxxxxx
xxxxxxx
.......
.......
....... b";
    let b = Board::from_str(s).unwrap();
    assert!(b.has_moves(0) && !b.has_moves(1) && !b.game_over());
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search(&b, &no_time(1));
    let mv = r.best.expect("classic root plays a winning move");
    assert!(mv.is_clone(), "winning move must clone-fill, got {:?}", mv);
    assert_eq!(r.score, MATE - 41, "mate distance must include remaining fill plies");
    se.reset_for_new_game();
    let rb = se.search_bz(&b, &no_time(1));
    assert_eq!(rb.nodes, 0);
    assert_eq!(rb.score, MATE);
    assert!(rb.best.is_none());
}

#[test]
fn classic_losing_mobile_side_is_not_an_instant_oracle_loss() {
    // White stuck with 28 stones (rows 0-3); black has 14 stones (rows 4-5) and
    // row 6 is empty. Fill oracle puts black behind (21 vs 28), but in CLASSIC
    // rules black is mobile to move and can jump row4/5 -> row6, vacating a
    // square adjacent to white and un-sticking white. Search must NOT declare an
    // immediate terminal loss at root.
    let s = "ooooooo
ooooooo
ooooooo
ooooooo
xxxxxxx
xxxxxxx
....... b";
    let b = Board::from_str(s).unwrap();
    assert!(b.has_moves(0) && !b.has_moves(1) && !b.game_over());
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search(&b, &no_time(2));
    assert!(r.nodes > 0, "classic losing mobile side must search for an escape");
    assert!(r.best.is_some(), "classic mobile side must play a move");
    assert!(r.score > -MATE + 1000, "must not return immediate terminal oracle loss, score {}", r.score);
    se.reset_for_new_game();
    let rb = se.search_bz(&b, &no_time(2));
    assert_eq!(rb.nodes, 0);
    assert!(rb.score <= -MATE + 2000, "BZ judge: black mobile absorbs empties and loses, score {}", rb.score);
    assert!(rb.best.is_none());
}

#[test]
fn classic_root_true_game_over_is_terminal() {
    // Full board: classic game_over is real terminal -> score, no move, 0 nodes.
    let rows: Vec<String> = (0..7)
        .map(|r| (0..7).map(|f| if (r + f) % 2 == 0 { 'x' } else { 'o' }).collect())
        .collect();
    let s = rows.join("\n") + " b";
    let b = Board::from_str(&s).unwrap();
    assert!(b.game_over());
    let mut se = Searcher::with_tt_bits(16);
    let r = se.search(&b, &no_time(4));
    assert_eq!(r.nodes, 0);
    assert_eq!(r.score, MATE, "black up 25-24 on full board");
    assert!(r.best.is_none());
}
