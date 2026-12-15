# Legacy slop marked during the CodinGame squeeze (exp/codingame-squeezed)

Places in the real engine that are dead weight on the production search path,
found while stripping the single-file extract. Marked for later cleanup —
nothing here is removed from the engine itself yet (only from the extract).
Evidence: call-site greps in `crates/` (2026-12-15) plus the squeeze deletions
in `codingame/gen_squeezed.py` (`DELETE_FNS`).

## board.rs
- `perft_bb` + `count_pairs` — only CLI `perft` command and board tests call them.
- `from_ataxx_fen` / `to_ataxx_fen` / `from_str` / `pretty` / `mirror` /
  `uai_position_with_moves` — CLI/FEN display and tests only; production path
  uses `Board::from_occ` + `parse_uai_move`.
- `legal_moves` / `legal_moves_into` / `legal_moves_dedup_into` — three movegen
  APIs; production search generates via `order::gen_and_score_into` directly.
  `legal_moves` survives only for root PV reconstruction (`search/root.rs::pv`).
- `make_via_lut` / `infect_via_lut` — alternate LUT make path; `Board::make`
  uses direct RING1 capture. LUT variant is bench-only.
- `extract8_pext` — pat3/PEXT path, only used by nnfeat feature extraction.
- `botzone_start` — only `titanium-ffi` (Botzone entry) uses it.
- `block2_index` — only `tuple.rs` (tuple eval) uses it.
- Large test-only fns in the same file (`perft_suite_matches_libataxx`,
  `bz_status_matches_reference`, `incremental_hash_matches_scratch`, …) inflate
  the file but are `#[cfg(test)]`-stripped in the extract.

## search/knobs.rs
- `parse_knobs` / `parse_knobs_on` / `set_knobs` / `knob_list` — CLI `--tune`
  parsing only; production uses `bundled_knobs()` defaults.
  `bundled_knobs()` also parses `data/nnue/knobs_main.txt` at runtime via
  `include_str!` — a data file coupling into the search crate.
- `KNOB_RANGE` validation table + `KNOB_TABLE` statics — only used by the
  parser path above.
- Knob defaults in code vs `knobs_main.txt` tuned table vs the 17×16 SPSA
  table (`data/nnue/knobs_main.txt` is only the global override subset):
  three sources of truth for the same constants.

## search/tt.rs + ttcodec.rs
- TT entry format is coupled to the labeling serialization codec
  (`crate::ttcodec::{enc_score, dec_score, code_of_u32, move_code,
  decode_move, jump_code, PASS_CODE}`) — search TT layout serves dataset
  TT dumps, not just search.
- `set_ecache_bits` — CLI tuning only.
- `pack_eval_dis`/`unpack_eval_dis` — disagreement-head packing in the eval
  cache; dead when no disagreement head is configured.

## search/mod.rs + negamax.rs + root.rs
- `Searcher::for_labeling` entrypoint and label-harvest wiring (root score /
  PV harvesting for datasets) compiled into the production searcher.
- `owned_policy: policy::open_configured()` runs on every `Searcher`
  construction (env/file probing) even when the policy head is unused.
- `small_net()` loads the builtin SmallNet via OnceLock on the futility path
  regardless of whether the futility pre-filter is enabled per-position.
- `WorkStats` counters (`work_add` closures throughout negamax) — telemetry
  tax in the hot loop; `breakdown()` formatting is CLI-only.
- BZ machinery (`bz_ply`, `bz_snaps`, `bz_banned`, `placement_snap`,
  `collect_bz_bans_cold`, circular-move bans) is compiled into the classic
  (`BZ=false`) search as dead branches that still cost source size and
  per-node branches in a few spots.
- `best_sink` / `ext_stop` / `time_src` external hooks (FFI/CLI embedding)
  checked in the hot path.
- `search/root.rs::pv` PV reconstruction via TT probes — display only.
- `search/eval.rs` hand eval + tuple fallback — production uses NNUE
  (`eval_with_dis`); hand path survives as the `--nnue none` escape hatch
  and the v2 skip-feature input.

## nnfeat.rs (whole file)
- 40 KB of labeling feature zoo (`features`, `features_ref`, `g1_avx2`,
  `g5_block`, …). Production search uses only `victim_planes` (in eval
  multicapture penalty). Everything else serves datagen/labeling.

## Cleanup candidates (later, on main — not now)
1. Split labeling-only code (nnfeat features, ttcodec, for_labeling, perft)
   behind a `labeling` feature or separate crate so production search builds
   without it.
2. Remove the second movegen/make APIs (`legal_moves*`, `make_via_lut`) once
   CLI/lab callers are migrated to `gen_and_score_into`/`make`.
3. Make knob defaults single-sourced (code defaults XOR knobs_main.txt, not both).
4. Gate WorkStats counters and BZ tracking behind their actual consumers.
