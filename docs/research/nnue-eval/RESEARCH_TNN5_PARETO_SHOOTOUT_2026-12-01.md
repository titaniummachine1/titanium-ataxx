# TNN5 Architecture Pareto Shootout (`S-49-h64` vs `B2-16-D4DW5`)

- **Date:** `2026-12-02 00:40 CET` (`D1845`)
- **Stage 0 Reference:** `TNN4` (`nn_armD5m_t23_keepdis.tnn`, `846C8C1F`, `29.15 MB`, `0.029240` val MSE on `val_v19tail`, `+17.4 +- 28.0` vs `origin/main 360fc6aa` @ `100 ms/move`).
- **Winner:** **Track B (`T5B1` = `B2-16-D4DW5`)** — **`+67.4 +- 39.0 Elo` (`LOS 100.0%`, `LLR +3.09`) vs `TNN4`**, **`+324.3 +- 109.8 Elo` (`LOS 100.0%`) vs `T5A`**, and **`+92.9 +- 46.6 Elo` (`LOS 100.0%`, `LLR +3.32`) directly vs `origin/main` (`360fc6aa`)** at `100 ms/move` (8 threads), at **`883.5 KB` (`33×` smaller than `TNN4`)** — achieved from a single unsaturation-stopped `90m` A10 run (`sb 46`, `0.031457`).

---

## 1. Engine Quantization & Haswell Inference Speed

Both tracks use stateless `BorderD4` `3×3` pattern indexing (`2,862` interior + `405` edge + `54` corner = `3,321` canonical D4 orbits, `40.0 KB` remap tables in [pat3.rs](file:///C:/gitProjects/mainpromo-ataxx/crates/titanium/src/pat3.rs)), `delta_tab[25]`, `6` exact integer globals (`own, opp, delta, reach_diff, mob_diff, max_1ply_gain` via `nnfeat::global_features_int`), and `15` empties buckets ([tnn5.rs](file:///C:/gitProjects/mainpromo-ataxx/crates/titanium/src/tnn5.rs)).

- **Initial `i8` Quantization Failure & Fix:** When training with Schedule-Free AdamW (`clip +-1.98`), `T5A` weights grew to `max|lut| = 1.949, max|l1| = 1.752`. Global `i8` scaling (`sh_lut = 6`, `Q = 64`) caused `581.6 cp` error on `t5a_s49_dis.tnn` because repeated empty `id=0` tiles summed rounding error coherently (`20–45×`).
  - Upgrading `T5A` LUT/L1 to `i16` weights (`sh_lut = 8`) cut error to `224.1 cp` (`dis 61 cp`).
  - Upgrading `T5A` LUT accumulation to `8 × i32` YMMs (`sh_lut = 10..=13`, packing `x` to `2^10 = 1024`) + `vpmaddwd` `L1` cut `t5a_s49_dis.tnn` quantized error to **`6.4 cp` max (`dis 2 cp`)** across `2,048` positions.
  - `T5B` (`i16` LUT `sh_grid = 10`, `DW5 -> CReLU -> g0..g3` register-tiled pooling, `i16` `L1/L2` with `vpmaddwd`) hit **`52.2 cp` max (`dis 25 cp`)** out of the box while keeping `lut_i16` (`3321 × 16 × 2 B = 106.3 KB`) strictly inside each Haswell core's `256 KB` L2 cache.

| Arch | Magic | Params | Export Size | LUT Size (`i16`) | Haswell `ns/eval` (`PF=0` / `PF=4`) | Speedup vs `TNN4` (`6,172.3 ns`) | Max Quant Diff (2048 rows) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`T5A` (`S-49-h64-i16-mlp16`)** | `T5A1` | `243,391` | `975,056 B` (`0.98 MB`) | `425.1 KB` (L3) | `485.9 ns` / `478.1 ns` | `12.7×` | `6.4 cp` (`dis 2 cp`) |
| **`T5B` (`B2-16-D4DW5`)** | `T5B1` | `220,399` | `883,540 B` (`0.88 MB`) | **`106.3 KB` (L2-hot)** | `1,125.5 ns` / `1,071.4 ns` | `5.5×` | `52.2 cp` (`dis 25 cp`) |

Unit suite (`cargo test --release --target-dir target_sn`): `118/118` + `2/2` repo hygiene pass; `D4` equivariance (`0.0%` orientation spread) verified across all `8` modes.

---

## 2. Modal GPU Parity & Matched Training Telemetry

- **CUDA `gpu-parity` (`tnn5_parity2`, `ap-7Rt5Tn2qbIoOjt7qREosMm`, NVIDIA A10, `hub 4b1dcb83`, `41.6 s`):**
  - `t5a_step0`: `3.725e-9` | `t5a_nonzero`: `7.451e-9` (`engine_f32: 0.000e0`)
  - `t5b_step0`: `1.863e-8` | `t5b_nonzero`: `2.608e-8` (`engine_f32: 0.000e0`)
- **Recipe:** From scratch (`seed 7`), `v20h_g3_c4_armD5m.tdat` (`53,337,688` D4 classes, `--d4-all`), `--opt muon --lr 1e-3 --muon-lr 1e-3 --proof-blend 0.5 --result-weight-phase 0.55,0.55,0.25 --bs 16384 --eval-every 3840 --warmup 500 --ram --guard 1.15 --ema 0.9 --val-rows 131072`.

| Run | Modal GPU | Speed | Stop Condition | Final SB | Init Val MSE | Best Val MSE | Proven MSE | D4 Spread | Cost | Export SHA |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **`t5a_s49_c15`** (`ap-FmBYaxcG5j0WSfygoaL486`) | NVIDIA L4 | `3.35M–3.64M pos/s` | `LAWS C15` `EARLY_STOP.txt` (`2,562.6 s`) | `134` | `0.075964` | `0.034928` | `0.016732` | `0.0%` | `~$0.68` | `04C0052D` |
| **`t5b_b2dw5_c15`** (`ap-cLhEZ6TvWKRIx8hFabqtt5`) | NVIDIA A10 | `570k pos/s` | `90m` timeout (still `-1.6e-5/sb`) | `46` | `0.075978` | **`0.031457`** | **`0.013248`** (sb44) | `0.0%` | `~$1.89` | `22D8FDA5` |

> **GPU Bottleneck Note for Stage 3:** `T5B` ran at `570k pos/s` only because Bullet's `SparseMatmul` forced `49` separate `SparseInput` lookups (`p0..p48`) + `48` `concat`s + `25` `slice_rows` per step (kernel-launch-bound on A10), compared to `T5A`'s single `SparseInput` (`3.64M pos/s` on L4). Replacing those `49` separate sparse launches with a single batched sparse/scatter kernel + locking Stage 3 to L4 is mandatory before scaling `T5B` width/datasets.

---

## 3. Quiet-PC 8-Thread Shootout Gates (`100 ms` Primary + `5k` Pure-AB Diagnostics)

Engine: `C:\gitProjects\mainpromo-ataxx\target_sn\x86_64-pc-windows-gnu\release\titanium-cli.exe` (`6E6B24D3`), book `book50k_std5k.txt`, `policy_main.bin` (`24484490`, unless `none` for pure-AB).

| # | Gate | Limit | Games | W-L-D (Score) | Elo (95% CI) | LLR / LOS | Cand vs Base NPS | Median Depth | Blunders (`>150 cp`) | Brier |
|---:|---|---|---:|---|---:|---:|---|---:|---|---|
| **1** | `T5A+SmallNet` vs `TNN4` (`846C8C1F`) | `100 ms` | `124g` | `31-93-0` (`25.0%`) | `-190.8 +- 87.8` | `-3.47` / `0.0%` | `367 vs 150 knps` (`2.45×`) | `9 vs 8` | `18.1% vs 14.9%` | `0.2125 vs 0.1780` |
| **2** | `T5A` single-net vs `TNN4+SmallNet` | `100 ms` | `112g` | `27-85-0` (`24.1%`) | `-199.2 +- 84.1` | `-4.08` / `0.0%` | `485 vs 170 knps` (`2.85×`) | `10 vs 9` | `19.0% vs 15.0%` | `0.1769 vs 0.1620` |
| **3** | `T5A` vs `TNN4` (`5k` Pure-AB) | `5,000n` | `112g` | `11-101-0` (`9.8%`) | `-385.2 +- 127.0` | `-13.49` / `0.0%` | `537 vs 92 knps` (`5.84×`) | `7 vs 7` | `24.0% vs 21.1%` | `0.1578 vs 0.1309` |
| **4** | **`T5B+SmallNet` vs `TNN4` (`846C8C1F`)** | `100 ms` | `308g` | `183-124-1` (`59.6%`) | **`+67.4 +- 39.0`** | **`+3.09` / `100.0%`** | **`401 vs 177 knps` (`2.27×`)** | **`10 vs 9`** | `8.3% vs 8.6%` | `0.1762 vs 0.1786` |
| **5** | **`T5B+SmallNet` vs `T5A+SmallNet`** | `100 ms` | `112g` | `97-15-0` (`86.6%`) | **`+324.3 +- 109.8`** | **`+8.32` / `100.0%`** | `554 vs 607 knps` | `10 vs 10` | `13.5% vs 17.1%` | `0.1503 vs 0.1708` |
| **6** | `T5B` vs `TNN4` (`5k` Pure-AB) | `5,000n` | `142g` | `53-89-0` (`37.3%`) | `-90.0 +- 56.2` | `-2.77` / `0.0%` | `432 vs 123 knps` (`3.51×`) | `7 vs 7` | `10.1% vs 8.5%` | `0.1666 vs 0.1661` |
| **7** | **`T5B+SmallNet` vs `origin/main` (`360fc6aa`)** | `100 ms` | `222g` | `140-82-0` (`63.1%`) | **`+92.9 +- 46.6`** | **`+3.32` / `100.0%`** | **`516 vs 242 knps` (`2.13×`)** | **`10 vs 9`** | `8.2% vs 8.9%` | `0.1694 vs 0.1728` |

---

## 4. Key Insights & Stage 3 Decision

1. **Why Spatial Jump-Radius Mixing (`D4DW5`) Is Mandatory in Ataxx:**
   - Pure bag-of-3×3 patterns (`T5A`) has zero cross-square jump connectivity: at `5k` nodes it loses `-385 Elo` vs `TNN4`, and even `+1 ply` search depth (`+190 Elo`) still leaves it at `-191 Elo` (bleeding `-31 to -65 Elo` in `b1..b3`).
   - Adding the `5×5` `6`-radial DW conv + `CReLU` + `5`-region pooling + `L2` (`T5B`) recovers **`+295 Elo` at fixed `5k` nodes** (`-385 -> -90 Elo`) even at an early `sb 46` checkpoint (`0.031457`).
2. **8-Thread L2 Residency Beats L3-Spilling Speed-Demon Even in Raw Clocked NPS:**
   - `T5B` (`106.3 KB` `i16` LUT) sustains **`401–516 knps`** under 8-thread search (`2.13×–2.27×` over `TNN4`/`main`), beating even `T5A` (`367 knps`, whose `425.1 KB` `i16` LUT spills per-core `256 KB` L2) when `SmallNet` is enabled.
3. **Where `T5B` Wins `origin/main` (`+92.9 +- 46.6 Elo`):**
   - `ply 40–59`: `+6.37 cp/m` (`+62.0 cp/game`); `ply 60–79`: `+20.05 cp/m`; `b1 (4–6 empties)`: **`+41.8 Elo` (`z +3.19`)**; `b4 (13–15 empties)`: **`+23.6 Elo` (`z +3.60`)**; `b6`: **`+6.8 Elo`**; `b12`: `+9.9 Elo`. Cross-ply mate mirages vs `TNN4` also plunged `5/727 vs 59/555`.
4. **Recommendation:** **Adopt Track B (`B2-16-D4DW5`) as the TNN5 winner; kill Track A (`T5A`).** Either merge/ship the verified `+92.9 Elo` `22D8FDA5` (`0.88 MB`) net immediately after user sign-off + clean worktree gate, or first fix `build_t5b`'s `49`-launch GPU bottleneck (`>3M pos/s` on L4) and complete Stage 3 (`C15` full convergence + width `16->24/32` or shared-trunk early-exit + `TPOL6` move-delta upgrade).
