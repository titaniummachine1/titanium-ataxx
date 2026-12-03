# ti-core / ti-cli / ti-mcp v2 implementation spec (D2000 + D2001 + D2002)

Status: SPEC ONLY — no code. Frozen: `src/armlabel.rs` (k=180, D1986), engine
(`crates/titanium/*`). Relabel job PID 12676 runs from
`hub-tsn4/target/x86_64-pc-windows-gnu/release/ti.exe` — that path is
WRITE-LOCKED while it runs (verified 2026-12-03: exclusive open fails).
RULE 0: never `cargo build --release` over a live worker. Phase 0 builds go to a
versioned filename (`ti-next.exe`) or a separate `CARGO_TARGET_DIR`; promote by
rename only when no worker holds the file. Check with `ti runs active` first.

## 1. Target layout (single crate first, workspace split later)

Phase 0/1 stay in ONE crate (`titanium-hub` binary) to avoid disrupting the active
relabel watch. New modules only; no existing behavior changes except the listed
surgical items:

- `src/ticore.rs` (NEW): all types below + pure helpers. Zero `println!`/`eprint!`
  (return `Result<_, SpecError>`; a tiny `Note` enum for warnings).
- `src/main.rs`: replace manual dispatch with clap derive (Fix A).
- Per-command CLI arg structs live next to each `run_*` (clap derive, Fix B).
- `src/mcp.rs` (NEW, Phase 2): stdio JSON-RPC dispatcher onto ticore structs.
- `src/winjob.rs` (NEW): Windows spawn/lock/drop-guard helpers (Fix I).

## 2. CLI skeleton (Fix A: clap v4 compiles, --help can never launch work)

```rust
#[derive(Parser)] struct Cli {
    #[command(subcommand)] command: Command,
    #[arg(long, global = true)] json: bool,   // typed response struct on stdout
}
#[derive(Subcommand)] enum Command {
    Sprt(SprtArgs), Gen(GenArgs), Ltc(LtcArgs), Data(DataArgs),
    Botzone(BotzoneArgs), Probe(ProbeArgs),
    Status { job_id: JobId }, Stop { job_id: JobId, force: bool },
    History(HistoryArgs), Mcp,
    #[command(hide = true)] Worker { job_id: JobId },  // re-exec child, Fix I
}
```

`--help`/`-h` and unknown flags are intercepted by clap GLOBALLY (exit 0 / exit 2)
before any dispatch. Never hand-match `args[0]` again. `ti mcp` subcommand starts
the stdio server (no daemon, no ports).

## 3. BinaryRef without flatten collisions (Fix B)

Never `#[command(flatten)]` two `BinaryRef`s (duplicate `--path/--net/--policy`;
colon-delimited strings break on Windows `C:\` paths). CLI takes distinct flags
and converts:

```rust
struct BinaryRef { path: PathBuf, net: Option<PathBuf>, policy: Option<PathBuf>,
                   protocol: EngineProtocol }   // Fix: Protocol, Fix G
enum EngineProtocol { Uai, Botzone, Raw }        // default Uai; --candidate-protocol
```

CLI: `--candidate EXE --candidate-net F --candidate-policy F --candidate-protocol botzone`
(+ symmetric `--baseline-*`). ti-core/MCP take `BinaryRef` directly. Preflight
handshake dispatches through a per-protocol adapter (Fix G); Fish/PyJataxx/Botzone
bots never receive `uai`.

## 4. ConfigHash = SemanticSpec only (Fix D)

```rust
struct SemanticSpec {
    inputs: BTreeMap<String, String>, // name -> sha256Hex(CONTENT) of read-only inputs
                                      // (binaries, nets, policies, books, targets, teacher)
    seed: u64,
    time_ms: Option<u64>, nodes: Option<u64>,
    elo0_bits: u32, elo1_bits: u32,   // floats via to_bits() — serde_json has no canonical floats
    pentanomial: bool,
}
struct RuntimeOpts {
    out_stem: PathBuf, threads: u8, max_ram_mb: u64,
    target_games: u64, extend_games: u64, shard_rows: u64, chunk_rows: u64,
    resume: Option<JobId>, dry_run: bool,
}
fn config_hash(spec: &SemanticSpec) -> [u8; 32] // sha256(canonical JSON; structs hold
    // ZERO HashMaps (BTreeMap only) and ZERO raw f32/f64 (to_bits or scaled i64)
```

Renaming outputs, changing threads/RAM, extending game counts, or dry-running
never invalidates checkpoints. Hash CONTENT fingerprints, not path strings, so
moving directories doesn't break resume.

## 5. JobManifest / JobStatus / STOP (Fix F + D2001 trap 6)

```rust
struct JobManifest {
    job_id: JobId, command: String, config: serde_json::Value,   // canonical typed config
    config_hash: ConfigHash, artifacts: BTreeMap<String, String>, // resolved artifact hashes
        // (replaces hardcoded binary_sha256/engine_sha256: fits sprt×2-binaries AND data×0)
    seed: u64, committed_games: u64, committed_rows: u64,        // resume offsets, Fix E
    created_at: String,
}
enum JobState { Queued, Running, Stopping, Stopped, Done, Failed } // Stopped = clean user stop, resumable
struct JobStatus { state: JobState, done: u64, total: Option<u64>, eta_s: Option<f64>,
                   rss_mb: u64, rate: Option<f64>, metrics: serde_json::Value }
```

Every job lives in `.ti-jobs/<job_id>/` with atomically-written `manifest.json`
(tmp + rename, BEFORE spawn so `ti status` never races NotFound), `status.json`
(refreshed 1–2s), append-only `events.jsonl`, and unified `STOP` sentinel.
`ti stop <id>` drops STOP (+ `force: true` = hard kill after graceful timeout).
On explicit start/resume, DELETE any stale STOP file before spawning, and clear it
once the worker acks Stopping→Stopped (else resume exits after 1 game).

## 6. Deterministic multi-thread gen (Fix E)

- `seed: Option<u64>` on GenConfig AND SprtConfig (per-pair pentanomial seeds).
  `None` ⇒ generate + persist into `manifest.json` (never silent).
- Per-game seed: `splitmix64(seed.wrapping_add(game_idx.wrapping_mul(0x9E3779B97F4A7C15)))`
  with the FULL 3-step Stafford Mix13 finalizer (`^` alone is weak mixing).
- Commit via bounded reorder window keyed by `game_idx`: cap in-flight to
  `threads * 4` (pause claiming when `claimed - committed >= cap`) so one 200-ply
  slog can't balloon RAM past `max_ram_mb`.
- Resume starts at `manifest.committed_games` (N), never 0 (no duplicated 0..N).

## 7. Fingerprints, locks, preflight children (Fixes H, I, D2001 traps)

- `input_fingerprint`: read-only inputs ONLY (book, targets, teacher, binaries —
  never growing outputs/resume stems); NO mtime. Whole file if `<= 256 KiB`,
  else `take(65536)` at offsets 0, `len/2`, `len-65536` (no `read_exact` → no
  UnexpectedEof on small files).
- `runs.jsonl`: writers open `.read(true).write(true).create(true)` (gives
  `FILE_SHARE_READ|WRITE`), `file.lock()`, `seek(End(0))`, write line, flush,
  unlock. Readers open `.read(true)` and skip trailing partial lines.
- Preflight engine child ALWAYS wrapped in a Drop guard doing
  `let _ = child.kill(); let _ = child.wait();` on early return/timeout
  (else zombie `.exe`s lock binaries and the next `cargo build` fails).
- Worker spawn (Windows): `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP`
  (either flag alone still ties the child to console teardown),
  `stdin/stdout = Stdio::null()`, `stderr → worker.stderr.log`.
- `ti_preflight(Config)` under `enum PreflightTarget { Sprt, Gen, Ltc, Data }`
  (NOT `Command`): validates paths, binary handshake, row counts, RAM/disk/time
  projection. Read-only: creates ZERO files or directories.

## 8. Per-command deltas (Phase 0 surgical slice)

- `GenConfig`: add `src: String`, `resume: Option<JobId>`, `max_ram_mb`,
  `shard_rows`, `dry_run`. Keep `--book/--book0`; add `--seed`.
- `LtcConfig`: `--tail: Option<PathBuf>` (`None` = no tail; kills the empty-dummy
  hack); `resume: Option<JobId>`; `--legacy-schema` opt-in (strict reader maps TSV
  by `#ti-schema` column names and ABORTS on unknown/missing version; legacy
  positional parse only with the explicit flag so the 45M-row files keep working).
- `SprtConfig`: add `dry_run`, `seed`, `--resume/--extend`, pentanomial default on
  (paired seats, per-pair seeds), crash/forfeit tripwire (>2 faults auto-abort),
  `--smoke N` pre-pass. Receipt appended to `runs.jsonl`
  (`{job_id, ts, commit, bin-shas, flags, elo±err, LLR, penta[5], nps_ratio, outputs}`).
- `ti history [--last N]`, `ti compare A B`, `ti watch` (single-screen status from
  `.ti-jobs/*/status.json`, SSH/phone-safe) ride on the registry + status files.

## 9. MCP surface (Phase 2, 1:1 onto the structs above)

`ti_preflight(PreflightTarget)`, `ti_sprt_start`, `ti_gen_start`,
`ti_ltc_start` (was missing — added), `ti_data_op`, `ti_job_status`,
`ti_job_stop`, `ti_runs_query`, `ti_botzone_fetch`. Heavy workflows are
async-handle-based (`*_start` returns `{job_id, manifest, preflight}` instantly;
poll/cancel via lifecycle tools). Every defaulted MCP field is `Option<T>` or
carries `#[serde(default)] + #[schemars(default)]` so strict clients never reject
omitted defaults. Transport: JSON-RPC 2.0 over stdin/stdout (`rmcp` or ~250-line
dispatcher + `schemars`); agent registers `["ti.exe", "mcp"]` once.

## 10. Rollout order (relable-safe)

- Phase 0 (<1h effective diff): §2 CLI skeleton, §8 GenConfig seed/src/resume,
  LtcConfig optional tail, `ti stop`. Rebuild ONLY to versioned filename while
  PID 12676 (or any worker) is alive; swap when unlocked. Verify: `ti --help`,
  `ti sprt --help` (must print, never launch), full unit suite.
- Phase 1 (1–2d): §5 runtime dirs + STOP unification, §6 determinism/resume,
  §7 fingerprints/locks/preflight, TSV `#ti-schema` read/write, RAM caps +
  chunked streaming, `--dry-run`/`--json` everywhere.
- Phase 2 (1d): §9 `ti mcp` + registration in agent harness.
- Phase 3 (incremental): pentanomial default, tripwires, smoke, registry +
  history/compare/watch, resume/extend.

## 11. Open questions for GO (no code until answered)

1. Single-crate modules first, or workspace crates (`ti-core`/`ti-cli`) from day one?
2. `runs.jsonl` (append-only, grep-friendly) vs SQLite (indexed queries for `ti runs`)?
3. Keep `--tier-first` queue ordering as-is, or re-derive tiers from WDL gap?

## 12. Secrets hygiene (D2004 � hard rule, no exceptions)

1. **Auth inputs never touch the repo tree.** Botzone session cookies/tokens, API keys (Modal, OpenRouter, etc.), `.env` files: live ONLY in Windows user environment variables or `%USERPROFILE%\.secrets\`. If a credential file never exists inside the repo folder, `git add -A` and directory-level dataset zips cannot sweep it up.

2. **Auth fields are env-loaded and never serialized.** Any `BotzoneOp` (or future) session/cookie/token input is read from an env var or an external file path at runtime and marked `#[serde(skip_serializing)] + #[schemars(skip)]` so it is NEVER written to `manifest.json`, `events.jsonl`, `runs.jsonl`, or `worker.stderr.log`. Log redaction is a backup, not the mechanism: the value must never reach a serializable struct.

3. **Dataset/weight packing is extension-whitelisted.** Uploads pack explicit extensions only (`.tdat`, `.tsv`, `.zlib`, `.nnue`, `.bin`, `.json` manifests) � never whole directories. `.ti-jobs/` and `runs.jsonl` are git-ignored and never packed.

4. **Enforcement.** `.gitignore` covers the secret patterns; the pre-commit hook blocks staged secret filenames and secret-looking added lines (values never printed); GitHub secret scanning + push protection stay enabled as the server-side backstop.
