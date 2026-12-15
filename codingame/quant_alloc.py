#!/usr/bin/env python3
"""Automatic mixed-precision allocator: minimize logit RMSE vs raw net subject to
total_chars = payload_chars(packed+zlib @14 bits/char) + code_chars <= budget.
Stage 1: greedy per-tensor-group bit increments by measured dRMSE/dchar (Rust bench).
Stage 2: row-level refinement - rows ranked by analytic sensitivity (row norm x
downstream gain), upgraded in batches, accepted only on measured improvement.
Checkpointed/resumable state in <out-dir>/quant_alloc_state.json.
Usage: python quant_alloc.py --tnn <t5b4p.tnn> --tdat <phoenix_reconv.tdat>
       --bench <quant_bench.exe> [--budget 100000] [--code-chars 30000]
"""
import argparse, json, math, os, struct, subprocess, sys, zlib

GROUPS = {
    "lut": ["lut"], "dtab": ["dtab"], "l1_w": ["l1_w"], "l1_gw": ["l1_gw"],
    "film": ["film_g", "film_b"], "l2_w": ["l2_w"], "out": ["out_w", "dis_w"],
}
FIXED = {"dw": 8, "dw_b": 8, "l1_b": 8, "l2_b": 8, "out_b": 8, "dis_b": 8}
OPTIONS = [2, 3, 4, 5, 6, 8, 32]

def parse_tensors(path):
    raw = open(path, "rb").read()
    u = lambda o: struct.unpack_from("<I", raw, o)[0]
    is_t5b1 = raw[:4] == b"T5B1"
    entries, width, l1, l2, nets, flags = u(4), u(8), u(12), u(16), u(20), u(24)
    globs = 6 if is_t5b1 else u(28)
    dw_pair = raw[:4] == b"T5B4"
    pdim = (2 if dw_pair else 1) * 5 * width
    l2in = l1 if is_t5b1 else 2 * l1
    outin = (l1 + l2) if is_t5b1 else 2 * (l1 + l2)
    specs = [("lut", entries, width), ("dw", 6, width), ("dw_b", 1, width),
             ("dtab", 25, pdim), ("l1_w", nets * l1, pdim), ("l1_b", 1, nets * l1),
             ("l1_gw", nets * l1, globs), ("film_g", nets * 25, l1), ("film_b", nets * 25, l1),
             ("l2_w", nets * l2, l2in), ("l2_b", 1, nets * l2),
             ("out_w", nets, outin), ("out_b", 1, nets)]
    if flags & 1:
        specs += [("dis_w", nets, outin), ("dis_b", 1, nets)]
    tensors, p = {}, (28 if is_t5b1 else 32)
    for name, rows, cols in specs:
        n = rows * cols
        tensors[name] = (rows, cols, list(struct.unpack_from("<%df" % n, raw, p)))
        p += 4 * n
    assert p == len(raw), (p, len(raw))
    meta = dict(entries=entries, width=width, l1=l1, l2=l2, nets=nets, globs=globs)
    return meta, tensors

def row_scores(meta, tensors):
    """Analytic per-row sensitivity: ||row|| x downstream gain."""
    scores = {}
    # LUT rows: plain norm (downstream DW/head gains roughly uniform).
    _, _, lut = tensors["lut"]
    w = meta["width"]
    scores["lut"] = [math.sqrt(sum(v * v for v in lut[r * w:(r + 1) * w])) for r in range(meta["entries"])]
    nets, l1, l2 = meta["nets"], meta["l1"], meta["l2"]
    _, ol2c, l2_w = tensors["l2_w"]
    _, oc, out_w = tensors["out_w"]
    _, _, l1_w = tensors["l1_w"]
    pdim = len(l1_w) // (nets * l1)
    s_l1 = []
    for net in range(nets):
        for j in range(l1):
            row = l1_w[(net * l1 + j) * pdim:(net * l1 + j + 1) * pdim]
            rn = math.sqrt(sum(v * v for v in row))
            g2 = 0.0
            for i in range(l2):
                a = l2_w[(net * l2 + i) * ol2c + j]
                b = l2_w[(net * l2 + i) * ol2c + j + l1]
                g2 += a * a + b * b
            o1 = out_w[net * oc + j]
            o2 = out_w[net * oc + j + l1]
            s_l1.append(rn * (math.sqrt(g2) + 0.5 * math.sqrt(o1 * o1 + o2 * o2)))
    scores["l1_w"] = s_l1
    s_l2 = []
    for net in range(nets):
        for j in range(l2):
            row = l2_w[(net * l2 + j) * ol2c:(net * l2 + j + 1) * ol2c]
            rn = math.sqrt(sum(v * v for v in row))
            o1 = out_w[net * oc + 2 * l1 + j]
            o2 = out_w[net * oc + 2 * l1 + l2 + j]
            s_l2.append(rn * math.sqrt(o1 * o1 + o2 * o2))
    scores["l2_w"] = s_l2
    return scores

class Allocator:
    def __init__(self, args):
        self.args = args
        self.work = os.path.join(args.out_dir, "work")
        os.makedirs(self.work, exist_ok=True)
        self.state_path = os.path.join(args.out_dir, "quant_alloc_state.json")
        self.state = {"cache": {}, "frontier": [], "overrides": {}}
        if args.resume and os.path.exists(self.state_path):
            self.state = json.load(open(self.state_path))
            print("resumed state: frontier steps =", len(self.state["frontier"]), flush=True)
        self.pol_path = os.path.join(self.work, "policy.json")
        self.ovr_path = os.path.join(self.work, "overrides.csv")
        self.packed_path = os.path.join(self.work, "packed.bin")

    def save(self):
        tmp = self.state_path + ".tmp"
        json.dump(self.state, open(tmp, "w"), indent=1)
        os.replace(tmp, self.state_path)

    def evaluate(self, group_bits, overrides=None, nboards=None):
        nboards = nboards or self.args.boards
        overrides = overrides or {}
        key = (tuple(sorted(group_bits.items())), tuple(sorted(overrides.items())), nboards)
        ckey = repr(key)
        if ckey in self.state["cache"] and nboards == self.args.boards:
            return self.state["cache"][ckey]
        policy = dict(FIXED)
        for gname, bits in group_bits.items():
            for t in GROUPS[gname]:
                policy[t] = bits
        json.dump(policy, open(self.pol_path, "w"))
        cmd = [self.args.bench, self.args.tnn, self.args.tdat, self.pol_path, self.packed_path, str(nboards)]
        if overrides:
            with open(self.ovr_path, "w") as f:
                for (t, r), b in sorted(overrides.items()):
                    f.write(f"{t},{r},{b}\n")
            cmd.append(self.ovr_path)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"bench failed: {r.stderr[-1000:]}")
        metrics = json.loads(r.stdout.strip().splitlines()[-1])
        packed = open(self.packed_path, "rb").read()
        comp = zlib.compressobj(9, zlib.DEFLATED, -15)
        cdata = comp.compress(packed) + comp.flush()
        payload_chars = math.ceil(len(cdata) * 8 / 14)
        res = {"metrics": metrics, "payload_chars": payload_chars, "packed_zlib_bytes": len(cdata),
               "total_chars": payload_chars + self.args.code_chars}
        if nboards == self.args.boards:
            self.state["cache"][ckey] = res
        return res

    def fits(self, res):
        return res["total_chars"] <= self.args.budget

    def run(self):
        # Presets for the report.
        presets = {
            "all2": {g: 2 for g in GROUPS},
            "all3": {g: 3 for g in GROUPS}, "all4": {g: 4 for g in GROUPS},
            "all8": {g: 8 for g in GROUPS},
            "mixedA": {"lut": 6, "dtab": 8, "l1_w": 4, "l1_gw": 6, "film": 6, "l2_w": 5, "out": 8},
        }
        preset_res = {}
        for name, gb in presets.items():
            res = self.evaluate(gb)
            preset_res[name] = res
            print(f"preset {name}: rmse={res['metrics']['rmse']:.4f} mae_cp={res['metrics']['mae_cp']:.1f} "
                  f"corr={res['metrics']['corr']:.4f} payload={res['payload_chars']} total={res['total_chars']} fits={self.fits(res)}", flush=True)
        self.save()
        # Stage 1: greedy from all-3 (resume-aware).
        if self.state["frontier"]:
            cur = self.state["frontier"][-1]["group_bits"]
            cur_res = self.evaluate(cur, {tuple(k.split(':')): v for k, v in []} or None) if False else None
            cur_res = self.state["frontier"][-1]["res"]
            overrides = {}
            for k, v in self.state.get("overrides", {}).items():
                t, r = k.split(":")
                overrides[(t, int(r))] = v
        else:
            cur = {g: OPTIONS[0] for g in GROUPS}
            cur_res = self.evaluate(cur)
            overrides = {}
            if not self.fits(cur_res):
                print("WARNING: all-3 already over budget; cannot start greedy", flush=True)
                return preset_res, cur, overrides, cur_res
            self.state["frontier"].append({"group_bits": dict(cur), "res": cur_res, "stage": 1})
            self.save()
        print(f"stage1 start: {cur} rmse={cur_res['metrics']['rmse']:.4f} total={cur_res['total_chars']}", flush=True)
        improved = True
        while improved:
            improved = False
            best = None
            for gname in GROUPS:
                idx = OPTIONS.index(cur[gname])
                if idx + 1 >= len(OPTIONS):
                    continue
                cand = dict(cur); cand[gname] = OPTIONS[idx + 1]
                res = self.evaluate(cand, overrides)
                if not self.fits(res):
                    continue
                drmse = cur_res["metrics"]["rmse"] - res["metrics"]["rmse"]
                if drmse <= 1e-9:
                    continue
                ratio = drmse / max(1, res["payload_chars"] - cur_res["payload_chars"])
                if best is None or ratio > best[0]:
                    best = (ratio, cand, res)
            if best:
                _, cur, cur_res = best
                improved = True
                self.state["frontier"].append({"group_bits": dict(cur), "res": cur_res, "stage": 1})
                self.save()
                print(f"  accept {cur} rmse={cur_res['metrics']['rmse']:.4f} total={cur_res['total_chars']}", flush=True)
        print(f"stage1 done: {cur} rmse={cur_res['metrics']['rmse']:.4f} total={cur_res['total_chars']}", flush=True)
        # Stage 2: row refinement in batches, analytic ranking, measured acceptance.
        meta, tensors = parse_tensors(self.args.tnn)
        scores = row_scores(meta, tensors)
        for tname in ["lut", "l1_w", "l2_w"]:
            order = sorted(range(len(scores[tname])), key=lambda r: -scores[tname][r])
            base_bits = None
            for gname, members in GROUPS.items():
                if tname in members:
                    base_bits = cur[gname]
            cur_bits = {r: overrides.get((tname, r), base_bits) for r in order}
            ptr = 0
            batch = 128
            while batch >= 8 and ptr < len(order):
                cand_ov = dict(overrides)
                ptr_end = ptr
                while ptr_end < len(order) and ptr_end - ptr < batch:
                    r = order[ptr_end]
                    b = cur_bits[r]
                    if b < 8:
                        nb = OPTIONS[min(OPTIONS.index(b) + 1, OPTIONS.index(8))] if b in OPTIONS else 8
                        cand_ov[(tname, r)] = nb
                        ptr_end += 1
                    else:
                        ptr_end += 1
                if ptr_end == ptr:
                    break
                res = self.evaluate(cur, cand_ov)
                if self.fits(res) and res["metrics"]["rmse"] < cur_res["metrics"]["rmse"]:
                    overrides = cand_ov
                    cur_res = res
                    for r in order[ptr:ptr_end]:
                        cur_bits[r] = overrides.get((tname, r), base_bits)
                    ptr = ptr_end
                    self.state["overrides"] = {f"{t}:{r}": b for (t, r), b in overrides.items()}
                    self.state["frontier"].append({"group_bits": dict(cur), "res": cur_res, "stage": 2, "tensor": tname})
                    self.save()
                    print(f"  stage2 {tname} batch@{ptr} accept rmse={cur_res['metrics']['rmse']:.4f} total={cur_res['total_chars']}", flush=True)
                else:
                    batch //= 2
            print(f"stage2 {tname} done ptr={ptr}/{len(order)} rmse={cur_res['metrics']['rmse']:.4f} total={cur_res['total_chars']}", flush=True)
        self.state["overrides"] = {f"{t}:{r}": b for (t, r), b in overrides.items()}
        self.save()
        return preset_res, cur, overrides, cur_res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tnn", required=True)
    ap.add_argument("--tdat", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--budget", type=int, default=100000)
    ap.add_argument("--code-chars", type=int, default=30000)
    ap.add_argument("--code-file", default=None, help="measure code size (chars) from this file instead of --code-chars")
    ap.add_argument("--boards", type=int, default=1000)
    ap.add_argument("--final-boards", type=int, default=2000)
    ap.add_argument("--out-dir", default=r"C:\gitProjects\codigame-ataxx\codingame\quant_out")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.code_file:
        args.code_chars = len(open(args.code_file, encoding="utf-8").read())
        print(f"code_chars measured from {args.code_file}: {args.code_chars}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    alloc = Allocator(args)
    presets, cur, overrides, cur_res = alloc.run()
    final = alloc.evaluate(cur, overrides, nboards=args.final_boards)
    # Re-run final at search boards so packed.bin corresponds to the final policy.
    _ = alloc.evaluate(cur, overrides, nboards=args.boards)
    import shutil
    shutil.copy(alloc.packed_path, os.path.join(args.out_dir, "best_packed.bin"))
    report = {
        "budget": args.budget, "code_chars": args.code_chars,
        "presets": presets, "final_group_bits": cur,
        "row_overrides": {f"{t}:{r}": b for (t, r), b in overrides.items()},
        "final_search_metrics": cur_res, "final_verify": final,
        "frontier": alloc.state["frontier"],
    }
    json.dump(report, open(os.path.join(args.out_dir, "quant_report.json"), "w"), indent=1)
    print("FINAL", json.dumps({"group_bits": cur, "overrides": len(overrides),
          "verify": final["metrics"], "payload_chars": final["payload_chars"],
          "total_chars": final["total_chars"]}), flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
