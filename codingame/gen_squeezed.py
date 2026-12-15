#!/usr/bin/env python3
"""Generate the single-file CodinGame bot from the squeezed Titanium tree
(this branch: exp/codingame-squeezed). Extracts board + search modules with
cfg(test) stripped, replaces eval with the D991 evaluator, stubs the net
modules (nnue/tuple/policy/smallnet/tnn5) with no-op types, and writes a
fresh CodinGame adapter main (rows top-first, flipped vs the old adapter).

Usage: python codingame/gen_squeezed.py [out_path]
Default out: C:/gitProjects/codigame-ataxx/codingame/gataxx_squeezed.rs
"""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'crates', 'titanium', 'src')
OUT = sys.argv[1] if len(sys.argv) > 1 else r'C:/gitProjects/codigame-ataxx/codingame/gataxx_squeezed.rs'

sys.path.insert(0, r'C:/gitProjects/codigame-ataxx/codingame')
from gen_bot import strip_cfg_test  # noqa: E402


def delete_fn(src, name):
    """Delete a function (with preceding doc/attr lines) by brace matching."""
    m = re.search(r'\bfn ' + re.escape(name) + r'\s*[<(]', src)
    if not m:
        print('WARN delete_fn not found:', name)
        return src
    start = src.rfind('\n', 0, m.start()) + 1
    # walk back over doc/attribute lines
    while True:
        prev_end = start
        prev_start = src.rfind('\n', 0, prev_end - 1) + 1
        prev = src[prev_start:prev_end].strip()
        if prev.startswith('///') or prev.startswith('#[') or prev.startswith('#!['):
            start = prev_start
        else:
            break
    brace = src.index('{', m.start())
    end = _brace_match(src, brace)
    return src[:start] + src[end + 1:]


def _match_delim(src, open_pos):
    pairs = {'{': '}', '(': ')', '[': ']'}
    open_ch = src[open_pos]
    close_ch = pairs[open_ch]
    depth = 0
    i = open_pos
    n = len(src)
    while i < n:
        c = src[i]
        if c == '/' and i + 1 < n and src[i + 1] == '/':
            j = src.find('\n', i)
            i = n if j == -1 else j
            continue
        if c == '/' and i + 1 < n and src[i + 1] == '*':
            d = 1
            i += 2
            while i < n and d:
                if src[i] == '/' and i + 1 < n and src[i + 1] == '*':
                    d += 1
                    i += 2
                elif src[i] == '*' and i + 1 < n and src[i + 1] == '/':
                    d -= 1
                    i += 2
                else:
                    i += 1
            continue
        if c == 'r':
            m = re.match(r'r(#*)"', src[i:])
            if m and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == '_')):
                close = '"' + m.group(1)
                j = src.find(close, i + m.end())
                i = n if j == -1 else j + len(close)
                continue
        if c == '"':
            i += 1
            while i < n:
                if src[i] == '\\':
                    i += 2
                    continue
                if src[i] == '"':
                    break
                i += 1
        elif c == "'":
            m = re.match(r"'(\\.|[^'\\])'", src[i:])
            if m:
                i += m.end()
                continue
        elif c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n - 1


def delete_item_block(src, pat):
    m = re.search(pat, src)
    if not m:
        print('WARN delete_item_block not found:', pat)
        return src
    start = src.rfind('\n', 0, m.start()) + 1
    while True:
        prev_end = start
        prev_start = src.rfind('\n', 0, prev_end - 1) + 1
        prev = src[prev_start:prev_end].strip()
        if prev.startswith('///') or prev.startswith('#[') or prev.startswith('//'):
            start = prev_start
        else:
            break
    brace = src.index('{', m.start())
    end = _match_delim(src, brace)
    return src[:start] + src[end + 1:]


def delete_call_stmt(src, marker):
    mi = src.find(marker)
    if mi == -1:
        print('WARN delete_call_stmt not found:', marker)
        return src
    start = src.rfind('\n', 0, mi) + 1
    paren = src.index('(', mi)
    end = _match_delim(src, paren)
    semi = src.index(';', end)
    return src[:start] + src[semi + 1:]


def _brace_match(src, brace):
    depth = 0
    i = brace
    n = len(src)
    while i < n:
        c = src[i]
        if c == '/' and i + 1 < n and src[i + 1] == '/':
            j = src.find('\n', i)
            i = n if j == -1 else j
            continue
        if c == '/' and i + 1 < n and src[i + 1] == '*':
            d = 1
            i += 2
            while i < n and d:
                if src[i] == '/' and i + 1 < n and src[i + 1] == '*':
                    d += 1
                    i += 2
                elif src[i] == '*' and i + 1 < n and src[i + 1] == '/':
                    d -= 1
                    i += 2
                else:
                    i += 1
            continue
        if c == 'r' and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == '_')):
            m = re.match(r'r(#*)"', src[i:])
            if m:
                hashes = m.group(1)
                close = '"' + hashes
                j = src.find(close, i + m.end())
                i = n if j == -1 else j + len(close)
                continue
        if c == '"':
            i += 1
            while i < n:
                if src[i] == '\\':
                    i += 2
                    continue
                if src[i] == '"':
                    break
                i += 1
        elif c == "'":
            m = re.match(r"'(\\.|[^'\\])'", src[i:])
            if m:
                i += m.end()
                continue
        elif c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n - 1


def delete_static(src, name):
    """Delete a static/const item (possibly with a block initializer)."""
    m = re.search(r'\b(?:static|const) ' + re.escape(name) + r'\b', src)
    if not m:
        print('WARN delete_static not found:', name)
        return src
    start = src.rfind('\n', 0, m.start()) + 1
    eq = src.find('=', m.start())
    brace = src.find('{', eq if eq != -1 else m.start())
    semi = src.find(';', eq if eq != -1 else m.start())
    if brace != -1 and (semi == -1 or brace < semi):
        end = _brace_match(src, brace)
        end += 1
        while end < len(src) and src[end] in ' \t':
            end += 1
        if end < len(src) and src[end] == ';':
            end += 1
        return src[:start] + src[end:]
    # single-line (or bracketed-type) definition ending at depth-0 ';'
    depth_b = 0
    i = m.start()
    while i < len(src):
        ch = src[i]
        if ch in '[(':
            depth_b += 1
        elif ch in '])':
            depth_b -= 1
        elif ch == ';' and depth_b == 0:
            return src[:start] + src[i + 1:]
        i += 1
    return src


def strip_marked(src):
    """Remove items preceded by a `// codin-strip` marker line (in-tree markers
    so the engine source documents what the CodinGame extract drops)."""
    lines = src.split('\n')
    out = []
    i = 0
    while i < len(lines):
        if lines[i].strip() == '// codin-strip':
            # drop any doc/attr lines already emitted for this item, skip
            # marker + following doc/attr lines, then the item itself
            while out and (out[-1].lstrip().startswith('///') or out[-1].lstrip().startswith('#[')):
                out.pop()
            i += 1
            while i < len(lines) and (lines[i].lstrip().startswith('///') or lines[i].lstrip().startswith('#[')):
                i += 1
            if i >= len(lines):
                break
            item_text = '\n'.join(lines[i:])
            brace = item_text.find('{')
            is_fn = re.match(r'\s*(pub(\([^)]*\))?\s+)?(const\s+)?fn\s', item_text) is not None
            semi = item_text.find(';')
            if brace != -1 and is_fn:
                end = _brace_match(item_text, brace)
                rest = item_text[end + 1:]
                lines = (('\n'.join(out) + '\n' if out else '') + rest).split('\n')
                out = []
                i = 0
                continue
            else:
                # static/const item: drop through the terminating ';' at bracket+brace depth 0
                depth_b = 0
                depth_c = 0
                semi = -1
                for k, ch in enumerate(item_text):
                    if ch in '[(':
                        depth_b += 1
                    elif ch in '])':
                        depth_b -= 1
                    elif ch == '{':
                        depth_c += 1
                    elif ch == '}':
                        depth_c -= 1
                    elif ch == ';' and depth_b == 0 and depth_c == 0:
                        semi = k
                        break
                rest = item_text[semi + 1:] if semi != -1 else ''
                lines = (('\n'.join(out) + '\n' if out else '') + rest).split('\n')
                out = []
                i = 0
                continue
        out.append(lines[i])
        i += 1
    return '\n'.join(out)


def strip_if_blocks(src, conds):
    """Remove `if COND {}` blocks / resolve `if !COND {}` else-branches
    for conds in conds (e.g. ('BZ',) keeps else-branch, ('HAS_POLICY',) drops)."""
    pat = re.compile(r'\bif (!?(' + '|'.join(conds) + r')) \{')
    pos = 0
    while True:
        m = pat.search(src, pos)
        if not m:
            return src
        brace = src.index('{', m.start())
        end = _brace_match(src, brace)
        after = end + 1
        while after < len(src) and src[after] in ' \t\r\n':
            after += 1
        keep = ''
        total_end = end + 1
        if src[after:after + 4] == 'else' and not src[after + 4:after + 5].isalnum() and src[after + 4:after + 5] != '_':
            eb = src.index('{', after)
            # else-if chains: bail out (leave untouched, skip past)
            between = src[after + 4:eb].strip()
            if between.startswith('if'):
                pos = end + 1
                continue
            eend = _brace_match(src, eb)
            else_content = src[eb + 1:eend]
            total_end = eend + 1
        else:
            else_content = ''
        keep = else_content if not m.group(1).startswith('!') else src[brace + 1:end]
        src = src[:m.start()] + keep + src[total_end:]
        pos = m.start() + len(keep)


DELETE_FNS = {
    'board.rs': ['perft_bb', 'extract8', 'extract8_pext', 'from_str', 'botzone_start', 'count_pairs', 'block2_index',
                 'to_ataxx_fen', 'pretty', 'uai_position_with_moves',
                 'legal_moves_dedup_into', 'make_via_lut', 'infect_via_lut',
                 'build_pairs', 'build_sq_blocks', 'build_block2',
                 'placement_snap', 'from_uai_position_bz', 'from_uai_position', 'start',
                 'winner', 'stuck_both'],
    'search/root.rs': ['pv', 'search_bz', 'search_excluding', 'search_bz_excluding', 'search_bz_game', 'best_move', 'for_labeling'],
    'search/knobs.rs': ['parse_knobs', 'set_knobs', 'knob_list', 'knob_table', 'fut_sn_on', 'set_fut_sn'],
    'search/tt.rs': ['set_ecache_bits', 'ec2_get', 'ec2_put'],
    'search/types.rs': ['breakdown', 'add'],
    'search/negamax.rs': ['eval_and_reduce_child'],
    'search/mod.rs': ['for_labeling', 'set_nnue', 'set_tuple', 'set_tuple_native', 'set_policy',
                      'set_safety_ms', 'set_best_sink', 'set_stop_flag', 'set_time_source',
                      'reset_for_new_game', 'work_stats', 'small_net'],
}


def read_stripped(rel):
    txt = open(os.path.join(SRC, rel), encoding='utf-8').read()
    txt = strip_cfg_test(txt)
    txt = strip_marked(txt)
    for fn_name in DELETE_FNS.get(rel, []):
        txt = delete_fn(txt, fn_name)
    if rel == 'board.rs':
        for st_name in ('BLOCK2', 'PAIR_BLOCKS', 'SQ_BLOCKS', 'NEIGH_POS', 'NEIGH_CNT', 'CONVERT8', 'NEIGH_TABLES', 'PST'):
            txt = delete_static(txt, st_name)
        # PST field maintenance is dead in the extract (eval is D991/NNUE-side)
        txt = re.sub(r'^[^\n]*\bpst\s*:.*\n', '', txt, flags=re.M)
        txt = re.sub(r'^[^\n]*\.pst\b[^\n]*\n', '', txt, flags=re.M)
    if rel in ('search/negamax.rs', 'search/root.rs'):
        txt = strip_if_blocks(txt, ('BZ',))
    if rel == 'search/negamax.rs':
        # SN futility child-eval block: drop whole if-block (SmallNet stubbed out);
        # Java-style graded futility in the PVS branch remains.
        marker = 'if move_idx >= self.knobs[kbi].v[K_FUT_MIN]'
        mi = txt.find(marker)
        if mi != -1:
            brace = txt.index('{', mi)
            end = _brace_match(txt, brace)
            line_start = txt.rfind('\n', 0, mi) + 1
            txt = txt[:line_start] + txt[end + 1:]
    if rel == 'search/order.rs':
        # assignment-expression HAS_POLICY sites -> plain defaults, then drop standalone blocks
        for marker, repl in [
            ('let (flips, tholes, k3_to) = if HAS_POLICY {', 'let (flips, tholes, k3_to) = (0, 0, 0);'),
            ('let j_dest = if HAS_POLICY {', 'let j_dest = 0.0;'),
        ]:
            mi = txt.find(marker)
            if mi != -1:
                brace = txt.index('{', mi)
                end = _brace_match(txt, brace)
                after = end + 1
                while after < len(txt) and txt[after] in ' \t\r\n':
                    after += 1
                eb = txt.index('{', after)
                eend = _brace_match(txt, eb)
                semi = txt.index(';', eend)
                txt = txt[:mi] + repl + txt[semi + 1:]
        txt = strip_if_blocks(txt, ('HAS_POLICY',))
    # telemetry counter increments are dead weight in the extract (no-op stub semantics)
    txt = re.sub(r'^[^\n]*self\.work_add\(\|w\|[^;\n]*\);\n', '', txt, flags=re.M)
    # setter call sites for deleted net/wiring setters (single-line statements)
    txt = re.sub(r'^[^\n]*\.(?:set_nnue|set_tuple|set_tuple_native|set_policy|set_safety_ms|set_best_sink|set_stop_flag|set_time_source)\([^\n]*\n', '', txt, flags=re.M)
    txt = re.sub(r'small_net,\s*', '', txt)
    for _nm in ('BzPly', 'K_FUT_DIS', 'K_FUT_DIV', 'K_FUT_EXT', 'K_FUT_MIN', 'K_SN_BIAS', 'K_SN_D1', 'IterSnap'):
        txt = re.sub(r'\b' + _nm + r',\s*', '', txt)
        txt = re.sub(r',\s*\b' + _nm + r'\b', '', txt)
    txt = re.sub(r'\bfut_sn_on\(\)', 'false', txt)
    def _strip_debug(m):
        parts = [p.strip() for p in m.group(1).split(',') if p.strip() and p.strip() != 'Debug']
        return '#[derive(' + ','.join(parts) + ')]' if parts else ''
    txt = re.sub(r'#\[derive\(([^]]*)\)\]', _strip_debug, txt)
    txt = re.sub(r'#\[allow\([^\]]*\)\]\s*', '', txt)
    txt = re.sub(r'\bfut_sn_on,\s*', '', txt)
    txt = re.sub(r'#\[inline[^\]]*\]\s*', '', txt)
    if rel == 'search/types.rs':
        txt = delete_item_block(txt, r'pub struct IterSnap\b')
        txt = delete_item_block(txt, r'impl Default for IterSnap\b')
        txt = re.sub(r'^[^\n]*pub iters: Vec<IterSnap>,\n', '', txt, flags=re.M)
    if rel == 'search/root.rs':
        txt = delete_call_stmt(txt, 'result.iters.push(IterSnap')
        txt = re.sub(r'^[^\n]*\biters\b[^\n]*\n', '', txt, flags=re.M)
    if rel == 'search/knobs.rs':
        # SPSA-tuned bundled table: embed knobs_main.txt spec + keep engine parser (was: defaults-only stub)
        stub = 'pub fn knob_table() -> [Knobs; KNOB_BUCKETS] { bundled_knobs() }\n\n'
        txt = txt.replace('const KNOB_RANGE', stub + 'const KNOB_RANGE', 1)
        txt = re.sub(r'static KNOB_TABLE:[^\n]*\n', '', txt, count=1)
        _spec_path = os.path.join(SRC, '..', '..', '..', 'data', 'nnue', 'knobs_main.txt')
        _spec = open(_spec_path, encoding='utf-8').read().strip()
        assert '"' not in _spec and '\\' not in _spec, 'knobs_main.txt needs escaping'
        txt = re.sub(r'include_str!\("[^"]*"\)', 'KNOBS_SPEC', txt, count=1)
        txt = txt.replace('pub fn bundled_knobs()', 'const KNOBS_SPEC: &str = "' + _spec + '";\n\npub fn bundled_knobs()', 1)
    out_lines = []
    for line in txt.split('\n'):
        ls = line.lstrip()
        if ls.startswith('//!'):
            line = '//' + ls[3:]
        elif ls.startswith('#!'):
            continue
        out_lines.append(line)
    return '\n'.join(out_lines)


def victim_slice():
    txt = open(os.path.join(SRC, 'nnfeat.rs'), encoding='utf-8').read()
    a = txt.index('pub fn victim_planes')
    # cut at the next item's doc comment (victim_planes is followed by planes_add)
    b = txt.index('\n/// Add 1 to the count', a) + 1
    return txt[a:b]


BZ_STUB = '''
use super::{Searcher, MATE};
use crate::board::{Board, Move};

#[derive(Clone, Copy, Default)]
pub(super) struct BzPly {
    pub(super) rep_base: u32,
    pub(super) ban_start: u16,
    pub(super) tainted: bool,
}

pub(super) fn placement_snap(_b: &Board, _m: Move) -> (u64, u64) {
    (0, 0)
}

pub(super) fn terminal_score(b: &Board, ply: u32) -> i32 {
    let diff = b.piece_cnt[b.turn as usize] as i32 - b.piece_cnt[1 - b.turn as usize] as i32;
    if diff > 0 { MATE - ply as i32 } else if diff < 0 { -MATE + ply as i32 } else { 0 }
}

pub(super) fn bz_terminal_score_counts(b: &Board, hm0: bool, hm1: bool, ply: u32) -> i32 {
    let (fb, fw) = b.bz_counts_from(hm0, hm1);
    let diff = if b.turn == 0 { fb as i32 - fw as i32 } else { fw as i32 - fb as i32 };
    if diff > 0 { MATE - ply as i32 } else if diff < 0 { -MATE + ply as i32 } else { 0 }
}

pub(super) fn bz_terminal_score(b: &Board, ply: u32) -> i32 {
    terminal_score(b, ply)
}

impl Searcher<'_> {
    #[cold]
    #[inline(never)]
    pub(super) fn collect_bz_bans_cold(&mut self, _cur_v: usize, _rbase: usize, ban_start: usize) -> (usize, bool) {
        self.bz_banned.truncate(ban_start);
        (0, false)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn is_bz_snap_banned(&self, _cur_v: usize, _rbase: usize, _ban_start: usize, _n_banned: usize, _overflow: bool, _snap: (u64, u64)) -> bool {
        false
    }

    #[cold]
    #[inline(never)]
    pub(super) fn has_unbanned_bz_jump(&self, _b: &Board, _cur_v: usize, _rbase: usize, _ban_start: usize, _n_banned: usize, _overflow: bool) -> bool {
        true
    }
}
'''

EVAL_STUB = '''
use crate::board::{box1, reach_union, Board};
// Native HCE (engine evaluate() fallback path, eval.rs): material + PST + tempo + E2 contact + E4 multicapture.
// A/B gate 2026-12-15: D991 eval lost -268 Elo / -53% nps vs this fallback, so the squeezed bot ships native HCE.
const PST49: [i32; 49] = [30,20,10,10,10,20,30,20,10,10,5,10,10,20,10,10,5,0,5,10,10,10,5,0,0,0,5,10,10,10,5,0,5,10,10,20,10,10,5,10,10,20,30,20,10,10,10,20,30];
fn multicap_pen(b: &Board, side: u8, land: u64) -> i32 {
    if land == 0 { return 0; }
    let [p0, p1, p2, p3] = crate::nnfeat::victim_planes(b.occ[side as usize]);
    let active = land & (p1 | p2 | p3);
    if active == 0 { return 0; }
    let extra = (active & p0).count_ones() + 2 * (active & p1).count_ones() + 4 * (active & p2).count_ones() + 8 * (active & p3).count_ones() - active.count_ones();
    extra as i32 * 20
}
pub fn evaluate(b: &Board, _tup: Option<&crate::tuple::TupleTable>, _native: bool) -> i32 {
    let mut pst = 0i32;
    let mut bb = b.occ[0];
    while bb != 0 { pst += PST49[bb.trailing_zeros() as usize]; bb &= bb - 1; }
    let mut bb = b.occ[1];
    while bb != 0 { pst -= PST49[bb.trailing_zeros() as usize]; bb &= bb - 1; }
    let mut score = 100 * (b.piece_cnt[0] as i32 - b.piece_cnt[1] as i32) + pst;
    let land_b = b.empty() & reach_union(b.occ[1]);
    let land_w = b.empty() & reach_union(b.occ[0]);
    score -= 15 * (b.occ[0] & box1(land_b)).count_ones() as i32;
    score += 15 * (b.occ[1] & box1(land_w)).count_ones() as i32;
    score -= multicap_pen(b, 0, land_b);
    score += multicap_pen(b, 1, land_w);
    if b.turn == 0 { score += 150; } else { score -= 150; }
    if b.turn == 0 { score } else { -score }
}
'''

STUBS = '''
pub mod nnue {
    pub struct Nnue { pub v2: bool }
    impl Nnue {
        pub fn bundled_static() -> &'static Nnue {
            static N: Nnue = Nnue { v2: false };
            &N
        }
        pub fn eval_with_dis(&self, _b: &crate::board::Board, fb: i32) -> (i32, i32) { (fb, 0) }
        pub fn eval(&self, _b: &crate::board::Board, _t: u8) -> i32 { 0 }
    }
}
pub mod tuple {
    pub struct TupleTable;
    impl TupleTable {
        pub fn forward(&self, _b: &crate::board::Board) -> i32 { 0 }
        pub fn forward_fast(&self, _b: &crate::board::Board, _a: u64, _c: u64) -> i32 { 0 }
    }
}
pub mod policy {
    pub struct Policy;
    pub struct Policy3;
    pub struct Head;
    impl Head {
        pub fn clone_logit_pre(&self, _to: u8, _f: usize, _t: usize, _k: usize) -> f32 { 0.0 }
        pub fn jump_dest_parts(&self, _to: u8, _f: usize, _t: usize, _k: usize) -> f32 { 0.0 }
        pub fn jump_orig_parts(&self, _from: u8, _fh: usize, _k: usize) -> f32 { 0.0 }
        pub fn jump_finish(&self, _a: f32, _b: f32) -> f32 { 0.0 }
    }
    impl Policy {
        pub fn head(&self, _b: &crate::board::Board) -> &Head {
            static H: Head = Head;
            &H
        }
        pub fn advance_root(&mut self, _e: usize, _d: i32) {}
    }
    pub fn open_configured() -> Option<Policy> { None }
    pub fn env_f32(_k: &str, d: f32) -> f32 { d }
    pub fn k3code_pub(_me: u64, _opp: u64, _to: u8) -> usize { 0 }
}
pub mod smallnet {
    pub struct SmallNet;
    pub struct Acc;
    pub const TSN4_W: usize = 64;
    impl SmallNet {
        pub fn builtin() -> SmallNet { SmallNet }
        pub fn bounds_cp(&self, _b: &crate::board::Board) -> Option<(i32, i32)> { None }
        pub fn parent_acc(&self, _a: u64, _b: u64) -> Acc { Acc }
        pub fn child_bound(&self, _pa: &Acc, _a: u64, _b: u64, _c: u64, _d: u64, _e: u32, _f: i32, _g: i32) -> i32 { 0 }
    }
}
pub mod tnn5 {
    pub struct LazyBuf3;
}
'''

MAIN = '''
use std::io::{BufRead, Write};
use std::time::{Duration, Instant};
use titanium::{SearchLimits, Searcher};
use titanium::Board;

fn main() {
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut searcher = Searcher::with_tt_bits_unconfigured(21);
    let id_line = match lines.next() { Some(Ok(s)) => s, _ => return };
    let id: u8 = id_line.trim().parse().unwrap_or(0);
    let mut first = true;
    loop {
        let mut occ = [0u64; 2];
        let mut blk = 0u64;
        let mut ok = true;
        for r in 0..7usize {
            match lines.next() {
                Some(Ok(s)) => {
                    let engine_row = r; // rows arrive top-first (rank 7 first)
                    for (x, ch) in s.trim().chars().take(7).enumerate() {
                        let bit = 1u64 << (engine_row * 7 + x);
                        match ch {
                            '0' => occ[0] |= bit,
                            '1' => occ[1] |= bit,
                            '#' => blk |= bit,
                            _ => {}
                        }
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
            match lines.next() {
                Some(Ok(s)) => actions.push(s.trim().to_string()),
                _ => { ok = false; break; }
            }
        }
        if !ok || actions.is_empty() { break; }
        if actions.len() == 1 {
            let _ = writeln!(out, "{}", actions[0]);
            let _ = out.flush();
            first = false;
            continue;
        }
        let board = Board::from_occ(occ[0], occ[1], blk, id);
        let reply: String = if !board.has_moves(id) {
            actions.iter().find(|a| a.as_str() == "pass").cloned().unwrap_or_else(|| actions[0].clone())
        } else {
            let mut cand: Vec<(titanium::Move, String)> = Vec::new();
            for a in &actions {
                if a == "pass" { continue; }
                if let Some(m) = board.parse_uai_move(a) {
                    cand.push((m, a.clone()));
                }
            }
            if cand.is_empty() {
                actions[0].clone()
            } else {
                let ms = if first { 850 } else { 85 };
                let limits = SearchLimits { time: Some(Duration::from_millis(ms)), max_nodes: None, max_depth: 255 };
                let t0 = Instant::now();
                let r = searcher.search(&board, &limits);

                match r.best {
                    Some(best) => cand.iter().find(|(m, _)| {
                        if best.is_clone() { m.is_clone() && m.to == best.to } else { *m == best }
                    }).map(|(_, s)| s.clone()).unwrap_or_else(|| actions[0].clone()),
                    None => actions[0].clone(),
                }
            }
        };
        let _ = writeln!(out, "{reply}");
        let _ = out.flush();
        first = false;
    }
}
'''


def _minify_ws(src):
    out = []
    i = 0
    n = len(src)
    in_str = False
    esc = False
    while i < n:
        c = src[i]
        if in_str:
            out.append(c)
            if esc:
                esc = False
            elif c == '\\':
                esc = True
            elif c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == '/' and i + 1 < n and src[i + 1] == '/':
            while i < n and src[i] != '\n':
                i += 1
            continue
        if c == '/' and i + 1 < n and src[i + 1] == '*':
            i += 2
            depth = 1
            while i < n and depth > 0:
                if src[i] == '/' and i + 1 < n and src[i + 1] == '*':
                    depth += 1
                    i += 2
                elif src[i] == '*' and i + 1 < n and src[i + 1] == '/':
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        out.append(c)
        i += 1
    lines = []
    for line in ''.join(out).split('\n'):
        t = line.strip()
        if t:
            lines.append(t)
    return '\n'.join(lines)


_OPS2 = {'++', '--', '//', '/*', '&&', '||', '==', '!=', '<=', '>=', '<<', '>>', '->', '::',
         '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '.*', '..'}


def _tighten(src):
    def needs_space(a, b):
        if a is None or b is None:
            return False
        if (a.isalnum() or a == '_') and (b.isalnum() or b == '_'):
            return True
        if a + b in _OPS2:
            return True
        if a == '<' and b == '-':
            return True
        if a == "'" and (b.isalnum() or b == '_'):
            return True
        if a == '/' and b in '/*':
            return True
        if a.isdigit() and b == '.':
            return True
        if a == '.' and b.isdigit():
            return True
        return False

    out = []
    i = 0
    n = len(src)
    prev = None
    while i < n:
        c = src[i]
        if c in ' \t\r\n':
            j = i
            while j < n and src[j] in ' \t\r\n':
                j += 1
            nxt = src[j] if j < n else None
            if prev is not None and nxt is not None and needs_space(prev, nxt):
                out.append(' ')
            i = j
            continue
        if c == '"':
            j = i + 1
            while j < n:
                if src[j] == '\\':
                    j += 2
                    continue
                if src[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(src[i:j])
            prev = '"'
            i = j
            continue
        m = re.match(r"'(\\.|[^'\\])'", src[i:])
        if c == "'" and m:
            out.append(m.group(0))
            prev = "'"
            i += m.end()
            continue
        out.append(c)
        prev = c
        i += 1
    return ''.join(out).strip()


def main():
    parts = []
    parts.append('// Squeezed Titanium (exp/codingame-squeezed) single-file CodinGame bot.\n')
    parts.append('// Generated by codingame/gen_squeezed.py - do not edit by hand.\n')
    parts.append('pub mod board {\n' + read_stripped('board.rs') + '\n}\n')
    parts.append('pub mod ttcodec {\n' + read_stripped('ttcodec.rs') + '\n}\n')
    nnfeat_consts = 'const FILE_A: u64 = 0x0040810204081;\nconst FILE_G: u64 = FILE_A << 6;\nconst FULL: u64 = (1u64 << 49) - 1;\n'
    parts.append('pub mod nnfeat {\n' + nnfeat_consts + victim_slice() + '\n}\n')
    # D991 module dropped from extract (native HCE stub wins A/B gate 2026-12-15, -268 Elo for D991)
    parts.append(STUBS)
    parts.append('pub mod search {\n')
    # mod.rs needs manual handling: strip_cfg_test would swallow the items
    # after `#[cfg(test)] mod tests;` (pub use lines, tt/types decls).
    mod_rs = open(os.path.join(SRC, 'search', 'mod.rs'), encoding='utf-8').read()
    mod_rs = re.sub(r'#\[cfg\(test\)\]\s*\nmod tests;\n', '', mod_rs)
    mod_rs = '\n'.join(('//' + l.lstrip()[3:] if l.lstrip().startswith('//!') else l) for l in mod_rs.split('\n'))
    # replace submodule declarations with inline modules
    def inline_sub(m):
        name = m.group(1)
        if name == 'eval':
            body = EVAL_STUB
        elif name == 'bz':
            body = BZ_STUB
        else:
            body = read_stripped(f'search/{name}.rs')
        return f'pub mod {name} {{\n{body}\n}}'
    mod_rs = re.sub(r'^\s*(?:pub )?mod (\w+);\s*$', inline_sub, mod_rs, flags=re.M)
    # strip_cfg_test swallows declarations after `mod tests;` (tt/types): inline them explicitly
    for extra in ('tt', 'types'):
        if f'pub mod {extra} {{' not in mod_rs:
            mod_rs = f'pub mod {extra} {{\n{read_stripped(f"search/{extra}.rs")}\n}}\n' + mod_rs
    # embed knobs_main.txt (include_str path only resolves inside the tree)
    knobs_txt = open(os.path.join(ROOT, 'data', 'nnue', 'knobs_main.txt'), encoding='utf-8').read()
    import json as _json
    mod_rs = re.sub(r'include_str!\("[^"]*knobs_main\.txt"\)', _json.dumps(knobs_txt), mod_rs)
    mod_rs = re.sub(r'pub use knobs::\{[^}]*\};', 'pub use knobs::{bundled_knobs, knob_table, Knobs, KNOB_BUCKETS, KNOB_DEFAULT, NKNOB};', mod_rs, flags=re.S)
    for fn_name in DELETE_FNS.get('search/mod.rs', []):
        mod_rs = delete_fn(mod_rs, fn_name)
    mod_rs = re.sub(r'pub use tt::\{[^}]*\};', 'pub use tt::{pack_eval_dis, unpack_eval_dis, Tt};', mod_rs, flags=re.S)
    mod_rs = mod_rs.replace('pub use root::best_move;\n', '')
    mod_rs = re.sub(r'\bIterSnap,\s*', '', mod_rs)
    # leaf eval without the disagreement eval-cache layer (ec2): direct raw eval
    mod_rs = delete_fn(mod_rs, 'leaf_eval_with_dis')
    mod_rs = mod_rs.replace('pub(super) fn leaf_eval(&mut self, b: &Board) -> i32 {',
        'pub(super) fn leaf_eval_with_dis(&mut self, b: &Board) -> (i32, i32) { self.leaf_eval_raw_with_dis(b) }\n\n    #[inline]\n    pub(super) fn leaf_eval(&mut self, b: &Board) -> i32 {', 1)
    mod_rs = re.sub(r'^[^\n]*\.(?:set_nnue|set_tuple|set_tuple_native|set_policy|set_safety_ms|set_best_sink|set_stop_flag|set_time_source)\([^\n]*\n', '', mod_rs, flags=re.M)
    mod_rs = re.sub(r'^[^\n]*self\.work_add\(\|w\|[^;\n]*\);\n', '', mod_rs, flags=re.M)
    mod_rs = delete_fn(mod_rs, 'leaf_eval_raw_with_dis')
    mod_rs = mod_rs.replace('pub(super) fn leaf_eval_with_dis',
        'pub(super) fn leaf_eval_raw_with_dis(&self, b: &Board) -> (i32, i32) { (evaluate(b, self.tuple, self.tup_native), 0) }\n\n    #[inline]\n    pub(super) fn leaf_eval_with_dis', 1)
    parts.append(mod_rs)
    parts.append('\n}\n')
    # crate root re-exports used by search files via crate::board etc are fine;
    # the adapter main uses `titanium::` paths - alias them.
    parts.append('mod titanium {\n    pub use crate::board::{Board, Move};\n    pub use crate::search::{SearchLimits, Searcher};\n}\n')
    parts.append(MAIN)
    out = '\n'.join(parts)
    out = re.sub(r'\bpub mod (\w+) \{', r'mod \1 {', out)
    out = _tighten(_minify_ws(out))
    open(OUT, 'w', encoding='utf-8').write(out)
    print('written', OUT, 'chars', len(out))


if __name__ == '__main__':
    main()
