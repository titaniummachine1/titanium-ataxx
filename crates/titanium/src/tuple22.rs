//! Tuple2x2 eval (TPOL22 file): 36 per-placement 2x2 ternary patterns ->
//! 32ch accumulator -> SCReLU-pair trunk (32->32) -> cp. Loaded only via
//! TI_TUPLE22 env / --tuple22 flag (hub gate A/B); takes precedence over
//! Tuple32/D991/native when present. Bullet column-major weight layout.

use crate::board::Board;

const N_ANCH: usize = 36;
const N_PAT: usize = 81;
const N_IN: usize = N_ANCH * N_PAT;

pub struct Tuple22 {
    emb: Vec<f32>, // [id * ACC_H + d], dequantized
    w1: Vec<f32>,  // col-major (L1 x ACC): vec[j*L1 + i]
    b1: Vec<f32>,
    w2: Vec<f32>, // col-major (L2 x 2*L1)
    b2: Vec<f32>,
    wout: Vec<f32>,
    bout: f32,
    acc_h: usize,
    l1_h: usize,
    l2_h: usize,
}

fn pats_of(me: u64, opp: u64) -> [u8; 36] {
    let mut out = [0u8; 36];
    let mut a = 0usize;
    for ay in 0..6u64 {
        for ax in 0..6u64 {
            let mut raw = 0u32;
            let mut p3 = 1u32;
            for &(dx, dy) in &[(0u64, 0u64), (1, 0), (0, 1), (1, 1)] {
                let s = (ay + dy) * 7 + (ax + dx);
                let v = if (me >> s) & 1 == 1 { 1 } else if (opp >> s) & 1 == 1 { 2 } else { 0 };
                raw += v * p3;
                p3 *= 3;
            }
            out[a] = raw as u8;
            a += 1;
        }
    }
    out
}

impl Tuple22 {
    pub fn parse(d: &[u8]) -> Result<Self, String> {
        if d.len() < 22 || &d[..6] != b"TPOL22" {
            return Err("not a TPOL22 file".into());
        }
        let u = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap()) as usize;
        let (acc_h, l1_h, l2_h) = (u(6), u(10), u(14));
        if acc_h == 0 || l1_h == 0 || l2_h == 0 || acc_h > 64 || l1_h > 64 || l2_h > 64 {
            return Err(format!("TPOL22 dims {acc_h}/{l1_h}/{l2_h} out of range"));
        }
        let scale = f32::from_le_bytes(d[18..22].try_into().unwrap());
        let n_emb = N_IN * acc_h;
        let n_w1 = l1_h * acc_h;
        let n_w2 = l2_h * 2 * l1_h;
        let want = 22 + n_emb + 4 * (n_w1 + l1_h + n_w2 + l2_h + 2 * l2_h + 1);
        if d.len() != want {
            return Err(format!("TPOL22 has {} bytes, expected {want}", d.len()));
        }
        let emb: Vec<f32> = d[22..22 + n_emb].iter().map(|&x| x as i8 as f32 * scale).collect();
        let mut p = 22 + n_emb;
        let mut take = |n: usize, p: &mut usize| -> Vec<f32> {
            let v: Vec<f32> = (0..n).map(|i| f32::from_le_bytes(d[*p + 4 * i..*p + 4 * i + 4].try_into().unwrap())).collect();
            *p += 4 * n;
            v
        };
        let w1 = take(n_w1, &mut p);
        let b1 = take(l1_h, &mut p);
        let w2 = take(n_w2, &mut p);
        let b2 = take(l2_h, &mut p);
        let wout = take(2 * l2_h, &mut p);
        let bout = f32::from_le_bytes(d[p..p + 4].try_into().unwrap());
        Ok(Tuple22 { emb, w1, b1, w2, b2, wout, bout, acc_h, l1_h, l2_h })
    }

    /// Centipawns from the side-to-move perspective (file trained on cp/100).
    pub fn eval_cp(&self, b: &Board) -> f32 {
        let pats = pats_of(b.me(), b.opp());
        let mut acc = [0f32; 64];
        for (a, &p) in pats.iter().enumerate() {
            let base = (a * N_PAT + p as usize) * self.acc_h;
            for d in 0..self.acc_h {
                acc[d] += self.emb[base + d];
            }
        }
        let mut h1 = [0f32; 128];
        for i in 0..self.l1_h {
            let mut v = self.b1[i];
            for j in 0..self.acc_h {
                v += self.w1[j * self.l1_h + i] * acc[j];
            }
            let c = v.clamp(0.0, 1.0);
            h1[i] = c;
            h1[self.l1_h + i] = c * c;
        }
        let mut h2 = [0f32; 128];
        for i in 0..self.l2_h {
            let mut v = self.b2[i];
            for j in 0..2 * self.l1_h {
                v += self.w2[j * self.l2_h + i] * h1[j];
            }
            let c = v.clamp(0.0, 1.0);
            h2[i] = c;
            h2[self.l2_h + i] = c * c;
        }
        let mut out = self.bout;
        for j in 0..2 * self.l2_h {
            out += self.wout[j] * h2[j];
        }
        out * 100.0
    }
}

/// TI_TUPLE22=<path> override (experiments/gates); None = untouched eval path.
pub fn global_tuple22() -> Option<&'static Tuple22> {
    static T: std::sync::OnceLock<Option<Tuple22>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let p = std::env::var("TI_TUPLE22").ok()?;
        match std::fs::read(&p).ok().and_then(|d| Tuple22::parse(&d).ok()) {
            Some(x) => Some(x),
            None => {
                eprintln!("[tuple22] TI_TUPLE22={p} unreadable; using legacy eval");
                None
            }
        }
    })
    .as_ref()
}
