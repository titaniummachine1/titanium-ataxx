//! Tuple32 eval (TPOL32 file): BorderD4 3x3 tuple embeddings summed over all
//! 49 squares -> hidden dot -> scalar cp. Loaded only via TI_TUPLE32 env /
//! --tuple32 flag (hub gate A/B + experiments); takes precedence over D991
//! and the native HCE fallback when present.

use crate::board::Board;
use crate::pat3::{self, BORDER_D4_TOTAL};

pub struct Tuple32 {
    emb: Vec<f32>, // [id * hidden + d], dequantized
    w: Vec<f32>,
    b: f32,
    hidden: usize,
}

impl Tuple32 {
    pub fn parse(d: &[u8]) -> Result<Self, String> {
        if d.len() < 14 || &d[..6] != b"TPOL32" {
            return Err("not a TPOL32 file".into());
        }
        let hidden = u32::from_le_bytes(d[6..10].try_into().unwrap()) as usize;
        if hidden == 0 || hidden > 64 {
            return Err(format!("TPOL32 hidden {hidden} out of range"));
        }
        let scale = f32::from_le_bytes(d[10..14].try_into().unwrap());
        let want = 14 + BORDER_D4_TOTAL * hidden + 4 * hidden + 4;
        if d.len() != want {
            return Err(format!("TPOL32 has {} bytes, expected {want}", d.len()));
        }
        let emb: Vec<f32> = d[14..14 + BORDER_D4_TOTAL * hidden].iter().map(|&x| x as i8 as f32 * scale).collect();
        let mut p = 14 + BORDER_D4_TOTAL * hidden;
        let mut w = Vec::with_capacity(hidden);
        for _ in 0..hidden {
            w.push(f32::from_le_bytes(d[p..p + 4].try_into().unwrap()));
            p += 4;
        }
        let b = f32::from_le_bytes(d[p..p + 4].try_into().unwrap());
        Ok(Tuple32 { emb, w, b, hidden })
    }

    /// Centipawns from the side-to-move perspective (file trained on cp/100).
    pub fn eval_cp(&self, b: &Board) -> f32 {
        let mut ids = [0u16; 49];
        pat3::extract_49_border_d4(b.me(), b.opp(), &mut ids);
        let mut acc = [0f32; 64];
        for &id in ids.iter() {
            let base = id as usize * self.hidden;
            for d in 0..self.hidden {
                acc[d] += self.emb[base + d];
            }
        }
        let out: f32 = acc[..self.hidden].iter().zip(self.w.iter()).map(|(a, w)| a * w).sum::<f32>() + self.b;
        out * 100.0
    }
}

/// TI_TUPLE32=<path> override (experiments/gates); None = untouched eval path.
pub fn global_tuple32() -> Option<&'static Tuple32> {
    static T: std::sync::OnceLock<Option<Tuple32>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let p = std::env::var("TI_TUPLE32").ok()?;
        match std::fs::read(&p).ok().and_then(|d| Tuple32::parse(&d).ok()) {
            Some(x) => Some(x),
            None => {
                eprintln!("[tuple32] TI_TUPLE32={p} unreadable; using legacy eval");
                None
            }
        }
    })
    .as_ref()
}
