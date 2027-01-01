//! Replay the byte LM's mixing stage from a dump written by bytesdump, with variants of how the
//! mixing weights adapt while reading a document (a code-only analogue of in-context learning as
//! fast gradient steps).
//!
//!   replay <dump.bin> [key=value ...]
//!
//! Keys (defaults reproduce bytes3 exactly with lr=0.006):
//!   lr=0.006        learning rate of the two global mixers (slow weights)
//!   freeze=F        stop updating the global mixers and APMs after fraction F of the documents (1 = never)
//!   fast=0          learning rate of per-document fast weights (0 = off); they start at 0 at every document
//!   fctx=1          context of the fast weights: 0 = one set, 1 = bit position (8 sets), 2 = bit x has_vocab (16),
//!                   3 = the global mixer's full context, 4 = bit x previous-byte kind (64)
//!   fdecay=1        multiply fast weights by this after every byte (1 = no decay)
//!   fl2=0           L2 pull of fast weights towards 0 per update
//!   dapm=0          rate of a per-document APM on the final probability (0 = off), weight dapmw
//!   dapmw=0.25
//!   split=0.5,0.75  document fractions: [0,a) warm-up, [a,b) tune, [b,1] test
//!
//! Output: bits per byte on the tune and test document ranges (and warm-up).
use std::fs::File;
use std::io::Read;

const NC: usize = 10;
const NIN: usize = NC + 3; // up to two side inputs plus the bias
const REC: usize = 6 + 8 * NC * 4 + 4;

fn stretch(p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}
fn squash(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

#[derive(Clone)]
struct Apm {
    t: Vec<f64>,
    rate: f64,
}
impl Apm {
    fn new(n: usize, rate: f64) -> Self {
        let mut t = vec![0.0; n * 33];
        for c in 0..n {
            for j in 0..33 {
                t[c * 33 + j] = squash((j as f64 - 16.0) / 2.0);
            }
        }
        Apm { t, rate }
    }
    fn p(&self, pr: f64, c: usize) -> (f64, usize, f64) {
        let s = (stretch(pr) * 2.0 + 16.0).clamp(0.0, 31.999);
        let j = s.floor() as usize;
        let f = s - j as f64;
        let i = c * 33 + j;
        ((1.0 - f) * self.t[i] + f * self.t[i + 1], i, f)
    }
    fn update(&mut self, i: usize, f: f64, bit: f64) {
        self.t[i] += (bit - self.t[i]) * self.rate * (1.0 - f);
        self.t[i + 1] += (bit - self.t[i + 1]) * self.rate * f;
    }
}

fn w0() -> [f64; NIN] {
    let mut w = [0.0; NIN];
    let v = [0.8, 0.15, 0.15, 0.1, 0.1, 0.05, 0.1, 0.05, 0.05, 0.05];
    w[..NC].copy_from_slice(&v);
    w
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut data = Vec::new();
    File::open(&a[1]).unwrap().read_to_end(&mut data).unwrap();
    let n = data.len() / REC;
    // optional side inputs (8 f32 per byte each), e.g. from fuzzside
    let mut sides: Vec<Vec<u8>> = Vec::new();
    for o in &a[2..] {
        if let Some(p) = o.strip_prefix("side=") {
            let mut v = Vec::new();
            File::open(p).unwrap().read_to_end(&mut v).unwrap();
            sides.push(v);
        }
    }
    let ns = sides.len();
    let mut cfg = std::collections::HashMap::new();
    for (k, v) in [("lr", 0.006), ("freeze", 1.0), ("fast", 0.0), ("fctx", 1.0), ("fdecay", 1.0), ("fl2", 0.0), ("dapm", 0.0), ("dapmw", 0.25), ("sa", 0.5), ("sb", 0.75), ("check", 0.0), ("fres", 0.0), ("doclr", 0.0), ("docm2", 1.0), ("lr2", 0.0), ("flr", 0.002), ("sidectx", 0.0)] {
        cfg.insert(k.to_string(), v);
    }
    for o in &a[2..] {
        let (k, v) = o.split_once('=').unwrap();
        if k == "side" {
            continue;
        }
        cfg.insert(k.to_string(), v.parse::<f64>().unwrap());
    }
    // document starts
    let starts: Vec<usize> = (0..n).filter(|&i| data[i * REC + 1] & 1 == 1).collect();
    let nd = starts.len();
    let doc_at = |frac: f64| -> usize { if frac >= 1.0 { n } else { starts[((nd as f64) * frac) as usize] } };
    let (ia, ib) = (doc_at(cfg["sa"]), doc_at(cfg["sb"]));
    let ifreeze = doc_at(cfg["freeze"]);
    let lr = cfg["lr"];
    let fast = cfg["fast"];
    let fctx = cfg["fctx"] as usize;
    let fdecay = cfg["fdecay"];
    let fl2 = cfg["fl2"];
    // sidectx=1: separate weight sets for bytes where the first side input is active (the mixer can then
    // learn how much to trust the side component when it speaks, instead of averaging over silent bytes)
    let sidectx = cfg.get("sidectx").copied().unwrap_or(0.0) > 0.0;
    let mut m1 = vec![w0(); (32 * 64 * 8 * 2 + 64) * 2];
    let mut m2 = vec![w0(); 8 * 256 + 8];
    let mut apm1 = Apm::new(256 * 8, 0.02);
    let mut apm2 = Apm::new(256 * 8, 0.02);
    let nf = match fctx { 0 => 1, 1 => 8, 2 => 16, 3 => m1.len(), _ => 64 };
    let mut f1 = vec![[0f64; NIN]; nf];
    let doclr = cfg["doclr"];
    let (mut d1, mut d2) = (m1.clone(), m2.clone());
    let fres = cfg["fres"] > 0.0;
    // a second pair of mixers with another learning rate; a 3-input final mixer learns how to combine them
    let lr2 = cfg["lr2"];
    let (mut b1, mut b2) = (m1.clone(), m2.clone());
    let mut fm = vec![[1.0f64, 0.0, 0.0]; 8 * 2];
    let flr = cfg["flr"];
    let mut dapm = Apm::new(8 * 256, cfg["dapm"]);
    let dapmw = cfg["dapmw"];
    let (mut sums, mut counts) = ([0f64; 3], [0usize; 3]);
    let mut maxdiff = 0f64;
    for i in 0..n {
        let r = &data[i * REC..(i + 1) * REC];
        let w = r[0];
        let flags = r[1];
        let has_vocab = ((flags >> 1) & 1) as usize;
        let kind = r[2] as usize;
        let c1 = r[3] as usize;
        let mctx = u16::from_le_bytes([r[4], r[5]]) as usize;
        let ref_bits = f32::from_le_bytes([r[REC - 4], r[REC - 3], r[REC - 2], r[REC - 1]]) as f64;
        if flags & 1 == 1 && fast > 0.0 {
            for x in f1.iter_mut() {
                *x = [0.0; NIN];
            }
        }
        if flags & 1 == 1 && doclr > 0.0 {
            d1.copy_from_slice(&m1);
            d2.copy_from_slice(&m2);
        }
        if flags & 1 == 1 && cfg["dapm"] > 0.0 {
            dapm = Apm::new(8 * 256, cfg["dapm"]);
        }
        let learn = i < ifreeze;
        let mut bits = 0f64;
        let mut node = 1usize;
        for bit_i in (0..8).rev() {
            let bit = ((w >> bit_i) & 1) as f64;
            let prefix_val = node - (1 << (7 - bit_i));
            let mut inp = [0f64; NIN];
            let o = 6 + (7 - bit_i) * NC * 4;
            for k in 0..NC {
                inp[k] = f32::from_le_bytes([r[o + 4 * k], r[o + 4 * k + 1], r[o + 4 * k + 2], r[o + 4 * k + 3]]) as f64;
            }
            for (si, sd) in sides.iter().enumerate() {
                let o2 = i * 32 + (7 - bit_i) * 4;
                inp[NC + si] = if o2 + 4 <= sd.len() { f32::from_le_bytes([sd[o2], sd[o2 + 1], sd[o2 + 2], sd[o2 + 3]]) as f64 } else { 0.0 };
            }
            inp[NC + ns] = 0.3;
            let side_on = ns > 0 && inp[NC] != 0.0;
            let ci = (mctx * 8 + (7 - bit_i)) * 2 + has_vocab + if sidectx && side_on { 32 * 64 * 8 * 2 + 64 } else { 0 };
            let c2 = kind * 256 + node;
            let fi = match fctx { 0 => 0, 1 => 7 - bit_i, 2 => (7 - bit_i) * 2 + has_vocab, 3 => ci, _ => (7 - bit_i) * 8 + kind };
            let (s1, s2): (f64, f64) = ((0..NIN).map(|k| m1[ci][k] * inp[k]).sum(), (0..NIN).map(|k| m2[c2][k] * inp[k]).sum());
            let (dot1, dot2) = if doclr > 0.0 {
                ((0..NIN).map(|k| d1[ci][k] * inp[k]).sum::<f64>(), if cfg["docm2"] > 0.0 { (0..NIN).map(|k| d2[c2][k] * inp[k]).sum::<f64>() } else { s2 })
            } else { (s1, s2) };
            let dotf: f64 = if fast > 0.0 { (0..NIN).map(|k| f1[fi][k] * inp[k]).sum() } else { 0.0 };
            let (p1, p2) = if fres { (squash(s1), squash(s2)) } else if doclr > 0.0 { (squash(s1), squash(s2)) } else { (squash(dot1 + dotf), squash(dot2 + dotf)) };
            let mut pm = squash(0.5 * (dot1 + dot2) + dotf);
            let mut lr2info = (0f64, 0f64, 0usize);
            if lr2 > 0.0 {
                let e1: f64 = (0..NIN).map(|k| b1[ci][k] * inp[k]).sum();
                let e2: f64 = (0..NIN).map(|k| b2[c2][k] * inp[k]).sum();
                let (xa, xb) = (0.5 * (dot1 + dot2), 0.5 * (e1 + e2));
                let fi2 = (7 - bit_i) * 2 + has_vocab;
                let z = fm[fi2][0] * xa + fm[fi2][1] * xb + fm[fi2][2];
                pm = squash(z);
                lr2info = (e1, e2, fi2);
                let err = bit - pm;
                fm[fi2][0] += flr * err * xa;
                fm[fi2][1] += flr * err * xb;
                fm[fi2][2] += flr * err * 0.3;
                let (qa, qb) = (squash(e1), squash(e2));
                for k in 0..NIN {
                    b1[ci][k] += lr2 * (bit - qa) * inp[k];
                    b2[c2][k] += lr2 * (bit - qb) * inp[k];
                }
            }
            let _ = lr2info;
            let (pa, ia1, fa) = apm1.p(pm, prefix_val | ((7 - bit_i) << 8));
            let (pb, ib1, fb) = apm2.p(pm, c1 * 8 + (7 - bit_i));
            let mut pf = 0.5 * pm + 0.25 * pa + 0.25 * pb;
            let mut dinfo = (0usize, 0f64);
            if cfg["dapm"] > 0.0 {
                let (pd, id, fd) = dapm.p(pf.clamp(1e-6, 1.0 - 1e-6), (7 - bit_i) * 256 + prefix_val.min(255));
                pf = (1.0 - dapmw) * pf + dapmw * pd;
                dinfo = (id, fd);
            }
            let pf = pf.clamp(1e-6, 1.0 - 1e-6);
            bits -= if bit == 1.0 { pf.log2() } else { (1.0 - pf).log2() };
            if learn {
                let (e1, e2) = (bit - p1, bit - p2);
                for k in 0..NIN {
                    m1[ci][k] += lr * e1 * inp[k];
                    m2[c2][k] += lr * e2 * inp[k];
                }
                apm1.update(ia1, fa, bit);
                apm2.update(ib1, fb, bit);
            }
            if doclr > 0.0 {
                let (q1, q2) = (squash(dot1), squash(dot2));
                for k in 0..NIN {
                    d1[ci][k] += doclr * (bit - q1) * inp[k];
                    if cfg["docm2"] > 0.0 { d2[c2][k] += doclr * (bit - q2) * inp[k]; }
                }
            }
            if fast > 0.0 {
                let ef = bit - pm;
                for k in 0..NIN {
                    f1[fi][k] = f1[fi][k] * (1.0 - fl2) + fast * ef * inp[k];
                }
            }
            if cfg["dapm"] > 0.0 {
                dapm.update(dinfo.0, dinfo.1, bit);
            }
            node = node * 2 + bit as usize;
        }
        if fast > 0.0 && fdecay < 1.0 {
            for x in f1.iter_mut() {
                for k in 0..NIN {
                    x[k] *= fdecay;
                }
            }
        }
        if cfg["check"] > 0.0 {
            maxdiff = maxdiff.max((bits - ref_bits).abs());
        }
        let s = if i < ia { 0 } else if i < ib { 1 } else { 2 };
        sums[s] += bits;
        counts[s] += 1;
    }
    let bpb = |s: usize| sums[s] / counts[s].max(1) as f64;
    let opts: Vec<String> = a[2..].to_vec();
    println!(
        "warm {:.5} ({}) tune {:.5} ({}) test {:.5} ({}) docs {} | {}{}",
        bpb(0), counts[0], bpb(1), counts[1], bpb(2), counts[2], nd, opts.join(" "),
        if cfg["check"] > 0.0 { format!(" | max |bits-ref| {:.2e}", maxdiff) } else { String::new() }
    );
}
