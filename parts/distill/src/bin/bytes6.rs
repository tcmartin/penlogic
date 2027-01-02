//! bytes6: (option lr2: mixer rate while a non-wiki side table leads the gate; default = lr)
//! bytes5 plus precomputed per-bit mixer inputs (env FUZZ_WARM=a.bin,b.bin and FUZZ_EVAL=a.bin,b.bin,
//! from fuzzside: word-level exact / fuzzy induction, 8 f32 stretches per byte, 0 when silent). Without them it is bytes5.
//!
//! bytes5: bytes4a with several side tables (env SIDES=a.bin,b.bin,...), one per domain, routed by a gate.
//! Each table refines the main n-gram distribution; the gate mixes them with weights exp(-gk * L_i), where L_i
//! is table i's recent coding cost in this document (decay gd per byte, reset at each document start). The
//! mixture is one mixer input. With one table this is exactly bytes4a.
//!
//! bytes4a: like bytes4 but the side table enters as one mixer input (the refined distribution only).
//! bytes4 = bytes3 (nonneural-lm/ngram) plus one optional side table of next-byte weights (env SIDE=path,
//! built by softtab: plain counts or teacher soft targets). It adds two mixer inputs: the main n-gram
//! distribution refined by the side table's orders (Witten-Bell style, strength sb), and the side table's
//! highest order on its own. Without SIDE both inputs equal the main n-gram distribution.
//! Everything else is bytes3 unchanged.
//!
//! Byte-level predictor v2: full 256-way distributions from several code components, combined
//! bit by bit with context-selected online logistic mixing (PAQ style) and a final calibration stage.
//!
//!   bytes2 <train.txt> <sa.u32> <warmup.txt> <eval.txt> <bits.f32|-> [key=value ...]
//!
//! The warmup file (validation) is run first so the mixer weights start trained; then the eval
//! file is scored. Only bytes already seen are ever used to predict the next one.
//!
//! Components (motivated by measurements of Qwen3.5-0.8B in ../mechanisms/FINDINGS.md):
//!   0 ngram   unbounded-context counts over the training text (suffix array), interpolated
//!   1 match5  copy the byte that followed the last occurrence of the previous 5+ bytes (induction)
//!   2 match16 the same with 16+ bytes
//!   3 vocab_f document vocabulary completion, fast decay (recent words)
//!   4 vocab_s document vocabulary completion, slow decay (whole document)
//!   5 order2  adaptive order-2 byte counts inside the document

use memmap2::Mmap;
use rustc_hash::FxHashMap;
use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufWriter, Write};

fn map(path: &str) -> Mmap {
    let f = File::open(path).expect(path);
    unsafe { Mmap::map(&f).unwrap() }
}

type Dist = [f64; 256];

/// Compressed statistics built by hashlm: exact order-1/2 counts plus hashed tables for longer contexts.
struct Ix<'a> {
    c1: &'a [u32],
    c2: &'a [u32],
    pre: distill::Pre,
    base: Vec<u64>,
    bits: u32,
}

const ORDERS: [usize; 10] = [1, 2, 3, 4, 6, 8, 11, 14, 18, 24];
fn keep(k: usize) -> usize {
    match k { 3 => 24, 4 => 16, 6 => 12, 8 => 8, _ => 6 }
}
fn slot_size(k: usize) -> usize {
    6 + keep(k) * 3
}
fn slots_log2(k: usize, bits: u32) -> u32 {
    if k == 3 { bits - 1 } else { bits }
}

#[inline]
fn mixh(h: u64, k: usize) -> u64 {
    let mut x = h ^ (k as u64).wrapping_mul(0x9E3779B97F4A7C15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

impl<'a> Ix<'a> {
    /// Next-byte counts after the last k bytes of ctx, plus an estimate of unseen distinct bytes.
    fn counts(&self, ctx: &[u8], k: usize) -> (Vec<(u8, u32)>, u32) {
        let w = &ctx[ctx.len() - k..];
        if k == 1 {
            let row = &self.c1[w[0] as usize * 256..w[0] as usize * 256 + 256];
            return ((0..256).filter(|&b| row[b] > 0).map(|b| (b as u8, row[b])).collect(), 0);
        }
        if k == 2 {
            let c = ((w[0] as usize) << 8) | w[1] as usize;
            let row = &self.c2[c * 256..c * 256 + 256];
            return ((0..256).filter(|&b| row[b] > 0).map(|b| (b as u8, row[b])).collect(), 0);
        }
        let ti = ORDERS.iter().position(|&o| o == k).unwrap() - 2;
        let mut h: u64 = 0;
        for &b in w {
            h = h.wrapping_mul(0x100000001b3).wrapping_add(b as u64 + 1);
        }
        let mx = mixh(h, k);
        let ns = 1usize << slots_log2(k, self.bits);
        let ss = slot_size(k);
        let idx = (mx as usize) & (ns - 1);
        let slot = self.pre.get(self.base[ti] + (idx * ss) as u64, ss);
        if u16::from_le_bytes([slot[0], slot[1]]) != (mx >> 48) as u16 {
            return (Vec::new(), 0);
        }
        let total = u16::from_le_bytes([slot[2], slot[3]]) as u32;
        let mut out: Vec<(u8, u32)> = Vec::new();
        let mut kept = 0u32;
        for e in 0..keep(k) {
            let o = 6 + e * 3;
            let n = u16::from_le_bytes([slot[o + 1], slot[o + 2]]) as u32;
            if n > 0 {
                out.push((slot[o], n));
                kept += n;
            }
        }
        // mass of continuations the table could not keep
        let lost = total.saturating_sub(kept);
        (out, lost)
    }

    fn dist(&mut self, ctx: &[u8], base: &Dist, _maxk: usize, disc: &[f64; 3]) -> (Dist, usize, [Dist; 3], f64) {
        let mut p = *base;
        let ml = |cnt: &Vec<(u8, u32)>, base: &Dist| -> Dist {
            let c: f64 = cnt.iter().map(|&(_, n)| n as f64).sum();
            let mut d = [0f64; 256];
            for b in 0..256 {
                d[b] = 0.4 * base[b] / (c + 0.4);
            }
            for &(b, n) in cnt {
                d[b as usize] += n as f64 / (c + 0.4);
            }
            d
        };
        let mut extra = [*base; 3];
        let (mut order, mut top_c) = (0usize, 0f64);
        let mut prev: Vec<(u8, u32)> = Vec::new();
        for &k in ORDERS.iter() {
            if k > ctx.len() {
                break;
            }
            let (cnt, lost) = self.counts(ctx, k);
            let seen: f64 = cnt.iter().map(|&(_, n)| n as f64).sum();
            if seen == 0.0 {
                break;
            }
            let c = seen + lost as f64;
            order = k;
            top_c = c;
            if k == 3 {
                extra[1] = ml(&cnt, base);
            }
            if k == 6 {
                extra[2] = ml(&cnt, base);
            }
            extra[0] = ml(&cnt, base);
            if cnt == prev {
                continue;
            }
            prev = cnt.clone();
            let mut removed = lost as f64;
            let mut q = [0f64; 256];
            for &(b, n) in &cnt {
                let n = n as f64;
                let d = if n == 1.0 { disc[0] } else if n == 2.0 { disc[1] } else { disc[2] };
                q[b as usize] = (n - d) / c;
                removed += d;
            }
            let g = removed / c;
            for b in 0..256 {
                p[b] = q[b] + g * p[b];
            }
        }
        (p, order, extra, top_c)
    }
}

struct Matcher {
    minlen: usize,
    table: FxHashMap<u64, usize>,
    ptr: usize,
    len: usize,
}
impl Matcher {
    fn new(minlen: usize) -> Self {
        Matcher { minlen, table: FxHashMap::default(), ptr: 0, len: 0 }
    }
    fn reset(&mut self) {
        self.table.clear();
        self.len = 0;
    }
    fn predicted(&self, buf: &[u8]) -> Option<(u8, usize)> {
        if self.len > 0 && self.ptr < buf.len() { Some((buf[self.ptr], self.len)) } else { None }
    }
    fn update(&mut self, buf: &[u8]) {
        let i = buf.len() - 1;
        if self.len > 0 && self.ptr < i && buf[self.ptr] == buf[i] {
            self.len += 1;
            self.ptr += 1;
        } else {
            self.len = 0;
        }
        let end = buf.len();
        if end >= self.minlen {
            let mut h: u64 = 0xcbf29ce484222325;
            for &x in &buf[end - self.minlen..end] {
                h = (h ^ x as u64).wrapping_mul(0x100000001b3);
            }
            if self.len == 0 {
                if let Some(&p) = self.table.get(&h) {
                    let mut m = 0;
                    while m < 400 && p > m && end > m + 1 && buf[p - 1 - m] == buf[end - 1 - m] {
                        m += 1;
                    }
                    if m >= self.minlen {
                        self.len = m;
                        self.ptr = p;
                    }
                }
            }
            self.table.insert(h, end);
        }
    }
}

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b >= 128
}

/// Words used so far in the document, with recency-decayed weights.
struct Vocab {
    words: FxHashMap<Vec<u8>, f64>,
    decay: f64,
    clock: f64,
}
impl Vocab {
    fn new(decay: f64) -> Self {
        Vocab { words: FxHashMap::default(), decay, clock: 0.0 }
    }
    fn add(&mut self, w: &[u8]) {
        if w.len() < 2 {
            return;
        }
        self.clock += 1.0;
        // weights are stored as log-time stamps; value = sum of exp(decay*(t - now)) approximated by recency
        let e = self.words.entry(w.to_vec()).or_insert(f64::NEG_INFINITY);
        let now = self.clock * self.decay;
        *e = if e.is_finite() { now + (1.0 + (*e - now).exp()).ln() } else { now };
    }
    /// Distribution over the next byte given the current word prefix (None if no candidates).
    fn dist(&self, prefix: &[u8]) -> Option<(Dist, f64)> {
        if prefix.is_empty() {
            return None;
        }
        let now = self.clock * self.decay;
        let mut d = [0f64; 256];
        let mut tot = 0.0;
        for (w, &lw) in &self.words {
            if w.len() >= prefix.len() && w.starts_with(prefix) {
                let wt = (lw - now).exp();
                let nb = if w.len() > prefix.len() { w[prefix.len()] } else { b' ' };
                d[nb as usize] += wt;
                tot += wt;
            }
        }
        if tot <= 0.0 {
            return None;
        }
        for x in d.iter_mut() {
            *x = 0.98 * *x / tot + 0.02 / 256.0;
        }
        Some((d, tot))
    }
}

/// Semantic cache: words related (in the models' embeddings) to words used so far in the document.
struct Related {
    nb: FxHashMap<Vec<u8>, Vec<(Vec<u8>, f64)>>,
    act: Vocab,
}
impl Related {
    fn load(path: &str, decay: f64) -> Self {
        let mut nb = FxHashMap::default();
        if let Ok(text) = std::fs::read_to_string(path) {
            for line in text.lines() {
                let (w, rest) = line.split_once('\t').unwrap();
                let v: Vec<(Vec<u8>, f64)> = rest.split(' ').filter_map(|x| x.rsplit_once(':')).map(|(a, b)| (a.as_bytes().to_vec(), b.parse().unwrap_or(0.0))).collect();
                nb.insert(w.as_bytes().to_vec(), v);
            }
        }
        Related { nb, act: Vocab::new(decay) }
    }
    fn add(&mut self, w: &[u8]) {
        let lw = w.to_ascii_lowercase();
        if let Some(list) = self.nb.get(&lw) {
            for (v, s) in list.clone() {
                if s >= 0.15 {
                    self.act.add(&v);
                }
            }
        }
    }
    fn dist(&self, prefix: &[u8]) -> Option<(Dist, f64)> {
        // words are stored lowercase; match the prefix case-insensitively and keep its first-letter case
        if prefix.is_empty() {
            return None;
        }
        let lp = prefix.to_ascii_lowercase();
        self.act.dist(&lp)
    }
}

#[inline]
fn stretch(p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}
#[inline]
fn squash(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

const NC: usize = 11;
const NF: usize = 2;
const NIN: usize = NC + 1 + NF;

#[derive(Clone)]
struct Mixer {
    w: Vec<[f64; NIN]>,
    lr: f64,
}
impl Mixer {
    fn new(nctx: usize, lr: f64) -> Self {
        let mut w0 = [0.0; NIN];
        w0[0] = 0.8;
        w0[1] = 0.15;
        w0[2] = 0.15;
        w0[3] = 0.1;
        w0[4] = 0.1;
        w0[5] = 0.05;
        w0[6] = 0.1;
        w0[7] = 0.05;
        w0[8] = 0.05;
        w0[9] = 0.05;
        w0[10] = 0.05;
        Mixer { w: vec![w0; nctx], lr }
    }
}

/// Adaptive probability map (secondary estimation) on a context.
#[derive(Clone)]
struct Apm {
    t: Vec<f64>,
    rate: f64,
}
impl Apm {
    fn new(n: usize) -> Self {
        let mut t = vec![0.0; n * 33];
        for c in 0..n {
            for j in 0..33 {
                t[c * 33 + j] = squash((j as f64 - 16.0) / 2.0);
            }
        }
        Apm { t, rate: 0.02 }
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

struct Side {
    t: distill::Pre,
    bits: u32,
    beta: f64,
    tmp: Vec<(u8, u32)>,
}
impl Side {
    /// (main distribution refined by every side order present, highest side order alone)
    fn dists(&mut self, ctx: &[u8], pn: &Dist) -> (Dist, Dist) {
        let mut p = *pn;
        let mut top = *pn;
        for (ti, &k) in distill::SIDE_ORDERS.iter().enumerate() {
            if k > ctx.len() {
                break;
            }
            let total = distill::lookup_pre(&self.t, self.bits, ti, ctx, k, &mut self.tmp);
            if total == 0 {
                continue;
            }
            let u = distill::UNIT as f64;
            let kept: f64 = self.tmp.iter().map(|x| x.1 as f64).sum::<f64>() / u;
            let tot = (total as f64 / u).max(kept);
            let lost = tot - kept;
            let mut q = [0f64; 256];
            for b in 0..256 {
                q[b] = (lost + self.beta) * p[b] / (tot + self.beta);
            }
            let mut t = [0f64; 256];
            for b in 0..256 {
                t[b] = (lost + 0.4) * pn[b] / (tot + 0.4);
            }
            for &(b, w) in &self.tmp {
                q[b as usize] += w as f64 / u / (tot + self.beta);
                t[b as usize] += w as f64 / u / (tot + 0.4);
            }
            p = q;
            top = t;
        }
        (p, top)
    }
}

struct Model<'a> {
    ix: Ix<'a>,
    sides: Vec<Side>,
    fz: [Vec<Vec<f32>>; 2],
    cur_lr: f64,
    lr1: f64,
    lr2: f64,
    phase: usize,
    pos: usize,
    gate_l: Vec<f64>,
    gate_last: Vec<Dist>,
    gk: f64,
    gd: f64,
    mixer2: Mixer,
    base: Dist,
    disc: [f64; 3],
    maxk: usize,
    m5: Matcher,
    m16: Matcher,
    vf: Vocab,
    vs: Vocab,
    rel: Related,
    o2: FxHashMap<u16, [u32; 256]>,
    mixer: Mixer,
    apm1: Apm,
    apm2: Apm,
    conf5: [(f64, f64); 64],
    conf16: [(f64, f64); 64],
    solo: [f64; NC],
}

fn lbucket(l: usize) -> usize {
    match l { 0 => 0, 1..=7 => 1, 8..=11 => 2, 12..=15 => 3, 16..=23 => 4, 24..=31 => 5, 32..=63 => 6, _ => 7 }
}

impl<'a> Model<'a> {
    fn reset_doc(&mut self) {
        self.m5.reset();
        self.m16.reset();
        self.vf = Vocab::new(self.vf.decay);
        self.vs = Vocab::new(self.vs.decay);
        self.rel.act = Vocab::new(self.rel.act.decay);
        self.o2.clear();
        for l in self.gate_l.iter_mut() {
            *l = 0.0;
        }
    }

    /// Bits needed to code byte w after `buf` (the document so far), then learn from it.
    fn code(&mut self, buf: &[u8], w: u8) -> f64 {
        let i = buf.len();
        let ctx = &buf[i.saturating_sub(self.maxk)..];
        let (pn, order, extra, top_c) = self.ix.dist(ctx, &self.base, self.maxk, &self.disc);
        let mut comps: Vec<Dist> = Vec::with_capacity(NC);
        comps.push(pn);
        // match models -> distributions using measured confidence per match length
        let mut mlen = [0usize; 2];
        for (k, (m, conf)) in [(&self.m5, &self.conf5), (&self.m16, &self.conf16)].iter().enumerate() {
            let mut d = [1.0 / 256.0; 256];
            if let Some((b, l)) = m.predicted(buf) {
                let (h, n) = conf[l.min(63)];
                let q = (h + 1.0) / (n + 2.0);
                d = [(1.0 - q) / 255.0; 256];
                d[b as usize] = q;
                mlen[k] = l;
            }
            comps.push(d);
        }
        // document vocabulary completion
        let wstart = buf.iter().rposition(|&b| !is_word(b)).map(|p| p + 1).unwrap_or(0);
        let prefix = &buf[wstart..];
        for v in [&self.vf, &self.vs] {
            comps.push(v.dist(prefix).map(|x| x.0).unwrap_or([1.0 / 256.0; 256]));
        }
        comps.push(self.rel.dist(prefix).map(|x| x.0).unwrap_or([1.0 / 256.0; 256]));
        let has_vocab = !prefix.is_empty() && self.vs.dist(prefix).is_some();
        // adaptive order-2 counts within the document
        let key = if i >= 2 { ((buf[i - 2] as u16) << 8) | buf[i - 1] as u16 } else { 0 };
        let mut d2 = [1.0 / 256.0; 256];
        if let Some(c) = self.o2.get(&key) {
            let tot: f64 = c.iter().map(|&x| x as f64).sum();
            for b in 0..256 {
                d2[b] = (c[b] as f64 + 0.02) / (tot + 0.02 * 256.0);
            }
        }
        comps.push(d2);
        comps.push(extra[0]);
        comps.push(extra[1]);
        comps.push(extra[2]);
        let sa = if self.sides.is_empty() {
            pn
        } else {
            let lmin = self.gate_l.iter().cloned().fold(f64::INFINITY, f64::min);
            let ws: Vec<f64> = self.gate_l.iter().map(|&l| (-(l - lmin) * self.gk).exp()).collect();
            // domain-dependent mixer rate: table 0 is the wiki table; when another table leads, use lr2
            let lead = (0..ws.len()).fold(0, |m, k| if ws[k] > ws[m] { k } else { m });
            self.cur_lr = if lead == 0 { self.lr1 } else { self.lr2 };
            let wt: f64 = ws.iter().sum();
            let mut m = [0f64; 256];
            for (k, sd) in self.sides.iter_mut().enumerate() {
                let (d, _) = sd.dists(ctx, &pn);
                for b in 0..256 {
                    m[b] += ws[k] / wt * d[b];
                }
                self.gate_last[k] = d;
            }
            m
        };
        comps.push(sa);

        for (c, d) in comps.iter().enumerate() {
            self.solo[c] -= d[w as usize].max(1e-12).log2();
        }
        // ---- bitwise mixing, most significant bit first
        let ob = match order { 0..=2 => 0, 3..=4 => 1, 5..=6 => 2, 7..=9 => 3, 10..=13 => 4, 14..=19 => 5, 20..=29 => 6, _ => 7 };
        let cb = if top_c <= 1.0 { 0 } else if top_c <= 3.0 { 1 } else if top_c <= 10.0 { 2 } else { 3 };
        let mctx = (ob * 4 + cb) * 64 + lbucket(mlen[0]) * 8 + lbucket(mlen[1]);
        let mut bits = 0f64;
        let mut node = 1usize; // binary tree node over the byte
        for bit_i in (0..8).rev() {
            let bit = ((w >> bit_i) & 1) as f64;
            // P(bit=1 | bits so far) per component
            let lo = (node << (bit_i + 1)) - 256; // first byte value under this node... computed below
            let _ = lo;
            let prefix_val = node - (1 << (7 - bit_i)); // value of decided high bits
            let shift = bit_i + 1;
            let start = prefix_val << shift;
            let half = 1usize << bit_i;
            let mut inputs = [0f64; NIN];
            for (c, d) in comps.iter().enumerate() {
                let p0: f64 = d[start..start + half].iter().sum();
                let p1: f64 = d[start + half..start + 2 * half].iter().sum();
                inputs[c] = stretch(p1 / (p0 + p1).max(1e-300));
            }
            inputs[NC] = 0.3; // bias
            for f in 0..self.fz[self.phase].len() {
                inputs[NC + 1 + f] = self.fz[self.phase][f][self.pos * 8 + (7 - bit_i)] as f64;
            }
            let ci = (mctx * 8 + (7 - bit_i)) * 2 + has_vocab as usize;
            let kind = if i == 0 { 0 } else { let b = buf[i - 1]; if b.is_ascii_lowercase() { 1 } else if b.is_ascii_uppercase() { 2 } else if b.is_ascii_digit() { 3 } else if b == b' ' { 4 } else if b == b'\n' { 5 } else if b >= 128 { 6 } else { 7 } };
            let c2 = kind * 256 + node;
            let wts = &mut self.mixer.w[ci];
            let dot1: f64 = (0..NIN).map(|k| wts[k] * inputs[k]).sum();
            let w2 = &mut self.mixer2.w[c2];
            let dot2: f64 = (0..NIN).map(|k| w2[k] * inputs[k]).sum();
            let p1 = squash(dot1);
            let p2 = squash(dot2);
            let pm = squash(0.5 * (dot1 + dot2));
            let (pa, ia, fa) = self.apm1.p(pm, (prefix_val as usize) | ((7 - bit_i) << 8));
            let c1 = if i >= 1 { buf[i - 1] as usize } else { 0 };
            let (pb, ib, fb) = self.apm2.p(pm, c1 * 8 + (7 - bit_i));
            let pf = (0.5 * pm + 0.25 * pa + 0.25 * pb).clamp(1e-6, 1.0 - 1e-6);
            bits -= if bit == 1.0 { pf.log2() } else { (1.0 - pf).log2() };
            // learn: each weight set is trained on its own prediction
            let (e1, e2) = (bit - p1, bit - p2);
            let wts = &mut self.mixer.w[ci];
            for k in 0..NIN {
                wts[k] += self.cur_lr * e1 * inputs[k];
            }
            let w2 = &mut self.mixer2.w[c2];
            for k in 0..NIN {
                w2[k] += self.cur_lr * e2 * inputs[k];
            }
            self.apm1.update(ia, fa, bit);
            self.apm2.update(ib, fb, bit);
            node = node * 2 + bit as usize;
        }
        // ---- update components with the true byte
        for (m, conf) in [(&self.m5, &mut self.conf5), (&self.m16, &mut self.conf16)] {
            if let Some((b, l)) = m.predicted(buf) {
                let e = &mut conf[l.min(63)];
                e.0 += (b == w) as u8 as f64;
                e.1 += 1.0;
            }
        }
        self.o2.entry(key).or_insert([0u32; 256])[w as usize] += 1;
        for k in 0..self.sides.len() {
            self.gate_l[k] = self.gate_l[k] * self.gd - self.gate_last[k][w as usize].max(1e-12).log2();
        }
        bits
    }

    fn after(&mut self, buf: &[u8]) {
        self.m5.update(buf);
        self.m16.update(buf);
        let i = buf.len() - 1;
        if !is_word(buf[i]) && i > 0 && is_word(buf[i - 1]) {
            let ws = buf[..i].iter().rposition(|&b| !is_word(b)).map(|p| p + 1).unwrap_or(0);
            let word = buf[ws..i].to_vec();
            self.vf.add(&word);
            self.vs.add(&word);
            self.rel.add(&word);
        }
    }
}

/// Split text into documents at top-level WikiText headings (" = Title = ").
fn docs(text: &[u8]) -> Vec<(usize, usize)> {
    let mut starts = vec![0usize];
    let mut i = 0;
    while i < text.len() {
        if (i == 0 || text[i - 1] == b'\n') && text[i..].starts_with(b" = ") && !text[i..].starts_with(b" = =") {
            if i > 0 {
                starts.push(i);
            }
        }
        match text[i..].iter().position(|&b| b == b'\n') {
            Some(p) => i += p + 1,
            None => break,
        }
    }
    starts.dedup();
    let mut out = Vec::new();
    for k in 0..starts.len() {
        let e = if k + 1 < starts.len() { starts[k + 1] } else { text.len() };
        out.push((starts[k], e));
    }
    out
}

fn run(model: &mut Model, text: &[u8], limit: usize, dump: &mut Option<BufWriter<File>>, label: &str) -> (f64, usize) {
    let t0 = std::time::Instant::now();
    let (mut bits, mut n) = (0f64, 0usize);
    for (s, e) in docs(text) {
        model.reset_doc();
        let doc = &text[s..e];
        let mut buf: Vec<u8> = Vec::with_capacity(doc.len());
        for (j, &b) in doc.iter().enumerate() {
            if n >= limit {
                return (bits, n);
            }
            model.pos = s + j;
            let x = model.code(&buf, b);
            bits += x;
            n += 1;
            if let Some(o) = dump.as_mut() {
                o.write_all(&(x as f32).to_le_bytes()).unwrap();
            }
            buf.push(b);
            model.after(&buf);
            if n % 200_000 == 0 {
                eprintln!("{label} {n} {:.4} bpb {:.0}s", bits / n as f64, t0.elapsed().as_secs_f64());
            }
        }
    }
    (bits, n)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut cfg: FxHashMap<String, f64> = FxHashMap::default();
    for (k, v) in [("d1", 0.6), ("d2", 0.85), ("d3", 0.95), ("maxk", 40.0), ("lr", 0.002), ("limit", 1e12), ("warm", 1e12), ("fast", 0.3), ("slow", 0.003), ("sb", 1.0), ("gk", 0.3), ("gd", 0.995), ("lr2", -1.0)] {
        cfg.insert(k.into(), v);
    }
    for o in &a[6..] {
        let (k, v) = o.split_once('=').unwrap();
        cfg.insert(k.into(), v.parse().unwrap());
    }
    // a[1]: text used only for the order-0 byte frequencies; a[2]: tables file from hashlm
    let tm = map(&a[1]);
    let tpath = a[2].clone();
    let tlen = std::fs::metadata(&tpath).unwrap().len() as usize;
    let o1 = 256 * 256 * 4;
    let o2 = 65536 * 256 * 4;
    // find the bits setting that matches the file size
    let bits = (16..32u32).find(|&bt| o1 + o2 + ORDERS[2..].iter().map(|&k| (1usize << slots_log2(k, bt)) * slot_size(k)).sum::<usize>() == tlen).expect("table size");
    let low = {
        use std::os::unix::fs::FileExt;
        let mut v = vec![0u32; (o1 + o2) / 4];
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, o1 + o2) };
        File::open(&tpath).unwrap().read_exact_at(bytes, 0).unwrap();
        v
    };
    let c1 = &low[..256 * 256];
    let c2 = &low[256 * 256..];
    let mut tbase: Vec<u64> = Vec::new();
    let mut off = o1 + o2;
    for &k in &ORDERS[2..] {
        tbase.push(off as u64);
        off += (1usize << slots_log2(k, bits)) * slot_size(k);
    }
    let warm = map(&a[3]);
    let ev = if a[4].ends_with(".jsonl") { map(&a[3]) } else { map(&a[4]) };
    let maxk_pre = cfg["maxk"] as usize;
    let mut offs: Vec<u64> = Vec::new();
    let mut soffs: Vec<u64> = Vec::new();
    let spaths: Vec<String> = std::env::var("SIDES").map(|v| v.split(',').filter(|x| !x.is_empty()).map(|x| x.to_string()).collect()).unwrap_or_default();
    let sbitv: Vec<u32> = spaths.iter().map(|p| distill::bits_for(std::fs::metadata(p).unwrap().len() as usize)).collect();
    let mut soffv: Vec<Vec<u64>> = vec![Vec::new(); spaths.len()];
    for text in [&warm[..], &ev[..]] {
        for (s, e) in docs(text) {
            let doc = &text[s..e];
            for i in 0..doc.len() {
                let ctx = &doc[i.saturating_sub(maxk_pre)..i];
                for (ti, &k) in ORDERS[2..].iter().enumerate() {
                    if k > ctx.len() {
                        break;
                    }
                    let w = &ctx[ctx.len() - k..];
                    let mut h: u64 = 0;
                    for &b in w {
                        h = h.wrapping_mul(0x100000001b3).wrapping_add(b as u64 + 1);
                    }
                    let idx = (mixh(h, k) as usize) & ((1usize << slots_log2(k, bits)) - 1);
                    offs.push(tbase[ti] + (idx * slot_size(k)) as u64);
                }
                for (k, &sb) in sbitv.iter().enumerate() {
                    distill::side_offsets(ctx, sb, &mut soffv[k]);
                }
            }
        }
    }
    let tb2 = tbase.clone();
    let pre = distill::Pre::build(&tpath, offs, move |o| {
        let ti = tb2.iter().rposition(|&b| b <= o).unwrap();
        slot_size(ORDERS[ti + 2])
    });
    let side_pre: Vec<distill::Pre> = spaths.iter().zip(soffv.into_iter()).map(|(p, o)| distill::Pre::build(p, o, |_| distill::SLOT)).collect();
    let mut freq = [1f64; 256];
    for &b in tm.iter().step_by(97) {
        freq[b as usize] += 1.0;
    }
    let ft: f64 = freq.iter().sum();
    let mut base = [0f64; 256];
    for b in 0..256 {
        base[b] = freq[b] / ft;
    }
    let nsides = side_pre.len();
    let sides: Vec<Side> = side_pre.into_iter().zip(sbitv.iter()).map(|(p, &b)| Side { t: p, bits: b, beta: cfg["sb"], tmp: Vec::new() }).collect();
    eprintln!("side tables: {:?}", spaths);
    let loadfz = |var: &str, len: usize| -> Vec<Vec<f32>> {
        std::env::var(var).map(|v| v.split(',').filter(|x| !x.is_empty()).map(|p| {
            let d = std::fs::read(p).expect(p);
            assert_eq!(d.len(), len * 32, "{p}: fuzz file does not match the text");
            d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<f32>>()
        }).collect()).unwrap_or_default()
    };
    let fz = [loadfz("FUZZ_WARM", warm.len()), loadfz("FUZZ_EVAL", ev.len())];
    assert!(fz[0].len() <= NF && fz[1].len() == fz[0].len(), "FUZZ_WARM and FUZZ_EVAL need the same number of files");
    eprintln!("fuzz inputs: {}", fz[0].len());
    let mut model = Model {
        fz,
        cur_lr: cfg["lr"],
        lr1: cfg["lr"],
        lr2: if cfg["lr2"] > 0.0 { cfg["lr2"] } else { cfg["lr"] },
        phase: 0,
        pos: 0,
        sides,
        gate_l: vec![0.0; nsides],
        gate_last: vec![[0.0; 256]; nsides],
        gk: cfg["gk"],
        gd: cfg["gd"],
        ix: Ix { c1, c2, pre, base: tbase, bits },
        base,
        disc: [cfg["d1"], cfg["d2"], cfg["d3"]],
        maxk: cfg["maxk"] as usize,
        m5: Matcher::new(5),
        m16: Matcher::new(16),
        vf: Vocab::new(cfg["fast"]),
        vs: Vocab::new(cfg["slow"]),
        rel: Related::load("index/neighbors.tsv", cfg["slow"]),
        o2: FxHashMap::default(),
        mixer: Mixer::new(32 * 64 * 8 * 2 + 64, cfg["lr"]),
        mixer2: Mixer::new(8 * 256 + 8, cfg["lr"]),
        apm1: Apm::new(256 * 8),
        apm2: Apm::new(256 * 8),
        conf5: [(0.0, 0.0); 64],
        conf16: [(0.0, 0.0); 64],
        solo: [0.0; NC],
    };
    let mut none = None;
    let (wb, wn) = run(&mut model, &warm, cfg["warm"] as usize, &mut none, "warmup");
    eprintln!("warmup {wn} bytes {:.4} bpb", wb / wn.max(1) as f64);
    if a[4].ends_with(".jsonl") {
        score_items(&mut model, &a[4], &a[5]);
        return;
    }
    model.solo = [0.0; NC];
    let mut dump = if a[5] != "-" { Some(BufWriter::new(File::create(&a[5]).unwrap())) } else { None };
    model.phase = 1;
    let (b, n) = run(&mut model, &ev, cfg["limit"] as usize, &mut dump, "eval");
    eprintln!("solo bpb per component: {:?}", model.solo.iter().map(|x| (x / n as f64 * 1000.0).round() / 1000.0).collect::<Vec<_>>());
    println!("warmup {:.4} bpb ({wn} bytes) | eval {:.4} bpb ({n} bytes)", wb / wn.max(1) as f64, b / n as f64);
}

/// Each input line: {"id": ..., "context": "...", "continuations": ["...", ...]}.
/// Output line: {"id": ..., "bits": [..], "bytes": [..]}. Every item starts from the warmed-up mixer.
fn score_items(model: &mut Model, input: &str, output: &str) {
    use std::io::BufRead;
    let snap = (model.mixer.clone(), model.mixer2.clone(), model.apm1.clone(), model.apm2.clone(), model.conf5, model.conf16);
    let mut out = BufWriter::new(File::create(output).unwrap());
    let t0 = std::time::Instant::now();
    for (n, line) in std::io::BufReader::new(File::open(input).unwrap()).lines().enumerate() {
        let line = line.unwrap();
        let id = json_field(&line, "id");
        let ctx = json_str(&line, "context").unwrap_or_default();
        let conts = json_list(&line, "continuations");
        let mut bits_out = Vec::new();
        let mut len_out = Vec::new();
        for c in &conts {
            model.mixer = snap.0.clone();
            model.mixer2 = snap.1.clone();
            model.apm1 = snap.2.clone();
            model.apm2 = snap.3.clone();
            model.conf5 = snap.4;
            model.conf16 = snap.5;
            model.reset_doc();
            let mut buf: Vec<u8> = Vec::new();
            for &b in ctx.as_bytes() {
                model.code(&buf, b);
                buf.push(b);
                model.after(&buf);
            }
            let mut bits = 0f64;
            for &b in c.as_bytes() {
                bits += model.code(&buf, b);
                buf.push(b);
                model.after(&buf);
            }
            bits_out.push(format!("{bits:.4}"));
            len_out.push(c.len().to_string());
        }
        writeln!(out, "{{\"id\": {id}, \"bits\": [{}], \"bytes\": [{}]}}", bits_out.join(", "), len_out.join(", ")).unwrap();
        if n % 100 == 0 {
            out.flush().unwrap();
            eprintln!("scored {n} items {:.0}s", t0.elapsed().as_secs_f64());
        }
    }
}

// Minimal JSON helpers for the flat input format above (strings may contain escapes).
fn parse_str(s: &[u8], mut i: usize) -> (String, usize) {
    let mut out: Vec<u8> = Vec::new();
    i += 1;
    while i < s.len() {
        match s[i] {
            b'"' => return (String::from_utf8_lossy(&out).into_owned(), i + 1),
            b'\\' => {
                i += 1;
                match s[i] {
                    b'n' => out.push(b'\n'),
                    b't' => out.push(b'\t'),
                    b'r' => out.push(b'\r'),
                    b'u' => {
                        let h = std::str::from_utf8(&s[i + 1..i + 5]).unwrap();
                        let mut cp = u32::from_str_radix(h, 16).unwrap();
                        i += 4;
                        if (0xD800..0xDC00).contains(&cp) && s.get(i + 1) == Some(&b'\\') && s.get(i + 2) == Some(&b'u') {
                            let lo = u32::from_str_radix(std::str::from_utf8(&s[i + 3..i + 7]).unwrap(), 16).unwrap();
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            i += 6;
                        }
                        let ch = char::from_u32(cp).unwrap_or('?');
                        let mut tmp = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                    c => out.push(c),
                }
            }
            c => out.push(c),
        }
        i += 1;
    }
    (String::from_utf8_lossy(&out).into_owned(), i)
}
fn find_key(line: &str, key: &str) -> Option<usize> {
    line.find(&format!("\"{key}\":")).map(|p| p + key.len() + 3)
}
fn json_str(line: &str, key: &str) -> Option<String> {
    let s = line.as_bytes();
    let mut i = find_key(line, key)?;
    while s[i] != b'"' {
        i += 1;
    }
    Some(parse_str(s, i).0)
}
fn json_field(line: &str, key: &str) -> String {
    let s = line.as_bytes();
    let mut i = find_key(line, key).unwrap();
    while s[i] == b' ' {
        i += 1;
    }
    if s[i] == b'"' {
        let (v, _) = parse_str(s, i);
        return format!("\"{v}\"");
    }
    let e = line[i..].find(|c: char| c == ',' || c == '}').unwrap() + i;
    line[i..e].trim().to_string()
}
fn json_list(line: &str, key: &str) -> Vec<String> {
    let s = line.as_bytes();
    let mut i = find_key(line, key).unwrap();
    while s[i] != b'[' {
        i += 1;
    }
    let mut out = Vec::new();
    i += 1;
    loop {
        while s[i] == b' ' || s[i] == b',' {
            i += 1;
        }
        if s[i] == b']' {
            break;
        }
        let (v, j) = parse_str(s, i);
        out.push(v);
        i = j;
    }
    out
}
