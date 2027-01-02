//! Byte-level next-byte model with no tokenizer and no neural network.
//!   bytes build <train.txt> <sa.u32>
//!   bytes eval  <train.txt> <sa.u32> <eval.txt> <dump.bin|-> [key=value ...]
//!
//! Components, each written out per byte for the mixer:
//!   ngram  unbounded-context counts from a suffix array, interpolated absolute discounting
//!   copy   PAQ-style match model over the text seen so far (what induction heads do)

use memmap2::Mmap;
use rustc_hash::FxHashMap;
use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufWriter, Write};

fn map(path: &str) -> Mmap {
    let f = File::open(path).expect(path);
    unsafe { Mmap::map(&f).unwrap() }
}

fn build(train: &str, out: &str) {
    let t = map(train);
    let t0 = std::time::Instant::now();
    let mut sa = vec![0i32; t.len()];
    cdivsufsort::sort_in_place(&t, &mut sa);
    let mut w = BufWriter::new(File::create(out).unwrap());
    for &p in &sa {
        w.write_all(&(p as u32).to_le_bytes()).unwrap();
    }
    eprintln!("byte suffix array: {} bytes in {:.1}s", t.len(), t0.elapsed().as_secs_f64());
}

struct Ix<'a> {
    t: &'a [u8],
    sa: &'a [u32],
    distinct: FxHashMap<(u64, usize), u16>,
}

impl<'a> Ix<'a> {
    #[inline]
    fn cmp(&self, p: usize, q: &[u8]) -> Ordering {
        let end = (p + q.len()).min(self.t.len());
        let s = &self.t[p..end];
        match s.cmp(&q[..s.len()]) {
            Ordering::Equal if s.len() < q.len() => Ordering::Less,
            o => o,
        }
    }

    fn range(&self, q: &[u8], lo0: usize, hi0: usize) -> (usize, usize) {
        let (mut lo, mut hi) = (lo0, hi0);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.cmp(self.sa[mid] as usize, q) == Ordering::Less { lo = mid + 1 } else { hi = mid }
        }
        let start = lo;
        hi = hi0;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.cmp(self.sa[mid] as usize, q) == Ordering::Greater { hi = mid } else { lo = mid + 1 }
        }
        (start, lo)
    }

    #[inline]
    fn next(&self, i: usize, k: usize) -> i32 {
        self.t.get(self.sa[i] as usize + k).map(|&x| x as i32).unwrap_or(-1)
    }

    fn range_next(&self, k: usize, w: u8, lo0: usize, hi0: usize) -> (usize, usize) {
        let (mut lo, mut hi) = (lo0, hi0);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.next(mid, k) < w as i32 { lo = mid + 1 } else { hi = mid }
        }
        let start = lo;
        hi = hi0;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.next(mid, k) > w as i32 { hi = mid } else { lo = mid + 1 }
        }
        (start, lo)
    }

    fn distinct(&mut self, q: &[u8], lo: usize, hi: usize) -> u16 {
        let mut h: u64 = 1469598103934665603;
        for &x in q {
            h = (h ^ x as u64).wrapping_mul(1099511628211);
        }
        if let Some(&d) = self.distinct.get(&(h, q.len())) {
            return d;
        }
        let k = q.len();
        let (mut d, mut pos) = (0u16, lo);
        while pos < hi {
            let nx = self.next(pos, k);
            if nx < 0 {
                pos += 1;
                continue;
            }
            let (_, end) = self.range_next(k, nx as u8, pos, hi);
            d += 1;
            pos = end;
        }
        if self.distinct.len() < 20_000_000 {
            self.distinct.insert((h, k), d);
        }
        d
    }

    /// Probability of byte w after ctx, interpolating from `base` up through longer contexts.
    fn interp(&mut self, ctx: &[u8], w: u8, base: f64, maxk: usize, disc: &[f64; 3]) -> (f64, usize, f64) {
        let n = self.t.len();
        let (mut p, mut order, mut top_c) = (base, 0usize, 0f64);
        for k in 1..=maxk.min(ctx.len()) {
            let h = &ctx[ctx.len() - k..];
            let (lo, hi) = self.range(h, 0, n);
            let c = (hi - lo) as f64;
            if c == 0.0 {
                break;
            }
            let (alo, ahi) = self.range_next(k, w, lo, hi);
            let cw = (ahi - alo) as f64;
            let dist = self.distinct(h, lo, hi) as f64;
            let dd = if cw == 0.0 { 0.0 } else if cw == 1.0 { disc[0] } else if cw == 2.0 { disc[1] } else { disc[2] };
            let gamma = (disc[2] * dist / c).min(1.0);
            p = (cw - dd).max(0.0) / c + gamma * p;
            order = k;
            top_c = c;
        }
        (p, order, top_c)
    }
}

/// PAQ-style match model: find the latest earlier position whose preceding `minlen` bytes match ours.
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
    fn hash(s: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &x in s {
            h = (h ^ x as u64).wrapping_mul(0x100000001b3);
        }
        h
    }
    /// Predicted next byte and match length, for position i of `ev` (bytes before i are known).
    fn predict(&self, ev: &[u8]) -> Option<(u8, usize)> {
        if self.len > 0 && self.ptr < ev.len() { Some((ev[self.ptr], self.len)) } else { None }
    }
    /// Update after byte i is revealed.
    fn update(&mut self, ev: &[u8], i: usize) {
        // Extend or break the current match.
        if self.len > 0 && self.ptr < i && ev[self.ptr] == ev[i] {
            self.len += 1;
            self.ptr += 1;
        } else {
            self.len = 0;
        }
        let end = i + 1;
        if end >= self.minlen {
            let h = Self::hash(&ev[end - self.minlen..end]);
            if self.len == 0 {
                if let Some(&p) = self.table.get(&h) {
                    // Verify and measure the real match length backwards.
                    let mut m = 0;
                    while m < 400 && p > m && end > m + 1 && ev[p - 1 - m] == ev[end - 1 - m] {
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "build" => build(&a[2], &a[3]),
        "eval" => eval(&a[2], &a[3], &a[4], &a[5], &a[6..]),
        "overlap" => overlap(&a[2], &a[3], &a[4]),
        _ => panic!("usage"),
    }
}

fn eval(train: &str, sap: &str, evalp: &str, dump: &str, opts: &[String]) {
    let mut cfg: FxHashMap<String, f64> = FxHashMap::default();
    for (k, v) in [("d1", 0.5), ("d2", 0.75), ("d3", 0.9), ("maxk", 48.0), ("limit", 1e12), ("doc", 1.0)] {
        cfg.insert(k.into(), v);
    }
    for o in opts {
        let (k, v) = o.split_once('=').unwrap();
        cfg.insert(k.into(), v.parse().unwrap());
    }
    let tm = map(train);
    let sm = map(sap);
    let em = map(evalp);
    let sa = unsafe { std::slice::from_raw_parts(sm.as_ptr() as *const u32, sm.len() / 4) };
    let ev: &[u8] = &em;
    let mut ix = Ix { t: &tm, sa, distinct: FxHashMap::default() };
    let disc = [cfg["d1"], cfg["d2"], cfg["d3"]];
    let maxk = cfg["maxk"] as usize;
    let limit = (cfg["limit"] as usize).min(ev.len());
    // Order-0 byte frequencies from the training text.
    let mut freq = [1f64; 256];
    for &b in tm.iter().step_by(97) {
        freq[b as usize] += 1.0;
    }
    let ftot: f64 = freq.iter().sum();
    let mut short = Matcher::new(5);
    let mut long = Matcher::new(16);
    let mut out = if dump != "-" { Some(BufWriter::new(File::create(dump).unwrap())) } else { None };
    let mut bits = 0f64;
    let t0 = std::time::Instant::now();
    for i in 0..limit {
        let w = ev[i];
        let ctx = &ev[i.saturating_sub(maxk)..i];
        let (p, order, topc) = ix.interp(ctx, w, freq[w as usize] / ftot, maxk, &disc);
        bits -= p.log2();
        let (sp, sl) = short.predict(ev).map(|(b, l)| ((b == w) as u8, l)).unwrap_or((2, 0));
        let (lp, ll) = long.predict(ev).map(|(b, l)| ((b == w) as u8, l)).unwrap_or((2, 0));
        if let Some(o) = out.as_mut() {
            o.write_all(&(p as f32).to_le_bytes()).unwrap();
            o.write_all(&(order as u16).to_le_bytes()).unwrap();
            o.write_all(&(topc.min(65535.0) as u16).to_le_bytes()).unwrap();
            o.write_all(&[sp, lp]).unwrap();
            o.write_all(&(sl.min(65535) as u16).to_le_bytes()).unwrap();
            o.write_all(&(ll.min(65535) as u16).to_le_bytes()).unwrap();
            o.write_all(&[w]).unwrap();
        }
        short.update(ev, i);
        long.update(ev, i);
        if i % 100_000 == 0 && i > 0 {
            eprintln!("{i}/{limit} ngram {:.4} bpb  {:.1}s", bits / i as f64, t0.elapsed().as_secs_f64());
        }
    }
    println!("bytes {limit} ngram {:.4} bits/byte  {:.1}s", bits / limit as f64, t0.elapsed().as_secs_f64());
}

/// Longest verbatim match (forward) of test text found in a training index, sampled every 37 bytes.
fn overlap(train: &str, sap: &str, evalp: &str) {
    let tm = map(train);
    let sm = map(sap);
    let em = map(evalp);
    let sa = unsafe { std::slice::from_raw_parts(sm.as_ptr() as *const u32, sm.len() / 4) };
    let ix = Ix { t: &tm, sa, distinct: FxHashMap::default() };
    let ev: &[u8] = &em;
    let mut hist = [0usize; 8]; // <16, <32, <64, <128, <256, <512, <1024, >=1024
    let mut n = 0;
    let mut pos = 0;
    while pos + 16 < ev.len() {
        // grow the matched length by doubling, then binary search
        let mut good = 0usize;
        let mut step = 16usize;
        let maxl = (ev.len() - pos).min(4096);
        while good < maxl {
            let l = (good + step).min(maxl);
            let (lo, hi) = ix.range(&ev[pos..pos + l], 0, sa.len());
            if hi > lo { good = l; step *= 2 } else if step > 1 { step /= 2 } else { break }
        }
        let b = match good { 0..=15 => 0, 16..=31 => 1, 32..=63 => 2, 64..=127 => 3, 128..=255 => 4, 256..=511 => 5, 512..=1023 => 6, _ => 7 };
        hist[b] += 1;
        n += 1;
        pos += 37;
    }
    let f: Vec<String> = hist.iter().map(|&x| format!("{:.4}", x as f64 / n as f64)).collect();
    println!("{} samples, longest-match share <16 <32 <64 <128 <256 <512 <1024 >=1024: {}", n, f.join(" "));
}
