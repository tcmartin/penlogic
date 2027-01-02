//! Non-neural next-token model: unbounded-context n-gram counts from a token suffix array,
//! interpolated absolute discounting with Kneser-Ney unigram continuation counts, plus a copy
//! model over the recent context (the job induction heads do in transformers).
//!
//!   ngram build <train.u32> <outdir>
//!   ngram eval  <outdir> <train.u32> <eval.u32> <dump.bin|-> [key=value ...]

use memmap2::Mmap;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufWriter, Write};

fn map_u32(path: &str) -> (Mmap, usize) {
    let f = File::open(path).expect(path);
    let m = unsafe { Mmap::map(&f).unwrap() };
    let n = m.len() / 4;
    (m, n)
}

fn as_u32(m: &Mmap) -> &[u32] {
    unsafe { std::slice::from_raw_parts(m.as_ptr() as *const u32, m.len() / 4) }
}

fn write_u32(path: &str, v: &[u32]) {
    let mut w = BufWriter::new(File::create(path).unwrap());
    for x in v {
        w.write_all(&x.to_le_bytes()).unwrap();
    }
}

fn build_sa(t: &[u32], path: &str) {
    let n = t.len();
    let t0 = std::time::Instant::now();
    let mut bytes = Vec::with_capacity(n * 3);
    for &x in t {
        bytes.push((x >> 16) as u8);
        bytes.push((x >> 8) as u8);
        bytes.push(x as u8);
    }
    let mut sa = vec![0i32; bytes.len()];
    cdivsufsort::sort_in_place(&bytes, &mut sa);
    drop(bytes);
    let aligned: Vec<u32> = sa.iter().filter(|&&p| p % 3 == 0).map(|&p| (p / 3) as u32).collect();
    assert_eq!(aligned.len(), n);
    write_u32(path, &aligned);
    eprintln!("suffix array {path}: {n} tokens in {:.1}s", t0.elapsed().as_secs_f64());
}

fn build_classes(train: &str, classes: &str, out: &str) {
    let (m, _) = map_u32(train);
    let t = as_u32(&m);
    let cls: Vec<u16> = std::fs::read(classes).unwrap().chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    let ct: Vec<u32> = t.iter().map(|&x| cls[x as usize] as u32).collect();
    write_u32(&format!("{out}/cls_train.u32"), &ct);
    build_sa(&ct, &format!("{out}/cls_sa.u32"));
}

fn build(train: &str, out: &str) {
    std::fs::create_dir_all(out).unwrap();
    let (m, n) = map_u32(train);
    let t = as_u32(&m);
    let t0 = std::time::Instant::now();
    // Three bytes per token, big-endian, so byte order equals token order.
    let mut bytes = Vec::with_capacity(n * 3);
    for &x in t {
        bytes.push((x >> 16) as u8);
        bytes.push((x >> 8) as u8);
        bytes.push(x as u8);
    }
    let mut sa = vec![0i32; bytes.len()];
    cdivsufsort::sort_in_place(&bytes, &mut sa);
    drop(bytes);
    let aligned: Vec<u32> = sa.iter().filter(|&&p| p % 3 == 0).map(|&p| (p / 3) as u32).collect();
    drop(sa);
    assert_eq!(aligned.len(), n);
    write_u32(&format!("{out}/sa.u32"), &aligned);
    eprintln!("suffix array {} tokens in {:.1}s", n, t0.elapsed().as_secs_f64());
    // Kneser-Ney continuation counts: distinct left neighbours of each token.
    let mut pairs: Vec<u64> = (1..n).map(|i| ((t[i] as u64) << 32) | t[i - 1] as u64).collect();
    pairs.sort_unstable();
    pairs.dedup();
    let vocab = 248_320usize;
    let mut cont = vec![0u32; vocab];
    let mut uni = vec![0u32; vocab];
    for p in &pairs {
        cont[(p >> 32) as usize] += 1;
    }
    for &x in t {
        uni[x as usize] += 1;
    }
    write_u32(&format!("{out}/cont.u32"), &cont);
    write_u32(&format!("{out}/uni.u32"), &uni);
    eprintln!("distinct bigrams {} total {:.1}s", pairs.len(), t0.elapsed().as_secs_f64());
}

struct Index<'a> {
    t: &'a [u32],
    sa: &'a [u32],
    cont: Vec<f64>,
    cont_total: f64,
    distinct: FxHashMap<(u64, usize), u32>,
}

impl<'a> Index<'a> {
    /// Compare the suffix at corpus position p with query q (token order). Shorter suffix is smaller.
    #[inline]
    fn cmp(&self, p: usize, q: &[u32]) -> std::cmp::Ordering {
        for (k, &x) in q.iter().enumerate() {
            match self.t.get(p + k) {
                None => return std::cmp::Ordering::Less,
                Some(&y) if y != x => return y.cmp(&x),
                _ => {}
            }
        }
        std::cmp::Ordering::Equal
    }

    /// Range [lo, hi) of suffixes starting with q, searched inside [lo0, hi0).
    fn range(&self, q: &[u32], lo0: usize, hi0: usize) -> (usize, usize) {
        let (mut lo, mut hi) = (lo0, hi0);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.cmp(self.sa[mid] as usize, q) == std::cmp::Ordering::Less { lo = mid + 1 } else { hi = mid }
        }
        let start = lo;
        hi = hi0;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.cmp(self.sa[mid] as usize, q) == std::cmp::Ordering::Greater { hi = mid } else { lo = mid + 1 }
        }
        (start, lo)
    }

    /// Range of q followed by token w, inside q's range (entries there are sorted by the next token).
    fn range_next(&self, k: usize, w: u32, lo0: usize, hi0: usize) -> (usize, usize) {
        let next = |i: usize| -> i64 { self.t.get(self.sa[i] as usize + k).map(|&x| x as i64).unwrap_or(-1) };
        let (mut lo, mut hi) = (lo0, hi0);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if next(mid) < w as i64 { lo = mid + 1 } else { hi = mid }
        }
        let start = lo;
        hi = hi0;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if next(mid) > w as i64 { hi = mid } else { lo = mid + 1 }
        }
        (start, lo)
    }

    /// Number of distinct next tokens after q (cached), found by jumping over runs.
    fn distinct(&mut self, q: &[u32], lo: usize, hi: usize) -> u32 {
        let mut h: u64 = 1469598103934665603;
        for &x in q {
            h = (h ^ x as u64).wrapping_mul(1099511628211);
        }
        if let Some(&d) = self.distinct.get(&(h, q.len())) {
            return d;
        }
        let k = q.len();
        let mut d = 0u32;
        let mut pos = lo;
        while pos < hi {
            let p = self.sa[pos] as usize + k;
            if p >= self.t.len() {
                pos += 1;
                continue;
            }
            let w = self.t[p];
            let (_, end) = self.range_next(k, w, pos, hi);
            d += 1;
            pos = end;
        }
        self.distinct.insert((h, k), d);
        d
    }
}

impl<'a> Index<'a> {
    /// Interpolated absolute discounting from `base` (the order-0 estimate) up through longer contexts.
    fn interp(&mut self, ctx: &[u32], w: u32, base: f64, maxk: usize, d: (f64, f64, f64)) -> (f64, usize) {
        let n = self.t.len();
        let mut p = base;
        let mut order = 0usize;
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
            let disc = if cw == 0.0 { 0.0 } else if cw == 1.0 { d.0 } else if cw == 2.0 { d.1 } else { d.2 };
            let dmean = d.2.min(d.1.max(d.0));
            p = (cw - disc).max(0.0) / c + (dmean * dist / c) * p;
            order = k;
        }
        (p, order)
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "build" => build(&a[2], &a[3]),
        "classes" => build_classes(&a[2], &a[3], &a[4]),
        "eval" => eval(&a[2], &a[3], &a[4], &a[5], &a[6..]),
        _ => panic!("usage"),
    }
}

fn eval(dir: &str, train: &str, evalp: &str, dump: &str, opts: &[String]) {
    let mut cfg: FxHashMap<String, f64> = FxHashMap::default();
    for (k, v) in [("d1", 0.6), ("d2", 0.85), ("d3", 0.95), ("maxk", 32.0), ("window", 2048.0), ("alpha", 1.0), ("lam", 0.0), ("limit", 1e12), ("bytes", 0.0)] {
        cfg.insert(k.to_string(), v);
    }
    for o in opts {
        let (k, v) = o.split_once('=').unwrap();
        cfg.insert(k.to_string(), v.parse().unwrap());
    }
    let (tm, _) = map_u32(train);
    let (sm, _) = map_u32(&format!("{dir}/sa.u32"));
    let (cm, _) = map_u32(&format!("{dir}/cont.u32"));
    let (em, _) = map_u32(evalp);
    let t = as_u32(&tm);
    let sa = as_u32(&sm);
    let ev = as_u32(&em);
    let cont: Vec<f64> = as_u32(&cm).iter().map(|&x| x as f64).collect();
    let cont_total: f64 = cont.iter().sum();
    let vocab = cont.len() as f64;
    let mut ix = Index { t, sa, cont, cont_total, distinct: FxHashMap::default() };
    // Optional class model.
    let cmaxk = cfg.get("cmaxk").copied().unwrap_or(6.0) as usize;
    let cls_path = format!("{dir}/class1024.u16");
    let have_cls = std::path::Path::new(&format!("{dir}/cls_sa.u32")).exists() && std::path::Path::new(&cls_path).exists();
    let cls: Vec<u16> = if have_cls { std::fs::read(&cls_path).unwrap().chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect() } else { vec![] };
    let (ctm, _) = if have_cls { map_u32(&format!("{dir}/cls_train.u32")) } else { map_u32(evalp) };
    let (csm, _) = if have_cls { map_u32(&format!("{dir}/cls_sa.u32")) } else { map_u32(evalp) };
    let (um, _) = map_u32(&format!("{dir}/uni.u32"));
    let uni_counts: Vec<f64> = as_u32(&um).iter().map(|&x| x as f64).collect();
    let ncls = 1024f64;
    let mut class_uni = vec![0f64; 1024];
    let mut class_mass = vec![0f64; 1024];
    let mut class_size = vec![0f64; 1024];
    if have_cls {
        for (tok, &c) in cls.iter().enumerate() {
            class_mass[c as usize] += uni_counts[tok];
            class_uni[c as usize] += uni_counts[tok];
            class_size[c as usize] += 1.0;
        }
    }
    let class_total: f64 = class_uni.iter().sum();
    let mut cix = if have_cls {
        let ccont = vec![0f64; 0];
        Some(Index { t: as_u32(&ctm), sa: as_u32(&csm), cont: ccont, cont_total: 0.0, distinct: FxHashMap::default() })
    } else { None };
    let (d1, d2, d3) = (cfg["d1"], cfg["d2"], cfg["d3"]);
    let maxk = cfg["maxk"] as usize;
    let window = cfg["window"] as usize;
    let alpha = cfg["alpha"];
    let lam = cfg["lam"];
    let limit = (cfg["limit"] as usize).min(ev.len());
    let mut out = if dump != "-" { Some(BufWriter::new(File::create(dump).unwrap())) } else { None };
    let (mut bits_ng, mut bits_mix) = (0f64, 0f64);
    let mut top_hits = 0usize;
    let t0 = std::time::Instant::now();
    for i in 1..limit {
        let w = ev[i];
        // ---- word n-gram: Kneser-Ney unigram base, then longer contexts.
        let uni = (ix.cont[w as usize] + 0.5) / (ix.cont_total + 0.5 * vocab);
        let ctx = &ev[i.saturating_sub(maxk)..i];
        let (p, order) = ix.interp(ctx, w, uni, maxk, (d1, d2, d3));
        // ---- class n-gram over embedding clusters: P(class | class context) * P(word | class).
        let (mut pcls, mut corder) = (0f64, 0usize);
        if let Some(cx) = cix.as_mut() {
            let cw = cls[w as usize] as u32;
            let cctx: Vec<u32> = ctx.iter().map(|&x| cls[x as usize] as u32).collect();
            let base = (class_uni[cw as usize] + 1.0) / (class_total + ncls);
            let (pc_, o) = cx.interp(&cctx, cw, base, cmaxk, (d1, d2, d3));
            let within = (uni_counts[w as usize] + 0.1) / (class_mass[cw as usize] + 0.1 * class_size[cw as usize]);
            pcls = pc_ * within;
            corder = o;
        }
        // ---- copy model over the recent context: earlier positions whose preceding tokens match ours.
        let ws = i.saturating_sub(window);
        let mut tot = 0f64;
        let mut hit = 0f64;
        let mut best_len = 0usize;
        for j in ws + 1..i {
            let mut m = 0usize;
            while m < 32 && j >= m + 1 && i >= m + 1 && j - m - 1 >= ws && ev[j - m - 1] == ev[i - m - 1] {
                m += 1;
            }
            if m == 0 {
                continue;
            }
            let wgt = (alpha * m as f64).exp();
            tot += wgt;
            if ev[j] == w {
                hit += wgt;
            }
            best_len = best_len.max(m);
        }
        let pc = if tot > 0.0 { hit / tot } else { 0.0 };
        let pm = if tot > 0.0 { (1.0 - lam) * p + lam * pc } else { p };
        bits_ng -= p.log2();
        bits_mix -= pm.log2();
        if p > 0.5 {
            top_hits += 1;
        }
        if let Some(o) = out.as_mut() {
            o.write_all(&(p as f32).to_le_bytes()).unwrap();
            o.write_all(&(pc as f32).to_le_bytes()).unwrap();
            o.write_all(&(order as u16).to_le_bytes()).unwrap();
            o.write_all(&(best_len as u16).to_le_bytes()).unwrap();
            o.write_all(&((tot > 0.0) as u8).to_le_bytes()).unwrap();
            o.write_all(&(pcls as f32).to_le_bytes()).unwrap();
            o.write_all(&(corder as u16).to_le_bytes()).unwrap();
        }
        if i % 20000 == 0 {
            eprintln!("{i}/{limit} ngram {:.4} bits/token  mix {:.4}  {:.1}s", bits_ng / i as f64, bits_mix / i as f64, t0.elapsed().as_secs_f64());
        }
    }
    let m = (limit - 1) as f64;
    let bytes = cfg["bytes"];
    println!(
        "tokens {} ngram {:.4} bits/token ppl {:.2} | mix {:.4} bits/token ppl {:.2} | bpb ngram {:.4} mix {:.4} | p>0.5 {:.3} | {:.1}s",
        limit - 1, bits_ng / m, (bits_ng / m).exp2(), bits_mix / m, (bits_mix / m).exp2(),
        if bytes > 0.0 { bits_ng / bytes } else { 0.0 }, if bytes > 0.0 { bits_mix / bytes } else { 0.0 },
        top_hits as f64 / m, t0.elapsed().as_secs_f64()
    );
}
