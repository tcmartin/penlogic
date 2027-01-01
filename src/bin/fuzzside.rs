//! Copied from nonneural-icl (tag icl-freeze-1, bytelm/src/bin/fuzzside.rs), unchanged.
//! Word-level induction over representations, as an extra input for the byte LM's mixer.
//!
//!   fuzzside <text> <words128.bin> <out.bin> [mode] [thr]
//!
//! mode: "exact" (earlier words equal to the previous word, case-folded) or "fuzzy" (also shared stems and
//! Qwen3.5-0.8B embedding cosine >= thr). At every word boundary the component collects the words that followed
//! earlier occurrences matching the previous word (and, with half weight, the one before it), weights them by a
//! softmax over match scores, and while the next word is being typed predicts its next byte from the candidates
//! that agree with the typed prefix. Documents are split like bytes3 (top-level " = Title = " lines) and the
//! component is reset at each. Output per byte: 8 f32 stretch(P(bit = 1 | higher bits)), 0 when silent.
use std::collections::HashMap;
use std::fs;
use std::io::{BufWriter, Write};

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b >= 128
}

fn stretch(p: f64) -> f64 {
    let p = p.clamp(1e-4, 1.0 - 1e-4);
    (p / (1.0 - p)).ln()
}

fn docs(text: &[u8]) -> Vec<(usize, usize)> {
    let mut starts = vec![0usize];
    let mut i = 0;
    while i < text.len() {
        if (i == 0 || text[i - 1] == b'\n') && text[i..].starts_with(b" = ") && !text[i..].starts_with(b" = =") && i > 0 {
            starts.push(i);
        }
        match text[i..].iter().position(|&b| b == b'\n') {
            Some(p) => i += p + 1,
            None => break,
        }
    }
    starts.dedup();
    (0..starts.len()).map(|k| (starts[k], if k + 1 < starts.len() { starts[k + 1] } else { text.len() })).collect()
}

struct Vecs {
    idx: HashMap<Vec<u8>, usize>,
    v: Vec<f32>,
    dim: usize,
}

fn load(path: &str) -> Vecs {
    let d = fs::read(path).unwrap();
    let n = u32::from_le_bytes(d[0..4].try_into().unwrap()) as usize;
    let dim = u32::from_le_bytes(d[4..8].try_into().unwrap()) as usize;
    let mut o = 8;
    let mut idx = HashMap::new();
    let mut v = Vec::with_capacity(n * dim);
    for k in 0..n {
        let l = d[o] as usize;
        idx.insert(d[o + 1..o + 1 + l].to_vec(), k);
        o += 1 + l;
        for j in 0..dim {
            v.push(f32::from_le_bytes(d[o + 4 * j..o + 4 * j + 4].try_into().unwrap()));
        }
        o += 4 * dim;
    }
    Vecs { idx, v, dim }
}

struct Word {
    raw: Vec<u8>,
    low: Vec<u8>,
    vid: Option<usize>,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = fs::read(&a[1]).unwrap();
    let V = load(&a[2]);
    let mode = a.get(4).map(|s| s.as_str()).unwrap_or("fuzzy").to_string();
    let thr: f64 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(0.35);
    let temp = 0.1;
    let mut out = BufWriter::new(fs::File::create(&a[3]).unwrap());
    let sim = |x: &Word, y: &Word| -> f64 {
        if x.low == y.low {
            return 1.0;
        }
        if mode == "exact" {
            return 0.0;
        }
        if x.low.len() > 3 && y.low.len() > 3 && x.low[..4] == y.low[..4] && (x.low.len() as i64 - y.low.len() as i64).abs() <= 3 {
            return 0.8;
        }
        if let (Some(i), Some(j)) = (x.vid, y.vid) {
            let d = V.dim;
            let c: f32 = (0..d).map(|k| V.v[i * d + k] * V.v[j * d + k]).sum();
            let c = c as f64;
            if c >= thr {
                return 0.5 + 0.4 * (c - thr) / (1.0 - thr);
            }
        }
        0.0
    };
    let (mut active, mut total) = (0usize, 0usize);
    for (s, e) in docs(&text) {
        let doc = &text[s..e];
        let mut words: Vec<Word> = Vec::new();
        let mut cands: Vec<(Vec<u8>, f64)> = Vec::new(); // candidate next words and weights
        let mut cur_start: Option<usize> = None;
        for i in 0..doc.len() {
            // ---- predict doc[i] from doc[..i]
            let mut st = [0f32; 8];
            let prefix: &[u8] = match cur_start { Some(p) => &doc[p..i], None => &[] };
            let at_space = i > 0 && doc[i - 1] == b' ' && cur_start.is_none();
            if !cands.is_empty() && (cur_start.is_some() || at_space) {
                let mut dist = [0f64; 256];
                let mut tot = 0.0;
                for (w, wt) in &cands {
                    if w.len() >= prefix.len() && w.starts_with(prefix) {
                        let nb = if w.len() > prefix.len() { w[prefix.len()] } else { b' ' };
                        dist[nb as usize] += wt;
                        tot += wt;
                    }
                }
                if tot > 0.0 {
                    for x in dist.iter_mut() {
                        *x = 0.9 * *x / tot + 0.1 / 256.0;
                    }
                    let w = doc[i];
                    let mut node = 1usize;
                    for bit_i in (0..8).rev() {
                        let prefix_val = node - (1 << (7 - bit_i));
                        let start = prefix_val << (bit_i + 1);
                        let half = 1usize << bit_i;
                        let p0: f64 = dist[start..start + half].iter().sum();
                        let p1: f64 = dist[start + half..start + 2 * half].iter().sum();
                        st[7 - bit_i] = stretch(p1 / (p0 + p1).max(1e-300)) as f32;
                        node = node * 2 + ((w >> bit_i) & 1) as usize;
                    }
                    active += 1;
                }
            }
            total += 1;
            for x in st {
                out.write_all(&x.to_le_bytes()).unwrap();
            }
            // ---- update with doc[i]
            let b = doc[i];
            if is_word(b) {
                if cur_start.is_none() {
                    cur_start = Some(i);
                }
            } else if let Some(p) = cur_start.take() {
                let raw = doc[p..i].to_vec();
                let low = raw.to_ascii_lowercase();
                let vid = V.idx.get(&low).copied();
                words.push(Word { raw, low, vid });
                // new candidates for the next word: earlier matches of this word (and the one before it)
                let n = words.len();
                cands.clear();
                if n >= 2 {
                    let mut sc: Vec<(f64, usize)> = Vec::new();
                    for j in 0..n - 1 {
                        let s1 = sim(&words[n - 1], &words[j]);
                        if s1 <= 0.0 {
                            continue;
                        }
                        let s2 = if j >= 1 && n >= 2 { sim(&words[n - 2], &words[j - 1]) } else { 0.0 };
                        sc.push((s1 + 0.5 * s2, j + 1));
                    }
                    if let Some(best) = sc.iter().map(|x| x.0).fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x)))) {
                        let mut agg: HashMap<Vec<u8>, f64> = HashMap::new();
                        for (m, j) in sc {
                            *agg.entry(words[j].raw.clone()).or_insert(0.0) += ((m - best) / temp).exp();
                        }
                        cands = agg.into_iter().collect();
                    }
                }
            }
        }
    }
    eprintln!("fuzzside {mode} thr {thr}: active on {active} of {total} bytes");
}
