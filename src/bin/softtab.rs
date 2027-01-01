//! Build a side table of next-byte weights (env INIT=<table> continues an existing table).
//!
//!   softtab plain   <out.bin> <bits> <text files...>
//!       one-hot counts from raw text (the plain-count control on any amount of text)
//!   softtab teacher <out.bin> <bits> <mode> <tokens.u32> <teacher_dir> <subset.u32> <vocab_bytes.bin>
//!       the text covered by the teacher's output, with mode
//!         plain  one-hot on the byte that came next (same text as the soft tables: the exact control)
//!         soft   the teacher's next-byte distribution at every byte of the text
//!         softcf soft, plus the teacher's alternative tokens written into the contexts they would create
//!
//! Next-byte distribution from the teacher's top-K next tokens (position j's list predicts token j+1):
//! the probability left outside the top K is given to the token that actually came; inside a token,
//! after its first r bytes, candidates that share those r bytes and are longer than r vote for their
//! byte r with their probability, renormalised.

use distill::*;
use memmap2::Mmap;
use std::fs::File;

fn map(p: &str) -> Mmap {
    unsafe { Mmap::map(&File::open(p).expect(p)).unwrap() }
}

struct Tab {
    t: Vec<u8>,
    bits: u32,
    updates: u64,
}
impl Tab {
    /// Add an observation (items sum to about UNIT, or less for counterfactual mass) after context ctx.
    fn add(&mut self, ctx: &[u8], items: &[(u8, u32)]) {
        for (ti, &k) in SIDE_ORDERS.iter().enumerate() {
            if k > ctx.len() {
                break;
            }
            let h = ctx_hash(ctx, k);
            let (slot, check) = slot_of(&mut self.t, self.bits, ti, h);
            update(slot, check, items);
            self.updates += 1;
        }
    }
}

fn save(t: &Tab, out: &str) {
    let tmp = format!("{out}.tmp");
    std::fs::write(&tmp, &t.t).unwrap();
    std::fs::rename(&tmp, out).unwrap();
}

/// Quantise a weight vector (sums to `mass` in observations) into UNIT steps.
fn quant(acc: &[f32; 256], z: f32, mass: f32, out: &mut Vec<(u8, u32)>) {
    out.clear();
    for b in 0..256 {
        if acc[b] > 0.0 {
            let w = (acc[b] / z * mass * UNIT as f32).round() as u32;
            if w > 0 {
                out.push((b as u8, w));
            }
        }
    }
    out.sort_by(|a, b| b.1.cmp(&a.1));
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = &a[2];
    let bits: u32 = a[3].parse().unwrap();
    // env INIT=<table>: keep adding to an existing table of the same size (several sources into one table)
    let t0v = match std::env::var("INIT") {
        Ok(p) => {
            let v = std::fs::read(&p).expect("INIT table");
            assert_eq!(v.len(), SIDE_ORDERS.len() * (1usize << bits) * SLOT, "INIT table has another size");
            v
        }
        Err(_) => vec![0u8; SIDE_ORDERS.len() * (1usize << bits) * SLOT],
    };
    let mut tab = Tab { t: t0v, bits, updates: 0 };
    let t0 = std::time::Instant::now();
    const KEEP: usize = 24;
    if a[1] == "plain" {
        // orders are independent regions of the table: THREADS workers each own some orders and read the whole text
        let nth: usize = std::env::var("THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
        let ns = 1usize << bits;
        let texts: Vec<Mmap> = a[4..].iter().map(|p| map(p)).collect();
        let mut regions: Vec<(usize, &mut [u8])> = Vec::new();
        let mut rest: &mut [u8] = &mut tab.t;
        for ti in 0..SIDE_ORDERS.len() {
            let (r, tl) = rest.split_at_mut(ns * SLOT);
            regions.push((ti, r));
            rest = tl;
        }
        let mut groups: Vec<Vec<(usize, &mut [u8])>> = (0..nth).map(|_| Vec::new()).collect();
        for (i, r) in regions.into_iter().enumerate() {
            groups[i % nth].push(r);
        }
        let n: u64 = texts.iter().map(|t| t.len() as u64).sum();
        std::thread::scope(|sc| {
            for g in groups.into_iter() {
                let texts = &texts;
                sc.spawn(move || {
                    let mut g = g;
                    for t in texts.iter() {
                        for i in 1..t.len() {
                            let ctx = &t[i.saturating_sub(KEEP)..i];
                            for (ti, reg) in g.iter_mut() {
                                let k = SIDE_ORDERS[*ti];
                                if k > ctx.len() {
                                    continue;
                                }
                                let h = ctx_hash(ctx, k);
                                let idx = (h as usize) & (ns - 1);
                                update(&mut reg[idx * SLOT..(idx + 1) * SLOT], (h >> 48) as u16, &[(t[i], UNIT)]);
                            }
                        }
                    }
                });
            }
        });
        save(&tab, out);
        eprintln!("built {out}: {} bytes of text, {} threads, {:.2} GB, {:.0}s", n, nth, tab.t.len() as f64 / 1e9, t0.elapsed().as_secs_f64());
        return;
    }
    assert_eq!(a[1], "teacher");
    let mode = a[4].as_str();
    assert!(mode == "plain" || mode == "soft" || mode == "softcf");
    let toks_m = map(&a[5]);
    let toks: &[u32] = unsafe { std::slice::from_raw_parts(toks_m.as_ptr() as *const u32, toks_m.len() / 4) };
    let dir = &a[6];
    let sub_m = map(&a[7]);
    let subset: &[u32] = unsafe { std::slice::from_raw_parts(sub_m.as_ptr() as *const u32, sub_m.len() / 4) };
    let vb = std::fs::read(&a[8]).unwrap();
    let nv = u32::from_le_bytes([vb[0], vb[1], vb[2], vb[3]]) as usize;
    let mut vocab: Vec<&[u8]> = Vec::with_capacity(nv);
    let mut o = 4;
    for _ in 0..nv {
        let l = u16::from_le_bytes([vb[o], vb[o + 1]]) as usize;
        vocab.push(&vb[o + 2..o + 2 + l]);
        o += 2 + l;
    }
    const W: usize = 1024;
    const K: usize = 16;
    // chunks the teacher finished, in window order
    let mut chunks: Vec<(usize, usize, String)> = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        if let Some(stem) = name.strip_suffix(".done") {
            let s = std::fs::read_to_string(&p).unwrap();
            let num = |key: &str| -> usize {
                let i = s.find(key).unwrap() + key.len() + 2;
                s[i..].trim_start().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap()
            };
            chunks.push((num("\"win0\""), num("\"win1\""), format!("{dir}/{stem}")));
        }
    }
    chunks.sort();
    let mut buf: Vec<u8> = Vec::new(); // actual text so far (last KEEP bytes kept)
    let mut prev_last: Option<(Vec<u16>, Vec<f32>)> = None; // teacher list at the last position of the previous window
    let mut prev_win: Option<usize> = None;
    let (mut nbytes, mut ntok, mut ncf, mut in_top, mut resid_sum) = (0u64, 0u64, 0u64, 0u64, 0f64);
    let mut items: Vec<(u8, u32)> = Vec::new();
    let mut acc = [0f32; 256];
    for (w0, w1, stem) in &chunks {
        let im = map(&format!("{stem}.idx.u16"));
        let pm = map(&format!("{stem}.p.f16"));
        let idx: &[u16] = unsafe { std::slice::from_raw_parts(im.as_ptr() as *const u16, im.len() / 2) };
        let pr: &[u16] = unsafe { std::slice::from_raw_parts(pm.as_ptr() as *const u16, pm.len() / 2) };
        for w in *w0..*w1 {
            if prev_win != Some(w.wrapping_sub(1)) {
                buf.clear();
                prev_last = None;
            }
            let r0 = (w - w0) * W;
            for j in 0..W {
                let e = vocab[toks[w * W + j] as usize];
                // teacher list for this token: position j-1 of this window, or the previous window's last position
                let list: Option<(Vec<u16>, Vec<f32>)> = if j > 0 {
                    let q = (r0 + j - 1) * K;
                    Some((idx[q..q + K].to_vec(), pr[q..q + K].iter().map(|&h| f16_to_f32(h)).collect()))
                } else {
                    prev_last.take()
                };
                ntok += 1;
                if mode == "plain" || list.is_none() {
                    for &b in e {
                        if !buf.is_empty() {
                            tab.add(&buf, &[(b, UNIT)]);
                        }
                        buf.push(b);
                        nbytes += 1;
                    }
                } else {
                    let (li, lp) = list.unwrap();
                    let mut cands: Vec<(&[u8], f32)> = Vec::with_capacity(K + 1);
                    let mut sum = 0f32;
                    let mut found = false;
                    for t in 0..K {
                        let v = vocab[subset[li[t] as usize] as usize];
                        sum += lp[t];
                        if v == e {
                            found = true;
                        }
                        if !v.is_empty() {
                            cands.push((v, lp[t]));
                        }
                    }
                    let resid = (1.0 - sum).max(0.0);
                    resid_sum += resid as f64;
                    if found {
                        in_top += 1;
                        for c in cands.iter_mut() {
                            if c.0 == e {
                                c.1 += resid;
                            }
                        }
                    } else {
                        cands.push((e, resid.max(1e-6)));
                    }
                    // the teacher's alternatives, written into the contexts they would have created
                    if mode == "softcf" && !buf.is_empty() {
                        let start = buf.len().saturating_sub(KEEP);
                        for (i, &(v, _)) in cands.iter().enumerate() {
                            for r in 1..v.len() {
                                let u = &v[..r];
                                let diverged = r > e.len() || &e[..r] != u;
                                if !diverged {
                                    continue;
                                }
                                // handle each distinct prefix once, at its first candidate
                                if cands[..i].iter().any(|&(x, _)| x.len() > r && &x[..r] == u) {
                                    continue;
                                }
                                acc.fill(0.0);
                                let mut z = 0f32;
                                for &(x, p) in cands[i..].iter() {
                                    if x.len() > r && &x[..r] == u {
                                        acc[x[r] as usize] += p;
                                        z += p;
                                    }
                                }
                                if z < 0.05 {
                                    continue;
                                }
                                quant(&acc, z, z, &mut items);
                                if items.is_empty() {
                                    continue;
                                }
                                let mut ctx: Vec<u8> = buf[start..].to_vec();
                                ctx.extend_from_slice(u);
                                tab.add(&ctx, &items);
                                ncf += 1;
                            }
                        }
                    }
                    // the actual path: soft targets at every byte of the token
                    for r in 0..e.len() {
                        acc.fill(0.0);
                        let mut z = 0f32;
                        for &(v, p) in &cands {
                            if v.len() > r && v[..r] == e[..r] {
                                acc[v[r] as usize] += p;
                                z += p;
                            }
                        }
                        if !buf.is_empty() {
                            quant(&acc, z, 1.0, &mut items);
                            if items.is_empty() {
                                items.push((e[r], UNIT));
                            }
                            tab.add(&buf, &items);
                        }
                        buf.push(e[r]);
                        nbytes += 1;
                    }
                }
                if buf.len() > 4 * KEEP {
                    buf.drain(..buf.len() - KEEP);
                }
            }
            let q = (r0 + W - 1) * K;
            prev_last = Some((idx[q..q + K].to_vec(), pr[q..q + K].iter().map(|&h| f16_to_f32(h)).collect()));
            prev_win = Some(w);
        }
        eprintln!("{stem}: {ntok} tokens {nbytes} bytes {ncf} counterfactual contexts {:.0}s", t0.elapsed().as_secs_f64());
    }
    save(&tab, out);
    eprintln!(
        "built {out} mode={mode}: {ntok} tokens, {nbytes} bytes, actual token in top-{K}: {:.3}, mean mass outside top-{K}: {:.4}, {ncf} counterfactual contexts, {} updates, {:.2} GB, {:.0}s",
        in_top as f64 / ntok.max(1) as f64,
        resid_sum / ntok.max(1) as f64,
        tab.updates,
        tab.t.len() as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
}
