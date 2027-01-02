//! Active selection: score screened teacher windows by how much the teacher knows that our tables don't.
//!
//!   screen <tokens.u32> <screen_dir> <subset.u32> <vocab_bytes.bin> <main_tables.bin> <side_table.bin>
//!
//! For each screened window (one window per chunk), prints: window, bytes, teacher bits/byte, table bits/byte.
//! Teacher bits: -log2 p(actual token) from its top-16 list (outside the list: the left-over mass / 1000).
//! Table bits: exact order-2 counts of the main tables, refined Witten-Bell style by every side-table
//! order present (the same rule bytes4 uses), per byte. Reducible loss = table - teacher.
use distill::*;
use std::os::unix::fs::FileExt;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let toks: Vec<u32> = std::fs::read(&a[1]).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let dir = &a[2];
    let subset: Vec<u32> = std::fs::read(&a[3]).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let vb = std::fs::read(&a[4]).unwrap();
    let nv = u32::from_le_bytes([vb[0], vb[1], vb[2], vb[3]]) as usize;
    let mut vocab: Vec<&[u8]> = Vec::with_capacity(nv);
    let mut o = 4;
    for _ in 0..nv {
        let l = u16::from_le_bytes([vb[o], vb[o + 1]]) as usize;
        vocab.push(&vb[o + 2..o + 2 + l]);
        o += 2 + l;
    }
    let o1 = 256 * 256 * 4;
    let o2 = 65536 * 256 * 4;
    let mut low = vec![0u8; o1 + o2];
    std::fs::File::open(&a[5]).unwrap().read_exact_at(&mut low, 0).unwrap();
    let c2: &[u32] = unsafe { std::slice::from_raw_parts(low.as_ptr().add(o1) as *const u32, 65536 * 256) };
    let side = std::fs::read(&a[6]).unwrap();
    let bits = bits_for(side.len());
    let mut tmp: Vec<(u8, u32)> = Vec::new();
    const W: usize = 1024;
    const K: usize = 16;
    let mut ents: Vec<(usize, String)> = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        if let Some(stem) = name.strip_suffix(".done") {
            let s = std::fs::read_to_string(&p).unwrap();
            let i = s.find("\"win0\"").unwrap() + 8;
            let w0: usize = s[i..].trim_start().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
            ents.push((w0, format!("{dir}/{stem}")));
        }
    }
    ents.sort();
    for (w, stem) in ents {
        let idx: Vec<u16> = std::fs::read(format!("{stem}.idx.u16")).unwrap().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let pr: Vec<f32> = std::fs::read(format!("{stem}.p.f16")).unwrap().chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        let (mut tbits, mut sbits, mut nb) = (0f64, 0f64, 0usize);
        let mut buf: Vec<u8> = vocab[toks[w * W] as usize].to_vec();
        for j in 1..W {
            let t = toks[w * W + j];
            let e = vocab[t as usize];
            let q = (j - 1) * K;
            let mut p = None;
            let mut sum = 0f32;
            for k in 0..K {
                sum += pr[q + k];
                if subset[idx[q + k] as usize] == t {
                    p = Some(pr[q + k]);
                }
            }
            let p = p.unwrap_or(((1.0 - sum).max(0.0) / 1000.0).max(1e-6)) as f64;
            tbits -= p.log2();
            for &b in e {
                if buf.len() >= 2 {
                    let c = ((buf[buf.len() - 2] as usize) << 8) | buf[buf.len() - 1] as usize;
                    let row = &c2[c * 256..c * 256 + 256];
                    let tot: f64 = row.iter().map(|&x| x as f64).sum();
                    let mut d = [0f64; 256];
                    for x in 0..256 {
                        d[x] = (row[x] as f64 + 0.01) / (tot + 2.56);
                    }
                    let ctx = &buf[buf.len().saturating_sub(24)..];
                    for (ti, &k) in SIDE_ORDERS.iter().enumerate() {
                        if k > ctx.len() {
                            break;
                        }
                        let total = lookup(&side, bits, ti, ctx, k, &mut tmp);
                        if total == 0 {
                            continue;
                        }
                        let u = UNIT as f64;
                        let kept: f64 = tmp.iter().map(|x| x.1 as f64).sum::<f64>() / u;
                        let tt = (total as f64 / u).max(kept);
                        let mut nd = [0f64; 256];
                        for x in 0..256 {
                            nd[x] = (tt - kept + 1.0) * d[x] / (tt + 1.0);
                        }
                        for &(x, wt) in &tmp {
                            nd[x as usize] += wt as f64 / u / (tt + 1.0);
                        }
                        d = nd;
                    }
                    sbits -= d[b as usize].max(1e-9).log2();
                    nb += 1;
                }
                buf.push(b);
            }
            if buf.len() > 256 {
                buf.drain(..buf.len() - 64);
            }
        }
        println!("{w}\t{nb}\t{:.4}\t{:.4}", tbits / nb.max(1) as f64, sbits / nb.max(1) as f64);
    }
}
