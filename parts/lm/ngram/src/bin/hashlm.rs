//! Compressed n-gram statistics: fixed-size hashed tables of next-byte counts, one per context
//! length, trained in one pass over any amount of text. Replaces the raw text + suffix arrays.
//!
//!   hashlm build <out.bin> <slots_log2> <text files...>
//!
//! Slot layout (24 bytes): check u16, total u16, distinct u8, pad u8, then 6 x (byte u8, count u16)
//! keeping the most frequent next bytes. Orders 1 and 2 are exact (direct tables).

use memmap2::Mmap;
use std::fs::{File, OpenOptions};

pub const ORDERS: [usize; 10] = [1, 2, 3, 4, 6, 8, 11, 14, 18, 24];
/// Entries kept per context: short contexts have many common continuations.
pub fn keep(k: usize) -> usize {
    match k { 3 => 24, 4 => 16, 6 => 12, 8 => 8, _ => 6 }
}
pub fn slot_size(k: usize) -> usize {
    6 + keep(k) * 3
}
pub fn slots_log2(k: usize, bits: u32) -> u32 {
    if k == 3 { bits - 1 } else { bits }
}

#[inline]
pub fn mix(h: u64, k: usize) -> u64 {
    let mut x = h ^ (k as u64).wrapping_mul(0x9E3779B97F4A7C15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

const B: u64 = 0x100000001b3;

fn update(slot: &mut [u8], check: u16, b: u8, keepn: usize) {
    let c = u16::from_le_bytes([slot[0], slot[1]]);
    let total = u16::from_le_bytes([slot[2], slot[3]]);
    if c != check {
        // replace only weakly supported contexts, so frequent ones survive collisions
        if total > 3 {
            let t = total - 1;
            slot[2..4].copy_from_slice(&t.to_le_bytes());
            return;
        }
        for x in slot.iter_mut() {
            *x = 0;
        }
        slot[0..2].copy_from_slice(&check.to_le_bytes());
    }
    // keep ratios when counts get large: halve everything in the slot
    if u16::from_le_bytes([slot[2], slot[3]]) >= 60000 || (0..keepn).any(|e| u16::from_le_bytes([slot[7 + e * 3], slot[8 + e * 3]]) >= 60000) {
        for e in 0..keepn {
            let o = 7 + e * 3;
            let n = u16::from_le_bytes([slot[o], slot[o + 1]]);
            let h = if n > 0 { (n + 1) / 2 } else { 0 };
            slot[o..o + 2].copy_from_slice(&h.to_le_bytes());
        }
        let t = u16::from_le_bytes([slot[2], slot[3]]) / 2;
        slot[2..4].copy_from_slice(&t.to_le_bytes());
    }
    let total = u16::from_le_bytes([slot[2], slot[3]]).saturating_add(1);
    slot[2..4].copy_from_slice(&total.to_le_bytes());
    let mut weakest = 0usize;
    let mut weakest_n = u16::MAX;
    for e in 0..keepn {
        let o = 6 + e * 3;
        let n = u16::from_le_bytes([slot[o + 1], slot[o + 2]]);
        if n > 0 && slot[o] == b {
            let n = n.saturating_add(1);
            slot[o + 1..o + 3].copy_from_slice(&n.to_le_bytes());
            return;
        }
        if n < weakest_n {
            weakest_n = n;
            weakest = e;
        }
    }
    let o = 6 + weakest * 3;
    if weakest_n == 0 {
        slot[4] = slot[4].saturating_add(1);
    }
    if weakest_n <= 1 {
        slot[o] = b;
        slot[o + 1..o + 3].copy_from_slice(&1u16.to_le_bytes());
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    // build: start from empty tables; update: load existing tables and keep training (no forgetting by design,
    // counts only accumulate; full slots halve their counts, which keeps ratios)
    assert!(a[1] == "build" || a[1] == "update");
    let resume = a[1] == "update";
    let out = &a[2];
    let bits: u32 = a[3].parse().unwrap();
    let texts: Vec<Mmap> = a[4..].iter().map(|p| unsafe { Mmap::map(&File::open(p).unwrap()).unwrap() }).collect();
    // file: [order-1 counts 256*256 u32][order-2 counts 65536*256 u32][hashed tables for orders 3..]
    let o1 = 256 * 256 * 4;
    let o2 = 65536 * 256 * 4;
    let sizes: Vec<usize> = ORDERS[2..].iter().map(|&k| (1usize << slots_log2(k, bits)) * slot_size(k)).collect();
    let size = o1 + o2 + sizes.iter().sum::<usize>();
    // tables live in RAM while training; written to disk once at the end
    let mut m = if resume {
        let v = std::fs::read(out).expect("existing tables");
        assert_eq!(v.len(), size, "tables were built with a different size");
        v
    } else {
        vec![0u8; size]
    };
    let t0 = std::time::Instant::now();
    let (low, rest) = m.split_at_mut(o1 + o2);
    let (c1, c2) = low.split_at_mut(o1);
    let mut tables: Vec<&mut [u8]> = Vec::new();
    let mut rest = rest;
    for &sz in &sizes {
        let (a, b) = rest.split_at_mut(sz);
        tables.push(a);
        rest = b;
    }
    std::thread::scope(|s| {
        let texts = &texts;
        // exact low orders
        s.spawn(move || {
            let c1 = unsafe { std::slice::from_raw_parts_mut(c1.as_mut_ptr() as *mut u32, 256 * 256) };
            let c2 = unsafe { std::slice::from_raw_parts_mut(c2.as_mut_ptr() as *mut u32, 65536 * 256) };
            for t in texts.iter() {
                for i in 2..t.len() {
                    let b = t[i] as usize;
                    c1[(t[i - 1] as usize) * 256 + b] = c1[(t[i - 1] as usize) * 256 + b].saturating_add(1);
                    let ctx = ((t[i - 2] as usize) << 8) | t[i - 1] as usize;
                    c2[ctx * 256 + b] = c2[ctx * 256 + b].saturating_add(1);
                }
            }
        });
        for (ti, table) in tables.into_iter().enumerate() {
            let k = ORDERS[ti + 2];
            let ns = 1usize << slots_log2(k, bits);
            let ss = slot_size(k);
            let kp = keep(k);
            s.spawn(move || {
                let mut bk: u64 = 1;
                for _ in 0..k {
                    bk = bk.wrapping_mul(B);
                }
                for t in texts.iter() {
                    let mut h: u64 = 0;
                    for i in 0..t.len() {
                        if i >= k {
                            let mx = mix(h, k);
                            let idx = (mx as usize) & (ns - 1);
                            let check = (mx >> 48) as u16;
                            update(&mut table[idx * ss..(idx + 1) * ss], check, t[i], kp);
                        }
                        // roll the window: add t[i], drop t[i-k]
                        h = h.wrapping_mul(B).wrapping_add(t[i] as u64 + 1);
                        if i >= k {
                            h = h.wrapping_sub((t[i - k] as u64 + 1).wrapping_mul(bk));
                        }
                    }
                }
                eprintln!("order {k} done {:.0}s", t0.elapsed().as_secs_f64());
            });
        }
    });
    {
        use std::io::Write;
        let tmp = format!("{out}.tmp");
        let f = OpenOptions::new().write(true).create(true).truncate(true).open(&tmp).unwrap();
        let mut w = std::io::BufWriter::with_capacity(1 << 24, f);
        w.write_all(&m).unwrap();
        w.flush().unwrap();
        drop(w);
        std::fs::rename(&tmp, out).unwrap();
    }
    eprintln!("built {out}: {:.2} GB in {:.0}s", size as f64 / 1e9, t0.elapsed().as_secs_f64());
}
