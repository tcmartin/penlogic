//! Side tables of next-byte weights for the byte LM, filled either with plain counts (one-hot on the
//! byte that came next) or with a teacher model's next-byte distribution (soft targets).
//!
//! File: for each order in SIDE_ORDERS, 2^bits slots of 32 bytes:
//!   check u16 | total u32 | pad u16 | 8 x (byte u8, weight u16)
//! Weights are in units of 1/UNIT observation; total includes weight the slot could not keep.

pub const SIDE_ORDERS: [usize; 7] = [4, 6, 8, 11, 14, 18, 24];
pub const SLOT: usize = 32;
pub const NE: usize = 8;
pub const UNIT: u32 = 64;

#[inline]
pub fn mixh(h: u64, k: usize) -> u64 {
    let mut x = h ^ (k as u64).wrapping_mul(0x9E3779B97F4A7C15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

/// Hash of the last k bytes of ctx (same rolling form as the main tables, different salt).
#[inline]
pub fn ctx_hash(ctx: &[u8], k: usize) -> u64 {
    let mut h: u64 = 0;
    for &b in &ctx[ctx.len() - k..] {
        h = h.wrapping_mul(0x100000001b3).wrapping_add(b as u64 + 1);
    }
    mixh(h ^ 0x5eed_5eed, k)
}

pub fn bits_for(len: usize) -> u32 {
    (10..32u32).find(|&b| SIDE_ORDERS.len() * (1usize << b) * SLOT == len).expect("side table size")
}

#[inline]
fn rd16(s: &[u8], o: usize) -> u32 {
    u16::from_le_bytes([s[o], s[o + 1]]) as u32
}
#[inline]
fn wr16(s: &mut [u8], o: usize, v: u32) {
    s[o..o + 2].copy_from_slice(&(v as u16).to_le_bytes());
}
#[inline]
fn rd32(s: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([s[o], s[o + 1], s[o + 2], s[o + 3]])
}
#[inline]
fn wr32(s: &mut [u8], o: usize, v: u32) {
    s[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

/// Add one observation's weights (byte, weight in 1/UNIT units) to a slot.
pub fn update(slot: &mut [u8], check: u16, items: &[(u8, u32)]) {
    let wsum: u32 = items.iter().map(|x| x.1).sum();
    if wsum == 0 {
        return;
    }
    if rd16(slot, 0) as u16 != check {
        let total = rd32(slot, 2);
        // keep well supported contexts on collision (as the main tables do); wear them down instead
        if total > 3 * UNIT {
            wr32(slot, 2, total.saturating_sub(wsum));
            return;
        }
        slot.fill(0);
        wr16(slot, 0, check as u32);
    }
    let need_halve = (0..NE).any(|e| rd16(slot, 9 + e * 3) + wsum > 65535);
    if need_halve {
        for e in 0..NE {
            let o = 9 + e * 3;
            wr16(slot, o, rd16(slot, o) / 2);
        }
        wr32(slot, 2, rd32(slot, 2) / 2);
    }
    wr32(slot, 2, rd32(slot, 2).saturating_add(wsum));
    'item: for &(b, w) in items {
        if w == 0 {
            continue;
        }
        let mut weakest = 0usize;
        let mut weakest_w = u32::MAX;
        for e in 0..NE {
            let o = 8 + e * 3;
            let n = rd16(slot, o + 1);
            if n > 0 && slot[o] == b {
                wr16(slot, o + 1, n + w);
                continue 'item;
            }
            if n < weakest_w {
                weakest_w = n;
                weakest = e;
            }
        }
        if weakest_w <= w {
            let o = 8 + weakest * 3;
            slot[o] = b;
            wr16(slot, o + 1, w);
        }
    }
}

/// Entries (byte, weight) and total weight of the slot for this context, if present.
pub fn lookup<'a>(table: &'a [u8], bits: u32, ti: usize, ctx: &[u8], k: usize, out: &mut Vec<(u8, u32)>) -> u32 {
    out.clear();
    let ns = 1usize << bits;
    let h = ctx_hash(ctx, k);
    let idx = (h as usize) & (ns - 1);
    let base = (ti * ns + idx) * SLOT;
    let s = &table[base..base + SLOT];
    if rd16(s, 0) as u16 != (h >> 48) as u16 {
        return 0;
    }
    for e in 0..NE {
        let o = 8 + e * 3;
        let n = rd16(s, o + 1);
        if n > 0 {
            out.push((s[o], n));
        }
    }
    rd32(s, 2)
}

pub fn slot_of<'a>(table: &'a mut [u8], bits: u32, ti: usize, h: u64) -> (&'a mut [u8], u16) {
    let ns = 1usize << bits;
    let idx = (h as usize) & (ns - 1);
    let base = (ti * ns + idx) * SLOT;
    (&mut table[base..base + SLOT], (h >> 48) as u16)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}
