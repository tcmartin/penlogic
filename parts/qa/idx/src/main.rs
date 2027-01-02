// qaidx: passage-level BM25 index over " = Title = " text shards, plus a line-protocol query server.
//
//   qaidx build  OUT TMP SHARD...   tokenize shards (2 threads), write per-shard tables + postings segments
//   qaidx merge  OUT TMP            merge segments into OUT/postings.bin + dict.bin, global tables
//   qaidx serve  OUT                read queries on stdin, answer JSON lines on stdout
mod tok;

use memmap2::Mmap;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::sync::{Arc, Mutex};

const CHUNK_BYTES: usize = 320 << 20;
/// Server protocol version. Bump whenever a command is added or its output changes; nnqa/search.py
/// refuses to talk to a server with a different version.
const PROTO: u32 = 3;
const SKIP_SECTIONS: &[&str] = &[
    "references", "external links", "see also", "further reading", "notes", "bibliography", "sources",
    "citations", "footnotes", "notes and references", "references and notes", "works cited", "general references",
    "explanatory notes", "cited sources", "literature",
];

fn put_varint(buf: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        buf.push((v as u8) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}
fn get_varint(b: &[u8], p: &mut usize) -> u32 {
    let mut v: u32 = 0;
    let mut s = 0;
    loop {
        let x = b[*p];
        *p += 1;
        v |= ((x & 0x7f) as u32) << s;
        if x < 0x80 {
            return v;
        }
        s += 7;
    }
}

struct TermBuf {
    first: u32,
    last: u32,
    count: u32,
    buf: Vec<u8>,
}

// ---------------------------------------------------------------- build
struct ShardOut {
    passages: BufWriter<File>, // off u64, len u32, aid u32(local), ntok u16, idx u16  = 20 bytes
    articles: BufWriter<File>, // title_off u64 (in shard), title_len u32, first_pid u32(local) = 16 bytes
    npass: u32,
    nart: u32,
    seg: usize,
    terms: FxHashMap<u64, TermBuf>,
    bytes: usize,
    tmp: String,
    shard: usize,
    total_tok: u64,
}

impl ShardOut {
    fn flush_segment(&mut self) {
        if self.terms.is_empty() {
            return;
        }
        let path = format!("{}/seg_{:02}_{:03}.bin", self.tmp, self.shard, self.seg);
        self.seg += 1;
        let mut keys: Vec<u64> = self.terms.keys().copied().collect();
        keys.sort_unstable();
        let mut w = BufWriter::with_capacity(8 << 20, File::create(&path).unwrap());
        for k in keys {
            let t = self.terms.get(&k).unwrap();
            w.write_all(&k.to_le_bytes()).unwrap();
            w.write_all(&t.first.to_le_bytes()).unwrap();
            w.write_all(&t.last.to_le_bytes()).unwrap();
            w.write_all(&t.count.to_le_bytes()).unwrap();
            w.write_all(&(t.buf.len() as u32).to_le_bytes()).unwrap();
            w.write_all(&t.buf).unwrap();
        }
        w.flush().unwrap();
        self.terms = FxHashMap::default();
        self.bytes = 0;
        eprintln!("shard {} segment {} written", self.shard, self.seg - 1);
    }

    fn add_passage(&mut self, data: &[u8], start: usize, end: usize, aid: u32, idx: u16, title_toks: &[u64], stop: &tok::Stop) {
        let text = String::from_utf8_lossy(&data[start..end]);
        let mut tf: FxHashMap<u64, u32> = FxHashMap::default();
        let mut ntok: u32 = 0;
        tok::tokens(&text, |w| {
            let h = tok::hash(w.as_bytes());
            if w.len() == 1 && !w.as_bytes()[0].is_ascii_digit() {
                return;
            }
            if stop.is(h) {
                return;
            }
            ntok += 1;
            *tf.entry(h).or_insert(0) += 1;
        });
        if ntok < 3 {
            return;
        }
        for &h in title_toks {
            *tf.entry(h).or_insert(0) += 1;
        }
        self.total_tok += ntok as u64;
        let pid = self.npass;
        self.npass += 1;
        self.passages.write_all(&(start as u64).to_le_bytes()).unwrap();
        self.passages.write_all(&((end - start) as u32).to_le_bytes()).unwrap();
        self.passages.write_all(&aid.to_le_bytes()).unwrap();
        self.passages.write_all(&(ntok.min(65535) as u16).to_le_bytes()).unwrap();
        self.passages.write_all(&idx.to_le_bytes()).unwrap();
        for (h, c) in tf {
            let e = self.terms.entry(h).or_insert_with(|| {
                self.bytes += 48;
                TermBuf { first: pid, last: pid, count: 0, buf: Vec::new() }
            });
            let before = e.buf.capacity();
            if e.count == 0 {
                put_varint(&mut e.buf, pid);
            } else {
                put_varint(&mut e.buf, pid - e.last);
            }
            e.buf.push(c.min(255) as u8);
            e.last = pid;
            e.count += 1;
            self.bytes += e.buf.capacity() - before;
        }
        if self.bytes > CHUNK_BYTES {
            self.flush_segment();
        }
    }
}

fn is_title_line(l: &[u8]) -> Option<&[u8]> {
    if l.len() > 6 && l.len() < 400 && l.starts_with(b" = ") && l.ends_with(b" = ") {
        let inner = &l[3..l.len() - 3];
        if !inner.starts_with(b"=") {
            return Some(inner);
        }
    }
    None
}

fn is_header(l: &[u8], next_blank: bool) -> bool {
    let t = trim(l);
    if t.is_empty() || t.len() > 90 || l.starts_with(b" ") {
        return false;
    }
    let last = *t.last().unwrap();
    if matches!(last, b'.' | b':' | b';' | b',' | b'?' | b'!' | b')' | b'"') {
        return false;
    }
    next_blank || l.ends_with(b" ")
}

fn trim(l: &[u8]) -> &[u8] {
    let mut a = 0;
    let mut b = l.len();
    while a < b && (l[a] == b' ' || l[a] == b'\r') {
        a += 1;
    }
    while b > a && (l[b - 1] == b' ' || l[b - 1] == b'\r') {
        b -= 1;
    }
    &l[a..b]
}

fn word_count(b: &[u8]) -> usize {
    b.split(|&c| c == b' ').filter(|w| !w.is_empty()).count()
}

fn build_shard(path: &str, out: &str, tmp: &str, shard: usize) {
    let f = File::open(path).unwrap();
    let data = unsafe { Mmap::map(&f).unwrap() };
    let stop = tok::Stop::new();
    let mut so = ShardOut {
        passages: BufWriter::new(File::create(format!("{}/passages_{:02}.bin", tmp, shard)).unwrap()),
        articles: BufWriter::new(File::create(format!("{}/articles_{:02}.bin", tmp, shard)).unwrap()),
        npass: 0,
        nart: 0,
        seg: 0,
        terms: FxHashMap::default(),
        bytes: 0,
        tmp: tmp.to_string(),
        shard,
        total_tok: 0,
    };
    let _ = out;
    // line iteration
    let mut lines: Vec<(usize, usize)> = Vec::new(); // reused per article
    let n = data.len();
    let mut pos = 0usize;
    let mut cur_title: Option<(usize, usize)> = None;
    let flush_article = |so: &mut ShardOut, lines: &Vec<(usize, usize)>, title: (usize, usize)| {
        let aid = so.nart;
        so.nart += 1;
        so.articles.write_all(&(title.0 as u64).to_le_bytes()).unwrap();
        so.articles.write_all(&((title.1 - title.0) as u32).to_le_bytes()).unwrap();
        so.articles.write_all(&so.npass.to_le_bytes()).unwrap();
        let ttext = String::from_utf8_lossy(&data[title.0..title.1]);
        let mut tt: Vec<u64> = Vec::new();
        tok::tokens(&ttext, |w| {
            let h = tok::hash(w.as_bytes());
            if !stop.is(h) && !tt.contains(&h) {
                tt.push(h);
            }
        });
        // passages
        let mut idx: u16 = 0;
        let mut pstart: Option<usize> = None;
        let mut pend = 0usize;
        let mut pwords = 0usize;
        let mut skipping = false;
        let mut i = 0;
        while i < lines.len() {
            let (a, b) = lines[i];
            let l = &data[a..b];
            if trim(l).is_empty() {
                i += 1;
                continue;
            }
            let next_blank = i + 1 >= lines.len() || trim(&data[lines[i + 1].0..lines[i + 1].1]).is_empty();
            if is_header(l, next_blank) {
                if let Some(s) = pstart.take() {
                    so.add_passage(&data, s, pend, aid, idx, &tt, &stop);
                    idx = idx.saturating_add(1);
                }
                pwords = 0;
                let h = String::from_utf8_lossy(trim(l)).to_lowercase();
                skipping = SKIP_SECTIONS.contains(&h.as_str());
                if !skipping {
                    pstart = Some(a);
                    pend = b;
                }
                i += 1;
                continue;
            }
            if skipping {
                i += 1;
                continue;
            }
            let wc = word_count(l);
            if wc > 160 {
                // split long paragraph at sentence ends into ~110-word pieces
                if let Some(s) = pstart.take() {
                    if pwords > 0 {
                        so.add_passage(&data, s, pend, aid, idx, &tt, &stop);
                        idx = idx.saturating_add(1);
                        pwords = 0;
                    } else {
                        pstart = Some(s); // header only: keep it as prefix of first piece
                    }
                }
                let mut s = pstart.take().unwrap_or(a);
                let mut words = 0usize;
                let mut j = a;
                while j < b {
                    if data[j] == b' ' {
                        words += 1;
                        if words >= 110 && j > a && data[j - 1] == b'.' && j + 1 < b && data[j + 1].is_ascii_uppercase() {
                            so.add_passage(&data, s, j, aid, idx, &tt, &stop);
                            idx = idx.saturating_add(1);
                            s = j + 1;
                            words = 0;
                        } else if words >= 220 {
                            so.add_passage(&data, s, j, aid, idx, &tt, &stop);
                            idx = idx.saturating_add(1);
                            s = j + 1;
                            words = 0;
                        }
                    }
                    j += 1;
                }
                if s < b {
                    pstart = Some(s);
                    pend = b;
                    pwords = words;
                }
            } else {
                if pstart.is_none() {
                    pstart = Some(a);
                }
                pend = b;
                pwords += wc;
                if pwords >= 80 {
                    so.add_passage(&data, pstart.take().unwrap(), pend, aid, idx, &tt, &stop);
                    idx = idx.saturating_add(1);
                    pwords = 0;
                }
            }
            i += 1;
        }
        if let Some(s) = pstart.take() {
            so.add_passage(&data, s, pend, aid, idx, &tt, &stop);
        }
    };
    while pos < n {
        let e = memchr(b'\n', &data[pos..]).map(|x| pos + x).unwrap_or(n);
        let l = &data[pos..e];
        if let Some(t) = is_title_line(l) {
            if let Some(ct) = cur_title {
                flush_article(&mut so, &lines, ct);
            }
            let ts = pos + 3;
            cur_title = Some((ts, ts + t.len()));
            lines.clear();
        } else if cur_title.is_some() {
            lines.push((pos, e));
        }
        pos = e + 1;
        if so.nart % 200000 == 0 && lines.is_empty() && so.nart > 0 {
            eprintln!("shard {} articles {} passages {}", shard, so.nart, so.npass);
        }
    }
    if let Some(ct) = cur_title {
        flush_article(&mut so, &lines, ct);
    }
    so.flush_segment();
    so.passages.flush().unwrap();
    so.articles.flush().unwrap();
    let mut m = File::create(format!("{}/meta_{:02}.txt", tmp, shard)).unwrap();
    writeln!(m, "{} {} {} {} {}", so.npass, so.nart, so.seg, so.total_tok, path).unwrap();
    eprintln!("shard {} done: {} articles {} passages {} segments", shard, so.nart, so.npass, so.seg);
}

fn memchr(c: u8, s: &[u8]) -> Option<usize> {
    s.iter().position(|&x| x == c)
}

fn cmd_build(out: &str, tmp: &str, shards: &[String], threads: usize) {
    std::fs::create_dir_all(out).unwrap();
    std::fs::create_dir_all(tmp).unwrap();
    let mut sf = File::create(format!("{}/shards.txt", out)).unwrap();
    for s in shards {
        writeln!(sf, "{}", s).unwrap();
    }
    let queue: Arc<Mutex<Vec<(usize, String)>>> =
        Arc::new(Mutex::new(shards.iter().cloned().enumerate().rev().collect()));
    let mut hs = Vec::new();
    for _ in 0..threads {
        let q = queue.clone();
        let out = out.to_string();
        let tmp = tmp.to_string();
        hs.push(std::thread::spawn(move || loop {
            let job = q.lock().unwrap().pop();
            match job {
                Some((i, p)) => {
                    if std::path::Path::new(&format!("{}/meta_{:02}.txt", tmp, i)).exists() {
                        eprintln!("shard {} already done", i);
                        continue;
                    }
                    build_shard(&p, &out, &tmp, i)
                }
                None => break,
            }
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
}

// ---------------------------------------------------------------- merge
struct SegReader {
    r: BufReader<File>,
    head: Option<(u64, u32, u32, u32, Vec<u8>)>,
    base: u32,
    order: usize,
}
impl SegReader {
    fn advance(&mut self) {
        let mut h = [0u8; 24];
        if self.r.read_exact(&mut h).is_err() {
            self.head = None;
            return;
        }
        let k = u64::from_le_bytes(h[0..8].try_into().unwrap());
        let first = u32::from_le_bytes(h[8..12].try_into().unwrap());
        let last = u32::from_le_bytes(h[12..16].try_into().unwrap());
        let count = u32::from_le_bytes(h[16..20].try_into().unwrap());
        let nb = u32::from_le_bytes(h[20..24].try_into().unwrap()) as usize;
        let mut buf = vec![0u8; nb];
        self.r.read_exact(&mut buf).unwrap();
        self.head = Some((k, first, last, count, buf));
    }
}

fn cmd_merge(out: &str, tmp: &str) {
    let shards: Vec<String> = std::fs::read_to_string(format!("{}/shards.txt", out))
        .unwrap()
        .lines()
        .map(|s| s.to_string())
        .collect();
    let mut pbase = Vec::new();
    let mut abase = Vec::new();
    let mut nseg = Vec::new();
    let (mut np, mut na, mut tt) = (0u64, 0u64, 0u64);
    for i in 0..shards.len() {
        let m = std::fs::read_to_string(format!("{}/meta_{:02}.txt", tmp, i)).unwrap();
        let v: Vec<&str> = m.split_whitespace().collect();
        pbase.push(np as u32);
        abase.push(na as u32);
        np += v[0].parse::<u64>().unwrap();
        na += v[1].parse::<u64>().unwrap();
        nseg.push(v[2].parse::<usize>().unwrap());
        tt += v[3].parse::<u64>().unwrap();
    }
    eprintln!("passages {} articles {}", np, na);
    // global passage + article tables
    {
        let mut pw = BufWriter::with_capacity(8 << 20, File::create(format!("{}/passages.bin", out)).unwrap());
        let mut aw = BufWriter::with_capacity(8 << 20, File::create(format!("{}/articles.bin", out)).unwrap());
        let mut tk: Vec<(u64, u32)> = Vec::with_capacity(na as usize);
        for i in 0..shards.len() {
            let mut b = Vec::new();
            File::open(format!("{}/passages_{:02}.bin", tmp, i)).unwrap().read_to_end(&mut b).unwrap();
            for r in b.chunks_exact(20) {
                let off = u64::from_le_bytes(r[0..8].try_into().unwrap()) | ((i as u64) << 40);
                let aid = u32::from_le_bytes(r[12..16].try_into().unwrap()) + abase[i];
                pw.write_all(&off.to_le_bytes()).unwrap();
                pw.write_all(&r[8..12]).unwrap();
                pw.write_all(&aid.to_le_bytes()).unwrap();
                pw.write_all(&r[16..20]).unwrap();
            }
            let mut b = Vec::new();
            File::open(format!("{}/articles_{:02}.bin", tmp, i)).unwrap().read_to_end(&mut b).unwrap();
            let f = File::open(&shards[i]).unwrap();
            let data = unsafe { Mmap::map(&f).unwrap() };
            for (j, r) in b.chunks_exact(16).enumerate() {
                let toff = u64::from_le_bytes(r[0..8].try_into().unwrap());
                let tl = u32::from_le_bytes(r[8..12].try_into().unwrap());
                let fp = u32::from_le_bytes(r[12..16].try_into().unwrap()) + pbase[i];
                aw.write_all(&(toff | ((i as u64) << 40)).to_le_bytes()).unwrap();
                aw.write_all(&tl.to_le_bytes()).unwrap();
                aw.write_all(&fp.to_le_bytes()).unwrap();
                let title = String::from_utf8_lossy(&data[toff as usize..toff as usize + tl as usize]);
                tk.push((tok::hash(tok::title_key(&title).as_bytes()), j as u32 + abase[i]));
            }
        }
        // sentinel article for passage ranges
        aw.write_all(&0u64.to_le_bytes()).unwrap();
        aw.write_all(&0u32.to_le_bytes()).unwrap();
        aw.write_all(&(np as u32).to_le_bytes()).unwrap();
        tk.sort_unstable();
        let mut tw = BufWriter::new(File::create(format!("{}/titlekey.bin", out)).unwrap());
        for (h, a) in tk {
            tw.write_all(&h.to_le_bytes()).unwrap();
            tw.write_all(&a.to_le_bytes()).unwrap();
        }
        pw.flush().unwrap();
        aw.flush().unwrap();
        tw.flush().unwrap();
    }
    let mut m = File::create(format!("{}/meta.txt", out)).unwrap();
    writeln!(m, "{} {} {}", np, na, tt as f64 / np as f64).unwrap();
    // k-way merge of postings
    let mut readers: Vec<SegReader> = Vec::new();
    for i in 0..shards.len() {
        for s in 0..nseg[i] {
            let f = File::open(format!("{}/seg_{:02}_{:03}.bin", tmp, i, s)).unwrap();
            let mut r = SegReader { r: BufReader::with_capacity(1 << 20, f), head: None, base: pbase[i], order: readers.len() };
            r.advance();
            readers.push(r);
        }
    }
    eprintln!("merging {} segments", readers.len());
    let mut pw = BufWriter::with_capacity(16 << 20, File::create(format!("{}/postings.bin", out)).unwrap());
    let mut dw = BufWriter::with_capacity(8 << 20, File::create(format!("{}/dict.bin", out)).unwrap());
    let mut off: u64 = 0;
    let mut nterms: u64 = 0;
    let mut ow = BufWriter::with_capacity(8 << 20, File::create(format!("{}/dictoff.bin", out)).unwrap());
    let mut tmpb: Vec<u8> = Vec::new();
    loop {
        let mut mk = u64::MAX;
        for r in &readers {
            if let Some(h) = &r.head {
                if h.0 < mk {
                    mk = h.0;
                }
            }
        }
        if mk == u64::MAX {
            break;
        }
        // readers are in shard/segment order, so pids increase in that order
        ow.write_all(&off.to_le_bytes()).unwrap();
        let mut last_g: Option<u32> = None;
        let mut df: u32 = 0;
        for r in readers.iter_mut() {
            let take = matches!(&r.head, Some(h) if h.0 == mk);
            if !take {
                continue;
            }
            let (_, _first, last, count, buf) = r.head.take().unwrap();
            let mut p = 0usize;
            let f = get_varint(&buf, &mut p) + r.base;
            tmpb.clear();
            match last_g {
                None => put_varint(&mut tmpb, f),
                Some(lg) => put_varint(&mut tmpb, f - lg),
            }
            pw.write_all(&tmpb).unwrap();
            pw.write_all(&buf[p..]).unwrap();
            off += (tmpb.len() + buf.len() - p) as u64;
            last_g = Some(last + r.base);
            df += count;
            let _ = r.order;
            r.advance();
        }
        let _ = off;
        dw.write_all(&mk.to_le_bytes()).unwrap();
        dw.write_all(&df.to_le_bytes()).unwrap();
        dw.write_all(&0u32.to_le_bytes()).unwrap();
        nterms += 1;
        if nterms % 5_000_000 == 0 {
            eprintln!("terms {} bytes {}", nterms, off);
        }
    }
    ow.write_all(&off.to_le_bytes()).unwrap();
    ow.flush().unwrap();
    pw.flush().unwrap();
    dw.flush().unwrap();
    // offsets: second pass over dict to add cumulative offsets would need sizes; store end offsets instead
    eprintln!("terms {} postings bytes {}", nterms, off);
}

// ---------------------------------------------------------------- serve
struct Index {
    corpora: Vec<Mmap>,
    passages: Mmap,
    articles: Mmap,
    titlekey: Mmap,
    dictraw: Mmap, // (hash u64, df u32, pad u32)
    dictoff: Mmap, // u64 per term + end
    nt: usize,
    postings: Mmap,
    np: u32,
    na: u32,
    avgdl: f32,
    stop: tok::Stop,
    types: Vec<u8>,
}

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn rd_u64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}

impl Index {
    fn open(dir: &str) -> Index {
        let shards: Vec<String> =
            std::fs::read_to_string(format!("{}/shards.txt", dir)).unwrap().lines().map(|s| s.to_string()).collect();
        let mm = |p: String| unsafe { Mmap::map(&File::open(&p).unwrap_or_else(|_| panic!("{}", p))).unwrap() };
        let corpora = shards.iter().map(|s| mm(s.clone())).collect();
        let meta = std::fs::read_to_string(format!("{}/meta.txt", dir)).unwrap();
        let v: Vec<&str> = meta.split_whitespace().collect();
        // dict.bin holds (hash, df, pad); offsets are rebuilt by walking postings once and cached in dictoff.bin
        let dictraw = mm(format!("{}/dict.bin", dir));
        let postings = mm(format!("{}/postings.bin", dir));
        let nt = dictraw.len() / 16;
        let offp = format!("{}/dictoff.bin", dir);
        if !std::path::Path::new(&offp).exists() {
            eprintln!("computing term offsets (one-time)");
            let mut w = BufWriter::new(File::create(&offp).unwrap());
            let mut p = 0usize;
            for t in 0..nt {
                w.write_all(&(p as u64).to_le_bytes()).unwrap();
                let df = rd_u32(&dictraw, t * 16 + 8);
                for _ in 0..df {
                    while postings[p] >= 0x80 {
                        p += 1;
                    }
                    p += 2;
                }
            }
            w.write_all(&(p as u64).to_le_bytes()).unwrap();
            w.flush().unwrap();
        }
        let dictoff = mm(offp);
        Index {
            corpora,
            passages: mm(format!("{}/passages.bin", dir)),
            articles: mm(format!("{}/articles.bin", dir)),
            titlekey: mm(format!("{}/titlekey.bin", dir)),
            dictraw,
            dictoff,
            nt,
            postings,
            np: v[0].parse().unwrap(),
            na: v[1].parse().unwrap(),
            avgdl: v[2].parse().unwrap(),
            stop: tok::Stop::new(),
            types: std::fs::read(format!("{}/types.bin", dir)).unwrap_or_default(),
        }
    }
    fn term(&self, h: u64) -> Option<(u64, u32)> {
        let (mut lo, mut hi) = (0usize, self.nt);
        while lo < hi {
            let m = (lo + hi) / 2;
            let k = rd_u64(&self.dictraw, m * 16);
            if k < h {
                lo = m + 1;
            } else if k > h {
                hi = m;
            } else {
                return Some((rd_u64(&self.dictoff, m * 8), rd_u32(&self.dictraw, m * 16 + 8)));
            }
        }
        None
    }
    fn text(&self, off: u64, len: u32) -> String {
        let s = (off >> 40) as usize;
        let o = (off & ((1 << 40) - 1)) as usize;
        String::from_utf8_lossy(&self.corpora[s][o..o + len as usize]).into_owned()
    }
    fn passage(&self, pid: u32) -> (u64, u32, u32, u16, u16) {
        let o = pid as usize * 20;
        let p = &self.passages;
        (rd_u64(p, o), rd_u32(p, o + 8), rd_u32(p, o + 12), rd_u16(p, o + 16), rd_u16(p, o + 18))
    }
    fn article(&self, aid: u32) -> (u64, u32, u32, u32) {
        let o = aid as usize * 16;
        let a = &self.articles;
        (rd_u64(a, o), rd_u32(a, o + 8), rd_u32(a, o + 12), rd_u32(a, o + 16 + 12))
    }
    fn title(&self, aid: u32) -> String {
        let (o, l, _, _) = self.article(aid);
        self.text(o, l)
    }
    fn decode(&self, off: u64, df: u32, mut f: impl FnMut(u32, u8)) {
        let mut p = off as usize;
        let mut pid: u32 = 0;
        for i in 0..df {
            let d = get_varint(&self.postings, &mut p);
            pid = if i == 0 { d } else { pid + d };
            let tf = self.postings[p];
            p += 1;
            f(pid, tf);
        }
    }
    fn qterms(&self, q: &str) -> Vec<(u64, f32, String)> {
        // "word^2" weights; returns (hash, weight, token)
        let mut out: Vec<(u64, f32, String)> = Vec::new();
        for raw in q.split_whitespace() {
            let (w, wt) = match raw.rfind('^') {
                Some(i) if i > 0 => (&raw[..i], raw[i + 1..].parse::<f32>().unwrap_or(1.0)),
                _ => (raw, 1.0),
            };
            tok::tokens(w, |t| {
                let h = tok::hash(t.as_bytes());
                if self.stop.is(h) || (t.len() == 1 && !t.as_bytes()[0].is_ascii_digit()) {
                    return;
                }
                if let Some(e) = out.iter_mut().find(|e| e.0 == h) {
                    e.1 = e.1.max(wt);
                } else {
                    out.push((h, wt, t.to_string()));
                }
            });
        }
        out
    }
    fn search(&self, q: &str, k: usize, must: &str, lo: u32, hi: u32, leads_only: bool) -> Vec<(u32, f32)> {
        let terms = self.qterms(q);
        let n = self.np as f32;
        let mut tl: Vec<(u64, u32, f32)> = Vec::new(); // off, df, idf*w
        for (h, w, _) in &terms {
            if let Some((off, df)) = self.term(*h) {
                let idf = (1.0 + (n - df as f32 + 0.5) / (df as f32 + 0.5)).ln();
                tl.push((off, df, idf * w));
            }
        }
        tl.sort_by_key(|x| x.1);
        let mut must_set: Option<FxHashSet<u32>> = None;
        for (h, _, _) in self.qterms(must) {
            let mut s = FxHashSet::default();
            if let Some((off, df)) = self.term(h) {
                self.decode(off, df, |pid, _| {
                    if pid >= lo && pid < hi && must_set.as_ref().map_or(true, |m| m.contains(&pid)) {
                        s.insert(pid);
                    }
                });
            }
            must_set = Some(s);
        }
        let (k1, b) = (1.2f32, 0.75f32);
        let mut acc: FxHashMap<u32, f32> = FxHashMap::default();
        let cap = 300_000u32;
        for (i, &(off, df, w)) in tl.iter().enumerate() {
            let only_existing = df > cap && i > 0 && !acc.is_empty() && must_set.is_none();
            self.decode(off, df, |pid, tf| {
                if pid < lo || pid >= hi {
                    return;
                }
                if leads_only && rd_u16(&self.passages, pid as usize * 20 + 18) != 0 {
                    return;
                }
                if let Some(m) = &must_set {
                    if !m.contains(&pid) {
                        return;
                    }
                }
                let dl = rd_u16(&self.passages, pid as usize * 20 + 16) as f32;
                let tf = tf as f32;
                let s = w * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl / self.avgdl));
                if only_existing {
                    if let Some(a) = acc.get_mut(&pid) {
                        *a += s;
                    }
                } else {
                    *acc.entry(pid).or_insert(0.0) += s;
                }
            });
        }
        if let Some(m) = &must_set {
            for pid in m {
                acc.entry(*pid).or_insert(0.0);
            }
        }
        let mut v: Vec<(u32, f32)> = acc.into_iter().collect();
        if v.len() > k {
            v.select_nth_unstable_by(k, |a, b| b.1.partial_cmp(&a.1).unwrap());
            v.truncate(k);
        }
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        v
    }
    fn lookup_title(&self, t: &str) -> Vec<u32> {
        let h = tok::hash(tok::title_key(t).as_bytes());
        let n = self.titlekey.len() / 12;
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let m = (lo + hi) / 2;
            if rd_u64(&self.titlekey, m * 12) < h {
                lo = m + 1;
            } else {
                hi = m;
            }
        }
        let mut out = Vec::new();
        while lo < n && rd_u64(&self.titlekey, lo * 12) == h {
            out.push(rd_u32(&self.titlekey, lo * 12 + 8));
            lo += 1;
        }
        out
    }
}

fn jstr(s: &str, o: &mut String) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => {}
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
}

fn hit_json(ix: &Index, pid: u32, score: f32, o: &mut String) {
    let (off, len, aid, _nt, idx) = ix.passage(pid);
    o.push_str(&format!("{{\"pid\":{},\"aid\":{},\"i\":{},\"s\":{:.4},\"t\":", pid, aid, idx, score));
    jstr(&ix.title(aid), o);
    o.push_str(",\"x\":");
    jstr(&ix.text(off, len), o);
    o.push('}');
}

fn cmd_serve(dir: &str) {
    let ix = Index::open(dir);
    eprintln!("ready: {} passages {} articles {} terms", ix.np, ix.na, ix.nt);
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    writeln!(out, "{{\"ready\":true,\"proto\":{},\"np\":{},\"na\":{}}}", PROTO, ix.np, ix.na).unwrap();
    out.flush().unwrap();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let f: Vec<&str> = line.split('\t').collect();
        let mut o = String::new();
        match f[0] {
            "S" | "SL" if f.len() >= 6 => {
                let k: usize = f[1].parse().unwrap_or(20);
                let lo: u32 = f[3].parse().unwrap_or(0);
                let hi: u32 = f[4].parse().unwrap_or(u32::MAX);
                let hits = ix.search(f[5], k, f[2], lo, hi, f[0] == "SL");
                o.push_str("{\"hits\":[");
                for (j, (pid, s)) in hits.iter().enumerate() {
                    if j > 0 {
                        o.push(',');
                    }
                    hit_json(&ix, *pid, *s, &mut o);
                }
                o.push_str("]}");
            }
            "T" if f.len() >= 2 => {
                let aids = ix.lookup_title(f[1]);
                o.push_str("{\"arts\":[");
                for (j, a) in aids.iter().enumerate() {
                    if j > 0 {
                        o.push(',');
                    }
                    let (_, _, fp, np) = ix.article(*a);
                    o.push_str(&format!("{{\"aid\":{},\"first\":{},\"end\":{},\"t\":", a, fp, np));
                    jstr(&ix.title(*a), &mut o);
                    o.push('}');
                }
                o.push_str("]}");
            }
            "L" if f.len() >= 2 => {
                // batch lead lookup: titles separated by '|'; picks the longest article with that key
                o.push_str("{\"leads\":[");
                for (j, t) in f[1].split('|').enumerate() {
                    if j > 0 {
                        o.push(',');
                    }
                    let aids = ix.lookup_title(t);
                    let best = aids.iter().copied().max_by_key(|a| {
                        let (_, _, fp, np) = ix.article(*a);
                        np - fp
                    });
                    match best {
                        Some(a) => {
                            let (_, _, fp, np) = ix.article(a);
                            o.push_str(&format!("{{\"aid\":{},\"n\":{},\"t\":", a, np - fp));
                            jstr(&ix.title(a), &mut o);
                            o.push_str(",\"x\":");
                            if np > fp {
                                let (off, len, _, _, _) = ix.passage(fp);
                                let x = ix.text(off, len.min(600));
                                jstr(&x, &mut o);
                            } else {
                                o.push_str("\"\"");
                            }
                            o.push('}');
                        }
                        None => o.push_str("null"),
                    }
                }
                o.push_str("]}");
            }
            "C" if f.len() >= 2 => {
                // co-occurrence counts: pairs "a b" separated by '|': passages containing both stems
                let mut cache: FxHashMap<u64, Vec<u32>> = FxHashMap::default();
                fn fill(ix: &Index, cache: &mut FxHashMap<u64, Vec<u32>>, w: &str) -> u64 {
                    let mut h = 0u64;
                    tok::tokens(w, |t| h = tok::hash(t.as_bytes()));
                    if !cache.contains_key(&h) {
                        let mut v = Vec::new();
                        if let Some((off, df)) = ix.term(h) {
                            if df <= 3_000_000 {
                                v.reserve(df as usize);
                                ix.decode(off, df, |pid, _| v.push(pid));
                            }
                        }
                        cache.insert(h, v);
                    }
                    h
                }
                o.push_str("{\"c\":[");
                for (j, pair) in f[1].split('|').enumerate() {
                    if j > 0 {
                        o.push(',');
                    }
                    let ws: Vec<&str> = pair.split_whitespace().collect();
                    if ws.len() != 2 {
                        o.push_str("0");
                        continue;
                    }
                    let ha = fill(&ix, &mut cache, ws[0]);
                    let hb = fill(&ix, &mut cache, ws[1]);
                    let (a, b) = (&cache[&ha], &cache[&hb]);
                    let (mut i, mut k, mut n) = (0usize, 0usize, 0u32);
                    while i < a.len() && k < b.len() {
                        if a[i] < b[k] {
                            i += 1;
                        } else if a[i] > b[k] {
                            k += 1;
                        } else {
                            n += 1;
                            i += 1;
                            k += 1;
                        }
                    }
                    o.push_str(&n.to_string());
                }
                o.push_str("]}");
            }
            "Y" if f.len() >= 2 => {
                // batch type lookup by title key: returns a digit per title (0 = unknown)
                o.push_str("{\"types\":\"");
                for t in f[1].split('|') {
                    let h = tok::hash(tok::title_key(t).as_bytes());
                    let n = ix.types.len() / 9;
                    let (mut lo, mut hi) = (0usize, n);
                    let mut ty = 0u8;
                    while lo < hi {
                        let m = (lo + hi) / 2;
                        let k = rd_u64(&ix.types, m * 9);
                        if k < h {
                            lo = m + 1;
                        } else if k > h {
                            hi = m;
                        } else {
                            ty = ix.types[m * 9 + 8];
                            break;
                        }
                    }
                    o.push((b'0' + ty) as char);
                }
                o.push_str("\"}");
            }
            "A" if f.len() >= 3 => {
                let a: u32 = f[1].parse().unwrap_or(0);
                let maxn: u32 = f[2].parse().unwrap_or(5);
                o.push_str("{\"hits\":[");
                if a < ix.na {
                    let (_, _, fp, np) = ix.article(a);
                    for (j, pid) in (fp..np.min(fp + maxn)).enumerate() {
                        if j > 0 {
                            o.push(',');
                        }
                        hit_json(&ix, pid, 0.0, &mut o);
                    }
                }
                o.push_str("]}");
            }
            "P" if f.len() >= 2 => {
                o.push_str("{\"hits\":[");
                for (j, p) in f[1].split(',').enumerate() {
                    let pid: u32 = p.parse().unwrap_or(0);
                    if pid < ix.np {
                        if j > 0 {
                            o.push(',');
                        }
                        hit_json(&ix, pid, 0.0, &mut o);
                    }
                }
                o.push_str("]}");
            }
            "D" if f.len() >= 2 => {
                o.push_str(&format!("{{\"N\":{},\"df\":{{", ix.np));
                for (j, (h, _, t)) in ix.qterms(f[1]).iter().enumerate() {
                    if j > 0 {
                        o.push(',');
                    }
                    jstr(t, &mut o);
                    o.push_str(&format!(":{}", ix.term(*h).map(|x| x.1).unwrap_or(0)));
                }
                o.push_str("}}");
            }
            _ => o.push_str("{\"error\":\"bad command\"}"),
        }
        writeln!(out, "{}", o).unwrap();
        out.flush().unwrap();
    }
}

const PERSON_W: &[&str] = &["politician", "actor", "actress", "singer", "writer", "author", "novelist", "poet", "painter", "composer",
    "musician", "footballer", "player", "scientist", "physicist", "chemist", "mathematician", "philosopher", "king", "queen",
    "emperor", "president", "minister", "general", "officer", "artist", "director", "producer", "journalist", "historian",
    "lawyer", "judge", "bishop", "priest", "saint", "engineer", "architect", "businessman", "businesswoman", "inventor",
    "explorer", "economist", "biologist", "astronomer", "cricketer", "athlete", "boxer", "wrestler", "coach", "rapper",
    "songwriter", "guitarist", "drummer", "pianist", "conductor", "dancer", "model", "comedian", "sculptor", "photographer",
    "theologian", "monarch", "prince", "princess", "pharaoh", "statesman", "diplomat", "soldier", "admiral", "activist",
    "entrepreneur", "cyclist", "swimmer", "runner", "skier", "jockey", "linguist", "psychologist", "sociologist", "physician",
    "surgeon", "nurse", "teacher", "scholar", "professor", "academic", "researcher", "mayor", "governor", "senator", "duke",
    "earl", "baron", "lord", "lady", "count", "countess", "sultan", "caliph", "tsar", "chieftain", "warrior", "pope", "rabbi", "imam"];
const PLACE_W: &[&str] = &["city", "town", "village", "country", "capital", "river", "lake", "mountain", "island", "municipality",
    "county", "province", "state", "region", "sea", "ocean", "continent", "desert", "commune", "district", "peninsula",
    "archipelago", "volcano", "hamlet", "suburb", "neighbourhood", "neighborhood", "borough", "parish", "valley", "bay",
    "strait", "glacier", "forest", "park", "canton", "prefecture", "oblast", "township", "settlement", "locality", "planet", "moon", "star"];
const ORG_W: &[&str] = &["company", "band", "corporation", "organization", "organisation", "university", "team", "club", "party",
    "agency", "airline", "newspaper", "school", "college", "association", "society", "institute", "foundation", "network",
    "manufacturer", "brand", "label", "league", "federation", "union", "ministry", "department", "firm", "bank"];
const WORK_W: &[&str] = &["novel", "film", "song", "album", "play", "opera", "poem", "painting", "book", "series", "symphony",
    "sculpture", "single", "musical", "episode", "game", "ballet", "magazine", "comic", "manga", "anime", "short"];

fn lead_type(x: &str) -> u8 {
    let low = x.to_lowercase();
    if low.contains("may refer to") || low.contains("may also refer to") {
        return 6;
    }
    let head: String = low.chars().take(300).collect();
    if head.contains("(born ") || head.contains("(née ") {
        return 1;
    }
    // date range in the first parenthesis: "(12 March 1879 – 18 April 1955)"
    if let Some(i) = head.find('(') {
        if let Some(j) = head[i..].find(')') {
            let inner = &head[i..i + j];
            let digits = inner.split(|c: char| !c.is_ascii_digit()).filter(|w| w.len() >= 3 && w.len() <= 4).count();
            if digits >= 2 && (inner.contains('–') || inner.contains(" - ") || inner.contains('-')) && inner.len() < 80 {
                return 1;
            }
        }
    }
    let first: String = match head.find(". ") {
        Some(k) => head[..k].to_string(),
        None => head.clone(),
    };
    // only the predicate after the copula decides the type ("X is a city in ...")
    let pred = ["is a ", "is an ", "was a ", "was an ", "is the ", "was the ", "are a ", "were a "]
        .iter()
        .filter_map(|c| first.find(c).map(|k| &first[k + c.len()..]))
        .next()
        .unwrap_or(&first);
    let toks: Vec<&str> = pred.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).take(12).collect();
    for t in &toks {
        if WORK_W.contains(t) {
            return 4;
        }
        if PLACE_W.contains(t) {
            return 2;
        }
        if ORG_W.contains(t) {
            return 3;
        }
        if PERSON_W.contains(t) {
            return 1;
        }
    }
    5
}

fn cmd_types(dir: &str) {
    let ix = Index::open(dir);
    let mut v: Vec<(u64, u8, u32)> = Vec::with_capacity(ix.na as usize);
    let mut first_names: FxHashMap<String, u32> = FxHashMap::default();
    for a in 0..ix.na {
        let (_, _, fp, np) = ix.article(a);
        if np <= fp {
            continue;
        }
        let (off, len, _, _, _) = ix.passage(fp);
        let x = ix.text(off, len.min(500));
        let t = lead_type(&x);
        let title = ix.title(a);
        v.push((tok::hash(tok::title_key(&title).as_bytes()), t, np - fp));
        if t == 1 {
            let clean = title.split(" (").next().unwrap_or("");
            let parts: Vec<&str> = clean.split_whitespace().collect();
            if parts.len() >= 2 {
                *first_names.entry(parts[0].to_string()).or_insert(0) += 1;
            }
        }
        if a % 500000 == 0 {
            eprintln!("types {}", a);
        }
    }
    v.sort_unstable();
    // keep the entry from the longest article per key
    let mut w = BufWriter::new(File::create(format!("{}/types.bin", dir)).unwrap());
    let mut i = 0;
    let mut counts = [0u32; 7];
    while i < v.len() {
        let mut j = i;
        let mut best = v[i];
        while j < v.len() && v[j].0 == v[i].0 {
            if v[j].2 > best.2 {
                best = v[j];
            }
            j += 1;
        }
        w.write_all(&best.0.to_le_bytes()).unwrap();
        w.write_all(&[best.1]).unwrap();
        counts[best.1 as usize] += 1;
        i = j;
    }
    w.flush().unwrap();
    let mut fw = BufWriter::new(File::create(format!("{}/first_names.txt", dir)).unwrap());
    let mut fl: Vec<(&String, &u32)> = first_names.iter().filter(|x| *x.1 >= 3).collect();
    fl.sort_by(|a, b| b.1.cmp(a.1));
    for (n, c) in fl {
        writeln!(fw, "{}\t{}", n, c).unwrap();
    }
    fw.flush().unwrap();
    eprintln!("types by class (0 none,1 person,2 place,3 org,4 work,5 other,6 disambig): {:?}", counts);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("build") => {
            let threads = std::env::var("THREADS").ok().and_then(|x| x.parse().ok()).unwrap_or(2);
            cmd_build(&a[2], &a[3], &a[4..], threads)
        }
        Some("merge") => cmd_merge(&a[2], &a[3]),
        Some("serve") => cmd_serve(&a[2]),
        Some("types") => cmd_types(&a[2]),
        Some("version") => println!("{}", PROTO),
        _ => eprintln!("usage: qaidx build OUT TMP SHARDS... | merge OUT TMP | serve OUT | types OUT | version"),
    }
}
