// Shared tokenizer: lowercase, fold common accents, split on non-alphanumerics,
// light plural stemming (Harman S-stemmer), stopword flag, 64-bit hash.

pub const STOP: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "if", "of", "at", "by", "for", "with", "about", "to", "from", "in",
    "on", "is", "are", "was", "were", "be", "been", "being", "am", "it", "its", "this", "that", "these",
    "those", "as", "which", "who", "whom", "whose", "what", "when", "where", "why", "how", "he", "she", "they",
    "them", "his", "her", "hers", "their", "theirs", "him", "we", "us", "our", "you", "your", "i", "me", "my",
    "do", "doe", "does", "did", "done", "have", "has", "had", "having", "not", "no", "nor", "so", "than", "too",
    "very", "can", "could", "will", "would", "shall", "should", "may", "might", "must", "also", "into", "over",
    "under", "such", "there", "here", "then", "some", "any", "all", "each", "both", "other", "more", "most",
    "only", "own", "same", "just", "s", "t", "up", "down", "out", "off", "again", "further", "once", "because",
    "while", "during", "before", "after", "above", "below", "between", "through", "against", "until", "de",
];

pub fn fold(c: char) -> Option<char> {
    let c = match c {
        'A'..='Z' => return Some(((c as u8) + 32) as char),
        'a'..='z' | '0'..='9' => return Some(c),
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'ā' | 'ă' | 'ą' => 'a',
        'ç' | 'Ç' | 'ć' | 'č' | 'Č' => 'c',
        'è' | 'é' | 'ê' | 'ë' | 'È' | 'É' | 'Ê' | 'Ë' | 'ē' | 'ė' | 'ę' | 'ě' => 'e',
        'ì' | 'í' | 'î' | 'ï' | 'Ì' | 'Í' | 'Î' | 'Ï' | 'ī' | 'ı' => 'i',
        'ñ' | 'Ñ' | 'ń' | 'ň' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' | 'ō' | 'ő' => 'o',
        'ù' | 'ú' | 'û' | 'ü' | 'Ù' | 'Ú' | 'Û' | 'Ü' | 'ū' | 'ů' | 'ű' => 'u',
        'ý' | 'ÿ' | 'Ý' => 'y',
        'š' | 'Š' | 'ś' | 'ş' => 's',
        'ž' | 'Ž' | 'ź' | 'ż' => 'z',
        'ł' | 'Ł' => 'l',
        'ř' => 'r',
        'ğ' => 'g',
        _ => {
            if c.is_alphanumeric() {
                let mut l = c.to_lowercase();
                return l.next();
            }
            return None;
        }
    };
    Some(c)
}

pub fn hash(s: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= h >> 29;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 32;
    h
}

pub fn stem(w: &mut String) {
    let n = w.len();
    if n <= 3 || !w.is_ascii() || w.bytes().any(|b| b.is_ascii_digit()) {
        return;
    }
    let b = w.as_bytes();
    if w.ends_with("ies") && b[n - 4] != b'e' && b[n - 4] != b'a' {
        w.truncate(n - 3);
        w.push('y');
    } else if w.ends_with("es") && !matches!(b[n - 3], b'a' | b'e' | b'o') {
        w.truncate(n - 1);
    } else if w.ends_with('s') && !matches!(b[n - 2], b'u' | b's') {
        w.truncate(n - 1);
    }
}

pub struct Stop {
    set: rustc_hash::FxHashSet<u64>,
}
impl Stop {
    pub fn new() -> Self {
        Stop { set: STOP.iter().map(|s| hash(s.as_bytes())).collect() }
    }
    pub fn is(&self, h: u64) -> bool {
        self.set.contains(&h)
    }
}

/// Call f(token) for each normalised, stemmed token (stopwords included; caller filters).
pub fn tokens<F: FnMut(&str)>(text: &str, mut f: F) {
    let mut cur = String::with_capacity(32);
    for c in text.chars() {
        match fold(c) {
            Some(x) => cur.push(x),
            None => {
                if !cur.is_empty() {
                    if cur.len() <= 40 {
                        stem(&mut cur);
                        f(&cur);
                    }
                    cur.clear();
                }
            }
        }
    }
    if !cur.is_empty() && cur.len() <= 40 {
        stem(&mut cur);
        f(&cur);
    }
}

/// Normalised title key: folded lowercase tokens joined by one space, no stemming.
pub fn title_key(text: &str) -> String {
    let mut out = String::new();
    let mut cur = String::new();
    for c in text.chars() {
        match fold(c) {
            Some(x) => cur.push(x),
            None => {
                if !cur.is_empty() {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(&cur);
                    cur.clear();
                }
            }
        }
    }
    if !cur.is_empty() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&cur);
    }
    out
}
