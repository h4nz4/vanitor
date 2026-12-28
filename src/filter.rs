//! Address filters.
//!
//! Prefix filters are the leading bits of the public key, up to 51 characters (255 bits). The
//! search loop only compares the first 128 bits (25 characters) against sorted lists, one per
//! length; the few candidates that pass get the full check on their real public key, which also
//! handles longer filters and multi-word (-N) chains.
//!
//! Regex filters match the base32 text of the key instead (anchored at the start, like
//! mkp224o's PCRE2 build), so they need the full key bytes of every candidate.

use crate::output::base32;
use regex::Regex;

const ALPHABET: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";
/// 51 characters = 255 bits, the most a 32-byte key holds in whole characters (as mkp224o)
pub const MAX_LEN: usize = 51;
/// what fits in the u128 key the search loop compares
const FAST_BITS: u32 = 125;
/// characters in base32 of a 32-byte key
const KEY_CHARS: usize = 52;

/// key bytes in address order: byte 0 first, most significant bit first
pub type Bits = [u8; 32];

/// parses one filter into its bits and its length in bits
pub fn parse(filter: &str) -> Result<(Bits, u32), String> {
    let f = filter.strip_prefix('^').unwrap_or(filter);
    if f.is_empty() {
        return Err("empty filter".into());
    }
    if f.len() > MAX_LEN {
        return Err(format!("filter \"{f}\" is longer than {MAX_LEN} characters"));
    }
    let mut bits = [0u8; 32];
    for (i, ch) in f.bytes().enumerate() {
        let Some(v) = ALPHABET.iter().position(|&a| a == ch.to_ascii_lowercase()) else {
            return Err(format!(
                "filter \"{f}\" has '{}' at position {}; onion addresses use only a-z and 2-7",
                ch as char,
                i + 1
            ));
        };
        for k in 0..5 {
            if v >> (4 - k) & 1 == 1 {
                let p = 5 * i + k;
                bits[p / 8] |= 0x80 >> (p % 8);
            }
        }
    }
    Ok((bits, 5 * f.len() as u32))
}

/// first `len` bits of `b`, the rest zero
fn mask(b: &Bits, len: u32) -> Bits {
    let mut out = [0u8; 32];
    let full = (len / 8) as usize;
    out[..full].copy_from_slice(&b[..full]);
    let rem = len % 8;
    if rem > 0 {
        out[full] = b[full] & (0xFF << (8 - rem));
    }
    out
}

/// `b` shifted towards the start by `n` bits, zeros shifted in at the end
pub fn shl(b: &Bits, n: u32) -> Bits {
    let (bytes, bits) = ((n / 8) as usize, n % 8);
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        let j = i + bytes;
        if j >= 32 {
            break;
        }
        let lo = if bits > 0 && j + 1 < 32 { b[j + 1] >> (8 - bits) } else { 0 };
        *o = b[j] << bits | lo;
    }
    out
}

fn key_of(b: &Bits) -> u128 {
    u128::from_be_bytes(b[..16].try_into().unwrap())
}

pub struct Filters {
    /// first FAST_BITS bits of every filter: (mask, sorted values), one entry per length
    fast: Vec<(u128, Vec<u128>)>,
    /// whole filters: (length in bits, sorted values), one entry per length
    full: Vec<(u32, Vec<Bits>)>,
    names: Vec<String>,
}

impl Filters {
    pub fn new(list: &[String]) -> Result<Filters, String> {
        let mut full: Vec<(u32, Vec<Bits>)> = Vec::new();
        let mut names = Vec::new();
        for f in list {
            let (bits, len) = parse(f)?;
            names.push(f.strip_prefix('^').unwrap_or(f).to_ascii_lowercase());
            match full.iter_mut().find(|g| g.0 == len) {
                Some(g) => g.1.push(bits),
                None => full.push((len, vec![bits])),
            }
        }
        let mut fast: Vec<(u32, Vec<u128>)> = Vec::new();
        for (len, v) in &mut full {
            v.sort_unstable();
            v.dedup();
            let flen = (*len).min(FAST_BITS);
            let m = u128::MAX << (128 - flen);
            let keys = v.iter().map(|b| key_of(b) & m);
            match fast.iter_mut().find(|g| g.0 == flen) {
                Some(g) => g.1.extend(keys),
                None => fast.push((flen, keys.collect())),
            }
        }
        let fast = fast
            .into_iter()
            .map(|(flen, mut v)| {
                v.sort_unstable();
                v.dedup();
                (u128::MAX << (128 - flen), v)
            })
            .collect();
        names.sort();
        names.dedup();
        Ok(Filters { fast, full, names })
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// necessary condition, checked for every candidate: `key` is the first 16 key bytes,
    /// read as big-endian
    #[inline]
    pub fn matches_key(&self, key: u128) -> bool {
        self.fast.iter().any(|(mask, v)| v.binary_search(&(key & mask)).is_ok())
    }

    /// the GPU's necessary condition: first 64 bits of every filter, big-endian, as
    /// (mask, sorted values), one entry per length; longer filters share the 64-bit entry
    pub fn gpu_runs(&self) -> Vec<(u64, Vec<u64>)> {
        let mut runs: Vec<(u32, Vec<u64>)> = Vec::new();
        for (len, v) in &self.full {
            let flen = (*len).min(64);
            let m = u64::MAX << (64 - flen);
            let keys = v.iter().map(|b| u64::from_be_bytes(b[..8].try_into().unwrap()) & m);
            match runs.iter_mut().find(|r| r.0 == flen) {
                Some(r) => r.1.extend(keys),
                None => runs.push((flen, keys.collect())),
            }
        }
        runs.into_iter()
            .map(|(flen, mut v)| {
                v.sort_unstable();
                v.dedup();
                (u64::MAX << (64 - flen), v)
            })
            .collect()
    }

    /// lengths of all filters that match at the start of `b`
    fn lens_at<'a>(&'a self, b: &'a Bits) -> impl Iterator<Item = u32> + 'a {
        self.full.iter().filter(move |(len, v)| v.binary_search(&mask(b, *len)).is_ok()).map(|(len, _)| *len)
    }

    /// whether `pk` starts with `words` filters in a row. Tries every filter that matches at
    /// each step, so "ab" + "cd" is found even when "abc" is also a filter.
    pub fn chain(&self, pk: &Bits, words: usize) -> bool {
        self.chain_from(pk, words, 0)
    }

    fn chain_from(&self, b: &Bits, words: usize, used: u32) -> bool {
        if words == 0 {
            return true;
        }
        // a word may not reach past the 256 real key bits into the zeros shifted in
        self.lens_at(b).any(|len| used + len <= 256 && self.chain_from(&shl(b, len), words - 1, used + len))
    }
}

pub struct Regexes {
    list: Vec<(String, Regex)>,
}

impl Regexes {
    pub fn new(list: &[String]) -> Result<Regexes, String> {
        let list = list
            .iter()
            .map(|p| {
                Regex::new(&format!("^(?:{p})"))
                    .map(|re| (p.clone(), re))
                    .map_err(|e| format!("bad regex \"{p}\": {e}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Regexes { list })
    }

    pub fn names(&self) -> Vec<String> {
        self.list.iter().map(|(p, _)| p.clone()).collect()
    }

    /// necessary condition, checked for every candidate
    pub fn first(&self, y: &Bits) -> bool {
        let s = base32(y);
        self.list.iter().any(|(_, re)| re.is_match(&s))
    }

    /// whether `pk` starts with `words` regex matches in a row; each match continues where the
    /// previous one ended, as in mkp224o
    pub fn chain(&self, pk: &Bits, words: usize) -> bool {
        self.chain_from(pk, words, 0)
    }

    fn chain_from(&self, b: &Bits, words: usize, used: usize) -> bool {
        if words == 0 {
            return true;
        }
        let s = base32(b);
        // only characters that still come from the key, not from zeros shifted in
        let s = &s[..KEY_CHARS - used];
        self.list.iter().any(|(_, re)| {
            re.find(s).is_some_and(|m| {
                let n = m.end();
                self.chain_from(&shl(b, 5 * n as u32), words - 1, used + n)
            })
        })
    }
}

pub enum Matcher {
    Prefix(Filters),
    Regex(Regexes),
}

impl Matcher {
    pub fn needs_full_bytes(&self) -> bool {
        matches!(self, Matcher::Regex(_))
    }

    /// the full check on a real public key
    pub fn full_match(&self, pk: &Bits, words: usize) -> bool {
        match self {
            Matcher::Prefix(f) => f.chain(pk, words),
            Matcher::Regex(r) => r.chain(pk, words),
        }
    }

    pub fn names(&self) -> Vec<String> {
        match self {
            Matcher::Prefix(f) => f.names().to_vec(),
            Matcher::Regex(r) => r.names(),
        }
    }

    /// average candidates per found key, for prefix filters; an estimate, as a filter that
    /// starts another one is counted twice
    pub fn tries_per_key(&self, words: usize) -> Option<f64> {
        let Matcher::Prefix(f) = self else { return None };
        let p: f64 = f.full.iter().map(|(len, v)| v.len() as f64 * 0.5f64.powi(*len as i32)).sum();
        Some(1.0 / p.min(1.0).powi(words as i32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filters(list: &[&str]) -> Filters {
        Filters::new(&list.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap()
    }

    #[test]
    fn tries_per_key_follows_filter_length() {
        let t = |list: &[&str], words| Matcher::Prefix(filters(list)).tries_per_key(words).unwrap();
        assert_eq!(t(&["abc"], 1), 32768.0);
        assert_eq!(t(&["abc", "xyz"], 1), 16384.0);
        assert_eq!(t(&["ab"], 2), 1048576.0);
        assert_eq!(t(&["a", "b", "c", "d"], 1), 8.0);
        assert!(Matcher::Regex(regexes(&["^ab"])).tries_per_key(1).is_none());
    }

    fn regexes(list: &[&str]) -> Regexes {
        Regexes::new(&list.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap()
    }

    /// random key whose address starts with `prefix`
    fn plant(prefix: &str) -> Bits {
        let (bits, len) = parse(prefix).unwrap();
        let mut k = [0u8; 32];
        getrandom::fill(&mut k).unwrap();
        // prefix bits, then the random bits after them
        for p in 0..len as usize {
            let bit = 0x80 >> (p % 8);
            k[p / 8] = (k[p / 8] & !bit) | (bits[p / 8] & bit);
        }
        k
    }

    #[test]
    fn planted_prefixes_always_match() {
        // includes the cases that broke the C filters: one filter starting with another,
        // and filters differing only in the last partial byte; plus filters past 25 characters
        let long = "abcdefghijklmnopqrstuvwxyz234567abcdefghijklmnopqrs";
        assert_eq!(long.len(), MAX_LEN);
        let list = ["neko", "nekane", "nekochan", "a", "ab", "abcdefghijklmnopqrstuvwxy", "zz7", "zzzzzzzzzzzzzzzzzzzzzzzzzz2", long];
        let f = filters(&list);
        for p in list {
            for _ in 0..500 {
                let k = plant(p);
                assert!(base32(&k).starts_with(p));
                assert!(f.matches_key(key_of(&k)), "{p}: fast check");
                assert!(f.chain(&k, 1), "{p}: full check");
            }
        }
    }

    #[test]
    fn non_matching_keys_rejected() {
        let f = filters(&["neko", "nekane", "zzzzzzzzzzzzzzzzzzzzzzzzzzzz"]);
        for _ in 0..20000 {
            let mut k = [0u8; 32];
            getrandom::fill(&mut k).unwrap();
            let a = base32(&k);
            let want = a.starts_with("neko") || a.starts_with("nekane");
            assert_eq!(f.chain(&k, 1), want);
            if want {
                assert!(f.matches_key(key_of(&k)));
            }
        }
        // past 25 characters only the full check can tell
        let k = plant("zzzzzzzzzzzzzzzzzzzzzzzzzzza");
        assert!(f.matches_key(key_of(&k)));
        assert!(!f.chain(&k, 1));
    }

    #[test]
    fn gpu_runs_accept_every_match() {
        let list = ["neko", "nekane", "a", "abcdefghijklm", "zzzzzzzzzzzzzzzzzzzzzzzzzz2"];
        let f = filters(&list);
        let runs = f.gpu_runs();
        let hit = |k: &Bits| {
            let key = u64::from_be_bytes(k[..8].try_into().unwrap());
            runs.iter().any(|(m, v)| v.binary_search(&(key & m)).is_ok())
        };
        for p in list {
            for _ in 0..200 {
                assert!(hit(&plant(p)), "{p}");
            }
        }
        assert!(!hit(&plant("nekx")));
        assert!(!hit(&plant("zzzzzzzzzzzy")));
        assert_eq!(runs.iter().map(|r| r.1.len()).sum::<usize>(), 5);
        // 12 characters (60 bits) are checked whole on the GPU; past 64 bits only the start is
        let f12 = filters(&["abcdefghijkl", "zzzzzzzzzzzzzzz"]);
        let runs = f12.gpu_runs();
        let hit = |k: &Bits| {
            let key = u64::from_be_bytes(k[..8].try_into().unwrap());
            runs.iter().any(|(m, v)| v.binary_search(&(key & m)).is_ok())
        };
        assert!(!hit(&plant("abcdefghijkm")));
        assert!(hit(&plant("zzzzzzzzzzzzzq")), "past 64 bits the host must decide");
    }

    #[test]
    fn word_chains_backtrack() {
        let f = filters(&["ab", "abc", "d"]);
        let k = plant("abcd");
        assert!(f.chain(&k, 2), "abc + d");
        assert!(!filters(&["ab", "d"]).chain(&k, 2), "ab + c is not a chain");
        assert!(f.chain(&plant("abdab"), 3));
        assert!(!f.chain(&plant("abdx"), 3));
    }

    #[test]
    fn chains_stop_at_the_end_of_the_key() {
        // an all-zero key is "aaa...", 51 full characters plus one bit
        let f = filters(&["a"]);
        assert!(f.chain(&[0u8; 32], 51));
        assert!(!f.chain(&[0u8; 32], 52), "would need bits past the key");
        let r = regexes(&["a"]);
        assert!(r.chain(&[0u8; 32], 52));
        assert!(!r.chain(&[0u8; 32], 53));
    }

    #[test]
    fn regex_filters() {
        let r = regexes(&["s(ka|ki)", "neko[2-7]"]);
        assert!(r.first(&plant("skab")));
        assert!(r.first(&plant("skix")));
        assert!(r.first(&plant("neko5")));
        assert!(!r.first(&plant("sko")));
        assert!(!r.first(&plant("xska")), "anchored at the start");
        let r = regexes(&["ab", "c+"]);
        assert!(r.chain(&plant("abccd"), 2));
        assert!(!r.chain(&plant("abd"), 2));
        assert!(Regexes::new(&["(".to_string()]).is_err());
    }

    #[test]
    fn bad_filters_rejected() {
        assert!(parse("neko1").is_err());
        assert!(parse("").is_err());
        assert!(parse(&"a".repeat(MAX_LEN + 1)).is_err());
        assert_eq!(parse("^NEKO").unwrap(), parse("neko").unwrap());
        assert_eq!(filters(&["ab", "ab", "abc"]).len(), 2);
    }

    #[test]
    fn shift_and_mask() {
        let mut b = [0u8; 32];
        b[0] = 0b1011_0000;
        b[1] = 0xFF;
        assert_eq!(shl(&b, 1)[0], 0b0110_0001);
        assert_eq!(shl(&b, 8)[0], 0xFF);
        assert_eq!(shl(&b, 256), [0u8; 32]);
        assert_eq!(mask(&b, 3)[0], 0b1010_0000);
        assert_eq!(mask(&b, 3)[1], 0);
    }
}
