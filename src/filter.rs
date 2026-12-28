//! Address prefix filters. Each filter is the leading bits of the public key; filters of the
//! same length share a sorted list, so matching is one binary search per distinct length.

const ALPHABET: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";
/// 25 characters = 125 bits fit in u128; anything longer would take far beyond any lifetime anyway
pub const MAX_LEN: usize = 25;

pub struct Filters {
    // (mask, sorted values), one entry per distinct filter length
    groups: Vec<(u128, Vec<u128>)>,
    count: usize,
}

/// parses one filter into (value, bit length); value holds the bits at the top of the u128
pub fn parse(filter: &str) -> Result<(u128, u32), String> {
    let f = filter.strip_prefix('^').unwrap_or(filter);
    if f.is_empty() {
        return Err("empty filter".into());
    }
    if f.len() > MAX_LEN {
        return Err(format!("filter \"{f}\" is longer than {MAX_LEN} characters"));
    }
    let mut value = 0u128;
    for (i, ch) in f.bytes().enumerate() {
        let Some(v) = ALPHABET.iter().position(|&a| a == ch.to_ascii_lowercase()) else {
            return Err(format!(
                "filter \"{f}\" has '{}' at position {}; onion addresses use only a-z and 2-7",
                ch as char,
                i + 1
            ));
        };
        value |= (v as u128) << (128 - 5 * (i + 1));
    }
    Ok((value, 5 * f.len() as u32))
}

impl Filters {
    pub fn new(list: &[String]) -> Result<Filters, String> {
        let mut groups: Vec<(u32, Vec<u128>)> = Vec::new();
        for f in list {
            let (value, bits) = parse(f)?;
            match groups.iter_mut().find(|g| g.0 == bits) {
                Some(g) => g.1.push(value),
                None => groups.push((bits, vec![value])),
            }
        }
        let mut count = 0;
        let groups = groups
            .into_iter()
            .map(|(bits, mut v)| {
                v.sort_unstable();
                v.dedup();
                count += v.len();
                (u128::MAX << (128 - bits), v)
            })
            .collect();
        Ok(Filters { groups, count })
    }

    pub fn len(&self) -> usize {
        self.count
    }

    /// `key` is the first 16 bytes of the public key, read as big-endian
    #[inline]
    pub fn matches_key(&self, key: u128) -> bool {
        self.groups.iter().any(|(mask, v)| v.binary_search(&(key & mask)).is_ok())
    }

    #[cfg(test)]
    pub fn matches(&self, pk: &[u8; 32]) -> bool {
        self.matches_key(u128::from_be_bytes(pk[..16].try_into().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::base32;

    fn filters(list: &[&str]) -> Filters {
        Filters::new(&list.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap()
    }

    fn random_key_with_prefix(prefix: &str) -> [u8; 32] {
        let (value, bits) = parse(prefix).unwrap();
        let mut k = [0u8; 32];
        getrandom::fill(&mut k).unwrap();
        let mask = u128::MAX << (128 - bits);
        let head = (u128::from_be_bytes(k[..16].try_into().unwrap()) & !mask) | value;
        k[..16].copy_from_slice(&head.to_be_bytes());
        k
    }

    #[test]
    fn planted_prefixes_always_match() {
        // includes the cases that broke the C filters: one filter starting with another,
        // and filters differing only in the last partial byte
        let list = ["neko", "nekane", "nekochan", "a", "ab", "abcdefghijklmnopqrstuvwxy", "zz7"];
        let f = filters(&list);
        for p in list {
            for _ in 0..2000 {
                let k = random_key_with_prefix(p);
                assert!(base32(&k).starts_with(p));
                assert!(f.matches(&k), "{p} not matched");
            }
        }
    }

    #[test]
    fn non_matching_keys_rejected() {
        let f = filters(&["neko", "nekane"]);
        for _ in 0..20000 {
            let mut k = [0u8; 32];
            getrandom::fill(&mut k).unwrap();
            let a = base32(&k);
            assert_eq!(f.matches(&k), a.starts_with("neko") || a.starts_with("nekane"));
        }
    }

    #[test]
    fn bad_filters_rejected() {
        assert!(parse("neko1").is_err());
        assert!(parse("").is_err());
        assert!(parse(&"a".repeat(MAX_LEN + 1)).is_err());
        assert_eq!(parse("^NEKO").unwrap(), parse("neko").unwrap());
        assert_eq!(filters(&["ab", "ab", "abc"]).len(), 2);
    }
}
