//! mkp224o's YAML key format: -y writes keys as YAML documents instead of folders, -Y reads
//! them back into folders.
//!
//! ```text
//! ---
//! hostname: <address>.onion
//! hs_ed25519_public_key: <base64 of the public key file>
//! hs_ed25519_secret_key: <base64 of the secret key file>
//! time: 2026-12-28 06:10:00 Z
//! ```
//! With --rawyaml the keys are base64 of the bare 32-byte public and 64-byte secret key,
//! without the 32-byte file headers.

use crate::output::{address, header, save, Saved};
use curve25519_dalek::{EdwardsPoint, Scalar};
use std::io::BufRead;
use std::path::Path;

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// standard base64 with padding
pub fn b64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |n, (i, &b)| n | (b as u32) << (16 - 8 * i));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(B64[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// standard base64 with padding; None if anything is off
pub fn b64_decode(s: &str) -> Option<Vec<u8>> {
    let s = s.as_bytes();
    if s.len() % 4 != 0 {
        return None;
    }
    let pad = s.iter().rev().take_while(|&&c| c == b'=').count();
    if pad > 2 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    for (ci, chunk) in s.chunks(4).enumerate() {
        let last = ci == s.len() / 4 - 1;
        let mut n = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            let v = if c == b'=' && last && i >= 4 - pad {
                0
            } else {
                B64.iter().position(|&a| a == c)? as u32
            };
            n |= v << (18 - 6 * i);
        }
        let keep = if last { 3 - pad } else { 3 };
        out.extend_from_slice(&n.to_be_bytes()[1..1 + keep]);
    }
    Some(out)
}

/// current UTC time as "YYYY-MM-DD HH:MM:SS Z"
pub fn utc_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    utc_string(secs)
}

fn utc_string(secs: u64) -> String {
    let (days, rem) = ((secs / 86400) as i64, secs % 86400);
    // days since 1970-01-01 to a civil date (Howard Hinnant's algorithm)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02} Z", rem / 3600, rem / 60 % 60, rem % 60)
}

/// one YAML document for a key
pub fn format(addr: &str, pk: &[u8; 32], expanded: &[u8; 64], raw: bool, time: &str) -> String {
    let (public, secret) = if raw {
        (pk.to_vec(), expanded.to_vec())
    } else {
        ([&header("public")[..], pk].concat(), [&header("secret")[..], expanded].concat())
    };
    format!(
        "---\nhostname: {addr}\nhs_ed25519_public_key: {}\nhs_ed25519_secret_key: {}\ntime: {time}\n",
        b64_encode(&public),
        b64_encode(&secret)
    )
}

#[derive(Default)]
struct Record {
    host: Option<String>,
    public: Option<[u8; 32]>,
    secret: Option<[u8; 64]>,
}

impl Record {
    fn any(&self) -> bool {
        self.host.is_some() || self.public.is_some() || self.secret.is_some()
    }
}

/// decodes a key value; non-raw values must carry the right file header
fn key_value(value: &str, kind: &str, len: usize, raw: bool) -> Option<Vec<u8>> {
    let data = b64_decode(value)?;
    if raw {
        return (data.len() == len).then_some(data);
    }
    (data.len() == 32 + len && data[..32] == header(kind)).then(|| data[32..].to_vec())
}

fn valid_hostname(h: &str) -> bool {
    h.len() == 62 && h.ends_with(".onion") && h[..56].bytes().all(|c| matches!(c, b'a'..=b'z' | b'2'..=b'7'))
}

/// reads YAML documents and writes a key folder for each into `dir`; with `only`, just that
/// address. Each record is checked: the public key must come from the secret key and the
/// hostname from the public key. `print` gets each address written.
pub fn import(
    input: impl BufRead,
    dir: &Path,
    only: Option<&str>,
    raw: bool,
    mut print: impl FnMut(&str) -> Result<(), String>,
) -> Result<(), String> {
    let mut rec = Record::default();
    let mut skip = false;
    for (n, line) in input.lines().enumerate() {
        let line = line.map_err(|e| format!("error while reading input: {e}"))?;
        let line = line.trim_end_matches([' ', '\r', '\n']);
        if line.is_empty() {
            continue;
        }
        if line.starts_with("---") {
            if !skip && rec.any() {
                return Err(format!("incomplete record before line {}", n + 1));
            }
            rec = Record::default();
            skip = false;
            continue;
        }
        if skip {
            continue;
        }
        let Some((key, value)) = line.trim_start_matches(' ').split_once(':') else {
            return Err(format!("invalid syntax on line {}", n + 1));
        };
        let mut value = value.trim_start_matches(' ');
        if value.starts_with('!') {
            // skip a YAML tag
            value = value.split_once(' ').map_or("", |(_, rest)| rest).trim_start_matches(' ');
        }
        let bad = |what: &str| format!("invalid {what} on line {}", n + 1);
        match key {
            "hostname" => {
                let h = value.to_ascii_lowercase();
                if !valid_hostname(&h) {
                    return Err(bad("hostname"));
                }
                if only.is_some_and(|o| o.to_ascii_lowercase() != h) {
                    skip = true;
                    continue;
                }
                rec.host = Some(h);
            }
            "hs_ed25519_public_key" => {
                let v = key_value(value, "public", 32, raw).ok_or_else(|| bad("public key"))?;
                rec.public = Some(v.try_into().unwrap());
            }
            "hs_ed25519_secret_key" => {
                let v = key_value(value, "secret", 64, raw).ok_or_else(|| bad("secret key"))?;
                rec.secret = Some(v.try_into().unwrap());
            }
            _ => continue,
        }
        if let (Some(host), Some(public), Some(secret)) = (&rec.host, &rec.public, &rec.secret) {
            let scalar: [u8; 32] = secret[..32].try_into().unwrap();
            let derived = EdwardsPoint::mul_base(&Scalar::from_bytes_mod_order(scalar)).compress().to_bytes();
            if derived != *public || address(public) != *host {
                return Err(format!("keys in the record for {host} don't belong together"));
            }
            match save(dir, host, secret, public) {
                Ok(Saved::Ok) => {}
                Ok(Saved::Exists) => return Err(format!("directory for {host} already exists")),
                Err(e) => return Err(format!("could not save key {host}: {e}")),
            }
            print(host)?;
            if only.is_some() {
                return Ok(());
            }
            // the rest of this document is not needed
            rec = Record::default();
            skip = true;
        }
    }
    if !skip && rec.any() {
        return Err("incomplete record at the end of the input".into());
    }
    if only.is_some() {
        return Err("hostname wasn't found in input".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_rfc4648_vectors() {
        for (input, want) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob", "Zm9vYg=="), ("fooba", "Zm9vYmE="), ("foobar", "Zm9vYmFy")] {
            assert_eq!(b64_encode(input.as_bytes()), want);
            assert_eq!(b64_decode(want).unwrap(), input.as_bytes());
        }
        for bad in ["Zg=", "Z===", "Zm9v!A==", "=Zm9", "Zg==Zg=="] {
            assert!(b64_decode(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn utc_dates() {
        assert_eq!(utc_string(0), "1970-01-01 00:00:00 Z");
        // mkp224o's example timestamp
        assert_eq!(utc_string(1530739880), "2018-07-04 21:31:20 Z");
        assert_eq!(utc_string(951782400), "2000-02-29 00:00:00 Z");
    }

    fn key(seed: u8) -> (String, [u8; 32], [u8; 64]) {
        let mut expanded = [seed; 64];
        expanded[0] &= 248;
        expanded[31] = (expanded[31] & 63) | 64;
        let s: [u8; 32] = expanded[..32].try_into().unwrap();
        let pk = EdwardsPoint::mul_base(&Scalar::from_bytes_mod_order(s)).compress().to_bytes();
        (address(&pk), pk, expanded)
    }

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("mkp224o-rs-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn round_trip_both_formats() {
        for raw in [false, true] {
            let dir = temp_dir(if raw { "yaml-raw" } else { "yaml" });
            let keys = [key(1), key(2)];
            let text: String = keys.iter().map(|(a, p, e)| format(a, p, e, raw, "2026-12-28 00:00:00 Z")).collect();
            let mut printed = Vec::new();
            import(text.as_bytes(), &dir, None, raw, |h| Ok(printed.push(h.to_string()))).unwrap();
            assert_eq!(printed, vec![keys[0].0.clone(), keys[1].0.clone()]);
            for (a, p, e) in &keys {
                let secret = std::fs::read(dir.join(a).join("hs_ed25519_secret_key")).unwrap();
                assert_eq!(&secret[32..], e);
                let public = std::fs::read(dir.join(a).join("hs_ed25519_public_key")).unwrap();
                assert_eq!(&public[32..], p);
            }
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn picks_one_host_and_rejects_bad_input() {
        let dir = temp_dir("yaml-one");
        let (a1, p1, e1) = key(3);
        let (a2, p2, e2) = key(4);
        let text = format(&a1, &p1, &e1, false, "t") + &format(&a2, &p2, &e2, false, "t");
        let mut printed = Vec::new();
        import(text.as_bytes(), &dir, Some(&a2), false, |h| Ok(printed.push(h.to_string()))).unwrap();
        assert_eq!(printed, vec![a2.clone()]);
        assert!(!dir.join(&a1).exists());

        let missing = import(text.as_bytes(), &temp_dir("yaml-miss"), Some(&a1.replace('a', "b")), false, |_| Ok(()));
        assert!(missing.is_err());
        // the last line cut off
        let cut: String = text.lines().take(8).map(|l| format!("{l}\n")).collect();
        assert!(import(cut.as_bytes(), &temp_dir("yaml-cut"), None, false, |_| Ok(())).is_err());
        // public key of another record
        let mixed = format(&a1, &p2, &e1, false, "t");
        assert!(import(mixed.as_bytes(), &temp_dir("yaml-mix"), None, false, |_| Ok(())).is_err());
        assert!(import("not yaml\n".as_bytes(), &temp_dir("yaml-bad"), None, false, |_| Ok(())).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
