//! Onion address and the key files Tor reads.

use sha3::{Digest, Sha3_256};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const ALPHABET: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";

/// RFC 4648 base32, lowercase, no padding
pub fn base32(data: &[u8]) -> String {
    let mut out = String::with_capacity((data.len() * 8).div_ceil(5));
    let (mut buf, mut bits) = (0u32, 0);
    for &b in data {
        buf = buf << 8 | b as u32;
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(ALPHABET[(buf >> bits & 31) as usize] as char);
        }
    }
    if bits > 0 {
        out.push(ALPHABET[(buf << (5 - bits) & 31) as usize] as char);
    }
    out
}

/// v3 address: base32(pubkey | checksum | version) + ".onion"
pub fn address(pk: &[u8; 32]) -> String {
    let mut h = Sha3_256::new();
    h.update(b".onion checksum");
    h.update(pk);
    h.update([3u8]);
    let sum = h.finalize();
    let mut raw = [0u8; 35];
    raw[..32].copy_from_slice(pk);
    raw[32..34].copy_from_slice(&sum[..2]);
    raw[34] = 3;
    base32(&raw) + ".onion"
}

/// the 32-byte header of Tor's key files, `kind` is "public" or "secret"
pub fn header(kind: &str) -> [u8; 32] {
    let mut h = [0u8; 32];
    let s = format!("== ed25519v1-{kind}: type0 ==");
    h[..s.len()].copy_from_slice(s.as_bytes());
    h
}

fn write_file(path: &Path, data: &[u8], secret: bool) -> io::Result<()> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(if secret { 0o600 } else { 0o666 });
    }
    #[cfg(not(unix))]
    let _ = secret;
    let mut f = opts.open(path)?;
    f.write_all(data)?;
    f.sync_all()
}

pub enum Saved {
    Ok,
    Exists,
}

/// writes `dir/<address>/{hs_ed25519_secret_key, hs_ed25519_public_key, hostname}`;
/// `expanded` is the 64-byte expanded secret key (scalar, then hash prefix)
pub fn save(dir: &Path, addr: &str, expanded: &[u8; 64], pk: &[u8; 32]) -> io::Result<Saved> {
    let keydir: PathBuf = dir.join(addr);
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    match builder.create(&keydir) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Ok(Saved::Exists),
        Err(e) => return Err(e),
    }
    let result = (|| {
        let mut secret = header("secret").to_vec();
        secret.extend_from_slice(expanded);
        write_file(&keydir.join("hs_ed25519_secret_key"), &secret, true)?;
        let mut public = header("public").to_vec();
        public.extend_from_slice(pk);
        write_file(&keydir.join("hs_ed25519_public_key"), &public, false)?;
        write_file(&keydir.join("hostname"), format!("{addr}\n").as_bytes(), false)
    })();
    if result.is_err() {
        // a half-written key is useless, and its folder would block saving it again
        let _ = fs::remove_dir_all(&keydir);
    }
    result.map(|()| Saved::Ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base32_rfc4648_vectors() {
        // RFC 4648 test vectors, lowercased and without padding
        for (input, want) in [("", ""), ("f", "my"), ("fo", "mzxq"), ("foo", "mzxw6"), ("foob", "mzxw6yq"), ("fooba", "mzxw6ytb"), ("foobar", "mzxw6ytboi")] {
            assert_eq!(base32(input.as_bytes()), want);
        }
    }

    #[test]
    fn known_address() {
        // public key and address from the Tor rend-spec v3 test vector (torspec, hs address encoding)
        let pk: [u8; 32] = hex32("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a");
        assert_eq!(address(&pk), "25njqamcweflpvkl73j4szahhihoc4xt3ktcgjnpaingr5yhkenl5sid.onion");
    }

    fn hex32(s: &str) -> [u8; 32] {
        let mut b = [0u8; 32];
        for (i, o) in b.iter_mut().enumerate() {
            *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
        }
        b
    }

    #[test]
    fn headers_are_32_bytes_with_zero_padding() {
        let h = header("secret");
        assert_eq!(&h[..29], b"== ed25519v1-secret: type0 ==");
        assert_eq!(&h[29..], &[0, 0, 0]);
    }
}
