//! Passphrase mode, compatible with mkp224o: the same passphrase searches the same keys.
//!
//! The passphrase goes through Argon2id (48 passes, 64 MiB, zero salt, as mkp224o) to a 32-byte
//! starting seed. Seed number i is that seed plus i, as a little-endian number, and each seed
//! covers secret scalar offsets 0, 8, ..., 2^24 - 8. A checkpoint file stores how many seeds
//! are finished, as a 32-byte little-endian number, the same format mkp224o uses.

use argon2::{Algorithm, Argon2, Params, Version};
use sha2::{Digest, Sha256};
use std::io;
use std::path::Path;
use std::sync::Mutex;

/// scalar offsets searched per seed
pub const SEED_SPAN: u64 = 1 << 24;

pub fn expand(pass: &str) -> Result<[u8; 32], String> {
    let params = Params::new(64 * 1024, 48, 1, Some(32)).map_err(|e| e.to_string())?;
    let mut out = [0u8; 32];
    Argon2::new(Algorithm::Argon2id, Version::V0x13, params)
        .hash_password_into(pass.as_bytes(), &[0u8; 16], &mut out)
        .map_err(|e| format!("passphrase expansion failed: {e}"))?;
    Ok(out)
}

/// little-endian `orig + idx`
pub fn seed_at(orig: &[u8; 32], idx: u64) -> [u8; 32] {
    let mut out = *orig;
    let mut carry = idx as u128;
    for b in out.iter_mut() {
        carry += *b as u128;
        *b = carry as u8;
        carry >>= 8;
    }
    out
}

/// new second half of the expanded key, so keys from one seed don't share it (as mkp224o)
pub fn reseed_right(right: &[u8; 32]) -> [u8; 32] {
    let mut fresh = [0u8; 32];
    getrandom::fill(&mut fresh).expect("system random generator failed");
    let mut h = Sha256::new();
    h.update(right);
    h.update(fresh);
    let mut out = [0u8; 32];
    out.copy_from_slice(&h.finalize());
    out
}

/// hands out seeds and knows which are finished
pub struct Seeds {
    orig: [u8; 32],
    // (last seed handed out, seed each thread works on, 0 if none yet)
    state: Mutex<(u64, Vec<u64>)>,
}

impl Seeds {
    /// `done` seeds are already finished, e.g. from a checkpoint
    pub fn new(orig: [u8; 32], done: u64, threads: usize) -> Seeds {
        Seeds { orig, state: Mutex::new((done, vec![0; threads])) }
    }

    /// the thread's previous seed is finished; returns its next one
    pub fn take(&self, thread: usize) -> [u8; 32] {
        let mut s = self.state.lock().unwrap();
        s.0 += 1;
        let idx = s.0;
        s.1[thread] = idx;
        seed_at(&self.orig, idx)
    }

    /// how many seeds are certainly finished; seeds still being searched count as not finished,
    /// so resuming never skips any
    pub fn finished(&self) -> u64 {
        let s = self.state.lock().unwrap();
        s.1.iter().filter(|&&a| a > 0).min().map_or(s.0, |&m| m - 1)
    }
}

pub fn read_checkpoint(path: &Path) -> Result<Option<u64>, String> {
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("could not read checkpoint file \"{}\": {e}", path.display())),
    };
    if data.len() != 32 {
        return Err(format!("checkpoint file \"{}\" is not 32 bytes", path.display()));
    }
    if data[8..].iter().any(|&b| b != 0) {
        return Err(format!("checkpoint file \"{}\" is too far along to resume", path.display()));
    }
    Ok(Some(u64::from_le_bytes(data[..8].try_into().unwrap())))
}

/// written to a temporary file first, so a crash can't leave a broken checkpoint
pub fn write_checkpoint(path: &Path, done: u64) -> io::Result<()> {
    let mut data = [0u8; 32];
    data[..8].copy_from_slice(&done.to_le_bytes());
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = Path::new(&tmp);
    {
        let mut f = std::fs::File::create(tmp)?;
        io::Write::write_all(&mut f, &data)?;
        f.sync_all()?;
    }
    std::fs::rename(tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_addition_carries() {
        let mut orig = [0u8; 32];
        orig[0] = 0xFF;
        orig[1] = 0xFF;
        let s = seed_at(&orig, 1);
        assert_eq!(&s[..3], &[0, 0, 1]);
        assert_eq!(seed_at(&[0xFF; 32], 1), [0u8; 32]);
    }

    #[test]
    fn finished_ignores_seeds_in_progress() {
        let s = Seeds::new([0; 32], 10, 3);
        assert_eq!(s.finished(), 10);
        s.take(0); // 11
        s.take(1); // 12
        s.take(2); // 13
        assert_eq!(s.finished(), 10);
        s.take(0); // 11 done, now 14
        assert_eq!(s.finished(), 11);
        s.take(1); // 12 done, now 15
        s.take(2); // 13 done, now 16
        assert_eq!(s.finished(), 13);
    }

    #[test]
    fn checkpoint_round_trip() {
        let dir = std::env::temp_dir().join(format!("mkp224o-rs-cp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("cp");
        assert_eq!(read_checkpoint(&p).unwrap(), None);
        write_checkpoint(&p, 123456789).unwrap();
        assert_eq!(read_checkpoint(&p).unwrap(), Some(123456789));
        write_checkpoint(&p, 5).unwrap();
        assert_eq!(read_checkpoint(&p).unwrap(), Some(5));
        std::fs::write(&p, [1u8; 31]).unwrap();
        assert!(read_checkpoint(&p).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
