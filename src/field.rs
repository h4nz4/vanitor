//! Arithmetic modulo p = 2^255 - 19, on top of fiat-crypto's verified code.
//! `Fe` is fully carried; `Loose` is the result of add/sub, which can go straight into a multiplication.

use fiat_crypto::curve25519_64::*;

#[derive(Clone, Copy)]
pub struct Fe(fiat_25519_tight_field_element);

#[derive(Clone, Copy)]
pub struct Loose(fiat_25519_loose_field_element);

impl Fe {
    pub const ZERO: Fe = Fe(fiat_25519_tight_field_element([0; 5]));
    pub const ONE: Fe = Fe(fiat_25519_tight_field_element([1, 0, 0, 0, 0]));

    #[inline]
    pub fn loose(&self) -> Loose {
        let mut out = fiat_25519_loose_field_element([0; 5]);
        fiat_25519_relax(&mut out, &self.0);
        Loose(out)
    }

    #[inline]
    pub fn mul(&self, other: &Fe) -> Fe {
        self.loose().mul(&other.loose())
    }

    #[inline]
    pub fn square(&self) -> Fe {
        let mut out = fiat_25519_tight_field_element([0; 5]);
        fiat_25519_carry_square(&mut out, &self.loose().0);
        Fe(out)
    }

    #[inline]
    pub fn add(&self, other: &Fe) -> Loose {
        let mut out = fiat_25519_loose_field_element([0; 5]);
        fiat_25519_add(&mut out, &self.0, &other.0);
        Loose(out)
    }

    #[inline]
    pub fn sub(&self, other: &Fe) -> Loose {
        let mut out = fiat_25519_loose_field_element([0; 5]);
        fiat_25519_sub(&mut out, &self.0, &other.0);
        Loose(out)
    }

    pub fn neg(&self) -> Fe {
        let mut out = fiat_25519_loose_field_element([0; 5]);
        fiat_25519_opp(&mut out, &self.0);
        Loose(out).carry()
    }

    /// canonical little-endian encoding
    pub fn to_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        fiat_25519_to_bytes(&mut out, &self.0);
        out
    }

    /// low 128 bits of the value, without full reduction: limbs are < 2^51 (+ a little), so the
    /// value is below 2p and differs from the canonical one only if it is >= p, which needs
    /// canonical < 19 (chance 2^-250). Callers must confirm with `to_bytes` before relying on it.
    #[inline]
    pub fn low128(&self) -> u128 {
        let l = &(self.0).0;
        (l[0] as u128).wrapping_add((l[1] as u128) << 51).wrapping_add((l[2] as u128) << 102)
    }

    /// top bit of `bytes` is ignored
    pub fn from_bytes(bytes: &[u8; 32]) -> Fe {
        let mut b = *bytes;
        b[31] &= 0x7F;
        let mut out = fiat_25519_tight_field_element([0; 5]);
        fiat_25519_from_bytes(&mut out, &b);
        Fe(out)
    }

    #[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub fn low128_canonical(&self) -> u128 {
        u128::from_le_bytes(self.to_bytes()[..16].try_into().unwrap())
    }

    pub fn from_u64(v: u64) -> Fe {
        let mut b = [0u8; 32];
        b[..8].copy_from_slice(&v.to_le_bytes());
        Fe::from_bytes(&b)
    }

    #[cfg(test)]
    pub fn is_negative(&self) -> bool {
        self.to_bytes()[0] & 1 == 1
    }

    #[cfg(test)]
    pub fn eq(&self, other: &Fe) -> bool {
        self.to_bytes() == other.to_bytes()
    }

    fn pow2k(&self, k: u32) -> Fe {
        let mut r = *self;
        for _ in 0..k {
            r = r.square();
        }
        r
    }

    /// self^(p-2); self must not be zero
    pub fn invert(&self) -> Fe {
        let z = self;
        let a = z.square(); // 2
        let b = a.pow2k(2).mul(z); // 9
        let a = b.mul(&a); // 11
        let b = a.square().mul(&b); // 2^5 - 1
        let b = b.pow2k(5).mul(&b); // 2^10 - 1
        let c = b.pow2k(10).mul(&b); // 2^20 - 1
        let t = c.pow2k(20).mul(&c); // 2^40 - 1
        let b = t.pow2k(10).mul(&b); // 2^50 - 1
        let c = b.pow2k(50).mul(&b); // 2^100 - 1
        let t = c.pow2k(100).mul(&c); // 2^200 - 1
        let b = t.pow2k(50).mul(&b); // 2^250 - 1
        b.pow2k(5).mul(&a) // 2^255 - 21 = p - 2
    }
}

impl Loose {
    #[inline]
    pub fn mul(&self, other: &Loose) -> Fe {
        let mut out = fiat_25519_tight_field_element([0; 5]);
        fiat_25519_carry_mul(&mut out, &self.0, &other.0);
        Fe(out)
    }

    #[inline]
    pub fn carry(&self) -> Fe {
        let mut out = fiat_25519_tight_field_element([0; 5]);
        fiat_25519_carry(&mut out, &self.0);
        Fe(out)
    }
}

/// Montgomery's trick: inverts every element with one inversion and 3 multiplications each.
/// Runs 4 interleaved chains, because one chain waits on each multiplication in turn.
/// No element may be zero. `tmp` must be at least as long as `v`.
pub fn batch_invert(v: &mut [Fe], tmp: &mut [Fe]) {
    const W: usize = 4;
    let n = v.len();
    let mut acc = [Fe::ONE; W];
    for i in 0..n {
        tmp[i] = acc[i % W];
        acc[i % W] = acc[i % W].mul(&v[i]);
    }
    // invert the W chain products with one inversion
    let mut before = [Fe::ONE; W];
    let mut all = Fe::ONE;
    for w in 0..W {
        before[w] = all;
        all = all.mul(&acc[w]);
    }
    let mut inv = all.invert();
    let mut accinv = [Fe::ZERO; W];
    for w in (0..W).rev() {
        accinv[w] = inv.mul(&before[w]);
        inv = inv.mul(&acc[w]);
    }
    for i in (0..n).rev() {
        let orig = v[i];
        v[i] = accinv[i % W].mul(&tmp[i]);
        accinv[i % W] = accinv[i % W].mul(&orig);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn random_fe() -> Fe {
        let mut b = [0u8; 32];
        getrandom::fill(&mut b).unwrap();
        Fe::from_bytes(&b)
    }

    #[test]
    fn invert_gives_one() {
        for _ in 0..100 {
            let x = random_fe();
            assert!(x.mul(&x.invert()).eq(&Fe::ONE));
        }
    }

    #[test]
    fn batch_invert_matches_single() {
        // lengths around the chain count, so every remainder is covered
        for len in [1, 2, 3, 4, 5, 6, 7, 37] {
            batch_invert_len(len);
        }
    }

    fn batch_invert_len(len: usize) {
        let orig: Vec<Fe> = (0..len).map(|_| random_fe()).collect();
        let mut v = orig.clone();
        let mut tmp = vec![Fe::ZERO; v.len()];
        batch_invert(&mut v, &mut tmp);
        for (a, b) in orig.iter().zip(&v) {
            assert!(a.invert().eq(b));
        }
    }

    /// cargo test --release bench_mul -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_mul() {
        let n = 20_000_000u32;
        let mut v: Vec<Fe> = (0..8).map(|_| random_fe()).collect();
        let k = random_fe();
        let t0 = std::time::Instant::now();
        for _ in 0..n / 8 {
            for x in v.iter_mut() {
                *x = x.mul(&k); // 8 independent chains
            }
        }
        let thr = t0.elapsed().as_nanos() as f64 / n as f64;
        std::hint::black_box(&v);
        let mut x = v[0];
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            x = x.mul(&k); // one dependent chain
        }
        let lat = t0.elapsed().as_nanos() as f64 / n as f64;
        std::hint::black_box(x);
        println!("BENCH mul: {thr:.2} ns throughput, {lat:.2} ns latency");
    }

    #[test]
    fn byte_round_trip_and_reduction() {
        let x = random_fe();
        assert!(Fe::from_bytes(&x.to_bytes()).eq(&x));
        // p itself encodes to zero
        let mut p = [0xFFu8; 32];
        p[0] = 0xED;
        p[31] = 0x7F;
        assert_eq!(Fe::from_bytes(&p).to_bytes(), [0u8; 32]);
        assert!(Fe::ONE.neg().add(&Fe::ONE).carry().eq(&Fe::ZERO));
    }
}
