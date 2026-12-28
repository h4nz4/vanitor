//! Paired search. Candidates are P + i*Q and P - i*Q around a center P, with Q = 8*B.
//! With t = d*x1*y1*x2*y2:
//!   y(P + Q) = (y1*y2 + x1*x2) / (1 - t)
//!   y(P - Q) = (y1*y2 - x1*x2) / (1 + t)
//! Both share their products and one inversion of (1 - t)(1 + t), batched over the group,
//! so a candidate costs about 5 field multiplications.

use crate::field::{batch_invert, Fe};
use crate::point::{Affine, Curve, Point};

pub const PAIRS: usize = 1024;
/// candidates per group: center, +1, -1, +2, -2, ...
pub const CANDS: usize = 2 * PAIRS + 1;

pub struct Tables {
    pub curve: Curve,
    /// affine i*8*B for i = 1..=PAIRS
    table: Vec<Affine>,
    /// distance between centers, CANDS*8*B
    step: Point,
}

impl Tables {
    pub fn new() -> Tables {
        let curve = Curve::new();
        let mut s = [0u8; 32];
        s[0] = 8;
        let q = curve.mul_base(&s);
        let mut p = q;
        let mut table = Vec::with_capacity(PAIRS);
        for _ in 0..PAIRS {
            table.push(p.affine());
            p = curve.add(&p, &q);
        }
        let step = curve.mul_base(&scalar_plus(&[0u8; 32], 8 * CANDS as u64));
        Tables { curve, table, step }
    }

    pub fn start(&self, scalar: &[u8; 32]) -> Affine {
        self.curve.mul_base(scalar).affine()
    }

    /// affine (i+1)*8*B
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub fn pair(&self, i: usize) -> &Affine {
        &self.table[i]
    }

    /// center of the next group, still projective
    pub fn step_from(&self, c: &Affine) -> Point {
        self.curve.add(&c.point(), &self.step)
    }
}

/// first 16 bytes of the public key as big-endian u128 (what filters compare), from a y value
#[inline]
pub fn key(y: &Fe) -> u128 {
    y.low128().swap_bytes()
}

/// per-thread buffers
pub struct Group {
    /// filter key of every candidate, see `key`; may be wrong with chance 2^-250, so matches
    /// are confirmed against the full public key
    pub keys: Vec<u128>,
    /// whole y bytes (without the x sign bit) of every candidate, only for regex filters
    pub ys: Option<Vec<[u8; 32]>>,
    t: Vec<Fe>,
    inv: Vec<Fe>,
    tmp: Vec<Fe>,
}

impl Group {
    pub fn new() -> Group {
        Group {
            keys: vec![0; CANDS],
            ys: None,
            t: vec![Fe::ZERO; PAIRS],
            inv: vec![Fe::ZERO; PAIRS + 1],
            tmp: vec![Fe::ZERO; PAIRS + 1],
        }
    }

    /// also fills `ys`, which costs a full reduction per candidate
    pub fn new_full() -> Group {
        Group { ys: Some(vec![[0u8; 32]; CANDS]), ..Group::new() }
    }

    /// fills `keys` for every candidate around `c`, returns the next center
    pub fn compute(&mut self, tb: &Tables, c: &Affine) -> Affine {
        let next = tb.step_from(c);
        // Z of next center gets inverted together with the batch
        self.inv[PAIRS] = next.z;

        let k = c.xy.mul(&tb.curve.d);
        for i in 0..PAIRS {
            self.t[i] = k.mul(&tb.table[i].xy);
            self.inv[i] = Fe::ONE.sub(&self.t[i].square()).carry();
        }
        batch_invert(&mut self.inv, &mut self.tmp);

        self.keys[0] = key(&c.y);
        if let Some(ys) = &mut self.ys {
            ys[0] = c.y.to_bytes();
        }
        for i in 0..PAIRS {
            let q = &tb.table[i];
            let a = c.y.mul(&q.y);
            let b = c.x.mul(&q.x);
            let yp = a.add(&b).mul(&Fe::ONE.add(&self.t[i])).mul(&self.inv[i]);
            self.keys[2 * i + 1] = key(&yp);
            let ym = a.sub(&b).mul(&Fe::ONE.sub(&self.t[i])).mul(&self.inv[i]);
            self.keys[2 * i + 2] = key(&ym);
            if let Some(ys) = &mut self.ys {
                ys[2 * i + 1] = yp.to_bytes();
                ys[2 * i + 2] = ym.to_bytes();
            }
        }

        let zi = self.inv[PAIRS];
        Affine::new(next.x.mul(&zi), next.y.mul(&zi))
    }
}

/// scalar offset of candidate `b` in a group whose center is at offset `base`
#[inline]
pub fn offset(base: u64, b: usize) -> u64 {
    let i = b.div_ceil(2) as u64;
    if b % 2 == 1 { base + 8 * i } else { base - 8 * i }
}

/// little-endian 256-bit add
pub fn scalar_plus(s: &[u8; 32], v: u64) -> [u8; 32] {
    let mut out = *s;
    let mut carry = v as u128;
    for b in out.iter_mut() {
        carry += *b as u128;
        *b = carry as u8;
        carry >>= 8;
    }
    out
}

/// whether a secret scalar still has the form ed25519 key expansion produces
pub fn clamped(s: &[u8; 32]) -> bool {
    s[0] & 7 == 0 && s[31] & 0xC0 == 0x40
}

#[cfg(test)]
mod tests {
    use super::*;
    use curve25519_dalek::{EdwardsPoint, Scalar};

    #[test]
    fn every_candidate_matches_dalek() {
        // two consecutive groups, so the step to the next center is covered too
        let tb = Tables::new();
        let mut g = Group::new();
        let mut a = [0u8; 32];
        getrandom::fill(&mut a).unwrap();
        a[0] &= 248;
        a[31] = (a[31] & 63) | 64;
        let mut base = 8 * PAIRS as u64;
        let mut center = tb.start(&scalar_plus(&a, base));
        for _ in 0..2 {
            let next = g.compute(&tb, &center);
            for b in 0..CANDS {
                let s = scalar_plus(&a, offset(base, b));
                let pk = EdwardsPoint::mul_base(&Scalar::from_bytes_mod_order(s)).compress().to_bytes();
                assert_eq!(u128::from_be_bytes(pk[..16].try_into().unwrap()), g.keys[b], "candidate {b}");
            }
            base += 8 * CANDS as u64;
            center = next;
        }
    }

    /// cargo test --release bench_group -- --ignored --nocapture (pin to one core for stable numbers)
    #[test]
    #[ignore]
    fn bench_group() {
        let tb = Tables::new();
        let mut g = Group::new();
        let mut c = tb.start(&[7u8; 32]);
        for _ in 0..200 {
            c = g.compute(&tb, &c);
        }
        let n = 4000;
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            c = g.compute(&tb, &c);
            std::hint::black_box(&g.keys);
        }
        let ns = t0.elapsed().as_nanos() as f64 / (n * CANDS) as f64;
        println!("BENCH {ns:.2} ns per candidate, {:.2}M candidates/s", 1e3 / ns);
    }

    #[test]
    fn offsets_cover_range_once() {
        let mut v: Vec<u64> = (0..CANDS).map(|b| offset(8 * PAIRS as u64, b)).collect();
        v.sort_unstable();
        assert_eq!(v, (0..CANDS as u64).map(|i| 8 * i).collect::<Vec<_>>());
    }
}
