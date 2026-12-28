//! The paired search with four candidates computed at once, using AVX2 or NEON.
//! Same math as `search.rs`; only the per-pair arithmetic is vectorised. The center point and
//! the step to the next group stay scalar, because they run once per group.

use crate::field::{batch_invert, Fe};
use crate::field4::{Simd, Fe4, LANES};
use crate::point::Affine;
use crate::search::{key, Tables, CANDS, PAIRS};

/// vectors of pairs per group
const BLOCKS: usize = PAIRS / LANES;
const _: () = assert!(PAIRS % LANES == 0);

pub struct Tables4 {
    x: Vec<Fe4>,
    y: Vec<Fe4>,
    xy: Vec<Fe4>,
    d: Fe4,
}

impl Tables4 {
    pub fn new(tb: &Tables, _simd: Simd) -> Tables4 {
        let pack = |f: &dyn Fn(&Affine) -> Fe| -> Vec<Fe4> {
            (0..BLOCKS)
                .map(|j| {
                    let v: [Fe; LANES] = core::array::from_fn(|k| f(tb.pair(LANES * j + k)));
                    unsafe { Fe4::from_lanes(&v) }
                })
                .collect()
        };
        Tables4 {
            x: pack(&|a| a.x),
            y: pack(&|a| a.y),
            xy: pack(&|a| a.xy),
            d: unsafe { Fe4::broadcast(&tb.curve.d) },
        }
    }
}

pub struct Group4 {
    pub keys: Vec<u128>,
    t: Vec<Fe4>,
    inv: Vec<Fe4>,
    tmp: Vec<Fe4>,
    simd: Simd,
}

impl Group4 {
    pub fn new(simd: Simd) -> Group4 {
        let zero = unsafe { Fe4::broadcast(&Fe::ZERO) };
        Group4 {
            keys: vec![0; CANDS],
            t: vec![zero; BLOCKS],
            inv: vec![zero; BLOCKS],
            tmp: vec![zero; BLOCKS],
            simd,
        }
    }

    pub fn compute(&mut self, tb: &Tables, t4: &Tables4, c: &Affine) -> Affine {
        let _ = self.simd; // proof that the CPU has it
        unsafe { self.compute_simd(tb, t4, c) }
    }

    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    unsafe fn compute_simd(&mut self, tb: &Tables, t4: &Tables4, c: &Affine) -> Affine {
        unsafe {
            let next = tb.step_from(c);
            let one = Fe4::one();

            let k = Fe4::broadcast(&c.xy).mul(&t4.d);
            for j in 0..BLOCKS {
                self.t[j] = k.mul(&t4.xy[j]);
                // uncarried; it is only ever a multiply input until replaced by its inverse
                self.inv[j] = one.sub_lazy(&self.t[j].square());
            }

            // forward pass of the batched inversion, four independent chains
            let mut acc = one;
            for j in 0..BLOCKS {
                self.tmp[j] = acc;
                acc = acc.mul(&self.inv[j]);
            }
            // one scalar inversion covers the four chain products and Z of the next center
            let mut ends: [Fe; LANES + 1] = core::array::from_fn(|k| if k < LANES { acc.lane_fe(k) } else { next.z });
            let mut scratch = [Fe::ZERO; LANES + 1];
            batch_invert(&mut ends, &mut scratch);
            let lane_inv: [Fe; LANES] = core::array::from_fn(|k| ends[k]);
            let mut accinv = Fe4::from_lanes(&lane_inv);
            for j in (0..BLOCKS).rev() {
                let orig = self.inv[j];
                self.inv[j] = accinv.mul(&self.tmp[j]);
                accinv = accinv.mul(&orig);
            }

            let cx = Fe4::broadcast(&c.x);
            let cy = Fe4::broadcast(&c.y);
            self.keys[0] = key(&c.y);
            for j in 0..BLOCKS {
                let a = cy.mul(&t4.y[j]);
                let b = cx.mul(&t4.x[j]);
                // sum times sum and difference times difference, as donna's point addition does
                let yp = a.add_lazy(&b).mul(&one.add_lazy(&self.t[j])).mul(&self.inv[j]);
                let ym = a.sub_lazy(&b).mul(&one.sub_lazy(&self.t[j])).mul(&self.inv[j]);
                let (kp, km) = (yp.low128_x4(), ym.low128_x4());
                for lane in 0..LANES {
                    let i = LANES * j + lane;
                    self.keys[2 * i + 1] = kp[lane].swap_bytes();
                    self.keys[2 * i + 2] = km[lane].swap_bytes();
                }
            }

            let zi = ends[LANES];
            Affine::new(next.x.mul(&zi), next.y.mul(&zi))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::{offset, scalar_plus, Group};
    use curve25519_dalek::{EdwardsPoint, Scalar};

    #[test]
    fn matches_dalek_and_scalar_engine() {
        let Some(simd) = Simd::detect() else {
            eprintln!("no AVX2 on this CPU, skipped");
            return;
        };
        let tb = Tables::new();
        let t4 = Tables4::new(&tb, simd);
        let mut g4 = Group4::new(simd);
        let mut g = Group::new();
        let mut a = [0u8; 32];
        getrandom::fill(&mut a).unwrap();
        a[0] &= 248;
        a[31] = (a[31] & 63) | 64;
        let mut base = 8 * PAIRS as u64;
        let (mut c4, mut c) = (tb.start(&scalar_plus(&a, base)), tb.start(&scalar_plus(&a, base)));
        // two groups, so the step to the next center is covered too
        for _ in 0..2 {
            let n4 = g4.compute(&tb, &t4, &c4);
            let n = g.compute(&tb, &c);
            assert_eq!(g4.keys, g.keys, "SIMD and scalar groups differ");
            for b in 0..CANDS {
                let s = scalar_plus(&a, offset(base, b));
                let pk = EdwardsPoint::mul_base(&Scalar::from_bytes_mod_order(s)).compress().to_bytes();
                assert_eq!(u128::from_be_bytes(pk[..16].try_into().unwrap()), g4.keys[b], "candidate {b}");
            }
            base += 8 * CANDS as u64;
            (c4, c) = (n4, n);
        }
    }

    /// cargo test --release bench_group4 -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_group4() {
        let Some(simd) = Simd::detect() else { return };
        let tb = Tables::new();
        let t4 = Tables4::new(&tb, simd);
        let mut g = Group4::new(simd);
        let mut c = tb.start(&[7u8; 32]);
        for _ in 0..200 {
            c = g.compute(&tb, &t4, &c);
        }
        let n = 4000;
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            c = g.compute(&tb, &t4, &c);
            std::hint::black_box(&g.keys);
        }
        let ns = t0.elapsed().as_nanos() as f64 / (n * CANDS) as f64;
        println!("BENCH {} {ns:.2} ns per candidate, {:.2}M candidates/s", Simd::NAME, 1e3 / ns);
    }
}
