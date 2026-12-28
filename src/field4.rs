//! Four field elements at once with AVX2.
//!
//! fiat-crypto's 5x51 layout needs 64x64 multiplies, which AVX2 does not have, so this uses
//! ed25519-donna's 10-limb 26/25-bit layout: each limb is one `__m256i` holding four 32-bit
//! values in 64-bit lanes, and `vpmuludq` gives four 32x32->64 products at a time.
//! The multiply, its carry chain and the limb bounds follow donna's 32-bit code
//! (`curve25519-donna-32bit.h`); add and sub always carry, so multiply inputs stay in range.

#![cfg(target_arch = "x86_64")]

use crate::field::Fe;
use core::arch::x86_64::*;

pub const LANES: usize = 4;

#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct Fe4 {
    l: [__m256i; 10],
}

const MASK26: u64 = (1 << 26) - 1;
const MASK25: u64 = (1 << 25) - 1;
// 2*p per limb, so subtraction stays non-negative
const TWO_P0: u64 = 0x07ffffda;
const TWO_P_ODD: u64 = 0x03fffffe;
const TWO_P_EVEN: u64 = 0x07fffffe;

/// Everything here requires AVX2; callers check for it once (see `Simd`).
#[target_feature(enable = "avx2")]
unsafe fn splat(v: u64) -> __m256i {
    _mm256_set1_epi64x(v as i64)
}

#[target_feature(enable = "avx2")]
unsafe fn limbs_of(fe: &Fe) -> [u64; 10] {
    // donna's curve25519_expand: little-endian bytes into 26/25-bit limbs
    let b = fe.to_bytes();
    let w = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as u64;
    let (x0, x1, x2, x3) = (w(0), w(4), w(8), w(12));
    let (x4, x5, x6, x7) = (w(16), w(20), w(24), w(28));
    [
        x0 & 0x3ffffff,
        ((x1 << 32 | x0) >> 26) & 0x1ffffff,
        ((x2 << 32 | x1) >> 19) & 0x3ffffff,
        ((x3 << 32 | x2) >> 13) & 0x1ffffff,
        (x3 >> 6) & 0x3ffffff,
        x4 & 0x1ffffff,
        ((x5 << 32 | x4) >> 25) & 0x3ffffff,
        ((x6 << 32 | x5) >> 19) & 0x1ffffff,
        ((x7 << 32 | x6) >> 12) & 0x3ffffff,
        (x7 >> 6) & 0x1ffffff,
    ]
}

impl Fe4 {
    /// same value in all four lanes
    #[target_feature(enable = "avx2")]
    pub unsafe fn broadcast(fe: &Fe) -> Fe4 {
        unsafe {
            let v = limbs_of(fe);
            Fe4 { l: core::array::from_fn(|i| splat(v[i])) }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn from_lanes(fes: &[Fe; LANES]) -> Fe4 {
        unsafe {
            let v: [[u64; 10]; LANES] = core::array::from_fn(|k| limbs_of(&fes[k]));
            Fe4 {
                l: core::array::from_fn(|i| {
                    _mm256_set_epi64x(v[3][i] as i64, v[2][i] as i64, v[1][i] as i64, v[0][i] as i64)
                }),
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn one() -> Fe4 {
        unsafe {
            let mut l = [splat(0); 10];
            l[0] = splat(1);
            Fe4 { l }
        }
    }

    /// limbs of one lane, for conversion back to `Fe`
    #[target_feature(enable = "avx2")]
    unsafe fn lane_limbs(&self, lane: usize) -> [u64; 10] {
        unsafe {
            let mut out = [0u64; 10];
            let mut buf = [0u64; LANES];
            for i in 0..10 {
                _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, self.l[i]);
                out[i] = buf[lane];
            }
            out
        }
    }

    /// 32-byte little-endian value of one lane
    #[target_feature(enable = "avx2")]
    pub unsafe fn lane_bytes(&self, lane: usize) -> [u8; 32] {
        unsafe {
            let v = self.lane_limbs(lane);
            // limb offsets are 0,26,51,77,102,128,153,179,204,230. Limbs can be a little over
            // their width after a multiply, so they are added, not ORed together.
            let offs = [0u32, 26, 51, 77, 102, 128, 153, 179, 204, 230];
            let mut big = [0u64; 5];
            let add_at = |big: &mut [u64; 5], mut word: usize, mut v: u128| {
                while v != 0 && word < 5 {
                    let s = big[word] as u128 + (v as u64) as u128;
                    big[word] = s as u64;
                    v = (v >> 64) + (s >> 64);
                    word += 1;
                }
            };
            for (&limb, off) in v.iter().zip(offs) {
                add_at(&mut big, (off / 64) as usize, (limb as u128) << (off % 64));
            }
            // fold anything at or above bit 255 back in: 2^255 = 19 mod p
            loop {
                let top = (big[3] >> 63) as u128 | (big[4] as u128) << 1;
                if top == 0 {
                    break;
                }
                big[3] &= u64::MAX >> 1;
                big[4] = 0;
                add_at(&mut big, 0, 19 * top);
            }
            let mut out = [0u8; 32];
            for (i, w) in big[..4].iter().enumerate() {
                out[8 * i..8 * i + 8].copy_from_slice(&w.to_le_bytes());
            }
            out
        }
    }

    /// low 128 bits of one lane; limbs 0..=4 end exactly at bit 128
    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub unsafe fn lane_low128(&self, lane: usize) -> u128 {
        unsafe { self.low128_x4()[lane] }
    }

    /// low 128 bits of all four lanes; only limbs 0..=4 are needed, so this touches half the data
    #[target_feature(enable = "avx2")]
    pub unsafe fn low128_x4(&self) -> [u128; LANES] {
        unsafe {
            let mut buf = [[0u64; LANES]; 5];
            for i in 0..5 {
                _mm256_storeu_si256(buf[i].as_mut_ptr() as *mut __m256i, self.l[i]);
            }
            core::array::from_fn(|k| {
                (buf[0][k] as u128)
                    .wrapping_add((buf[1][k] as u128) << 26)
                    .wrapping_add((buf[2][k] as u128) << 51)
                    .wrapping_add((buf[3][k] as u128) << 77)
                    .wrapping_add((buf[4][k] as u128) << 102)
            })
        }
    }

    /// value of one lane as a scalar field element
    #[target_feature(enable = "avx2")]
    pub unsafe fn lane_fe(&self, lane: usize) -> Fe {
        unsafe { Fe::from_bytes(&self.lane_bytes(lane)) }
    }

    /// out = self * other
    #[target_feature(enable = "avx2")]
    pub unsafe fn mul(&self, other: &Fe4) -> Fe4 {
        unsafe {
            let s = self.l;
            let o = other.l;
            let m = |a: __m256i, b: __m256i| _mm256_mul_epu32(a, b);
            let add = |a: __m256i, b: __m256i| _mm256_add_epi64(a, b);
            let k19 = splat(19);
            let k38 = splat(38);
            let x19 = |a: __m256i| m(a, k19);
            let x38 = |a: __m256i| m(a, k38);

            // odd output limbs, plain products
            let mut m1 = add(m(o[0], s[1]), m(o[1], s[0]));
            let mut m3 = add(add(m(o[0], s[3]), m(o[1], s[2])), add(m(o[2], s[1]), m(o[3], s[0])));
            let mut m5 = add(
                add(add(m(o[0], s[5]), m(o[1], s[4])), add(m(o[2], s[3]), m(o[3], s[2]))),
                add(m(o[4], s[1]), m(o[5], s[0])),
            );
            let mut m7 = add(
                add(add(m(o[0], s[7]), m(o[1], s[6])), add(m(o[2], s[5]), m(o[3], s[4]))),
                add(add(m(o[4], s[3]), m(o[5], s[2])), add(m(o[6], s[1]), m(o[7], s[0]))),
            );
            let m9 = add(
                add(
                    add(add(m(o[0], s[9]), m(o[1], s[8])), add(m(o[2], s[7]), m(o[3], s[6]))),
                    add(add(m(o[4], s[5]), m(o[5], s[4])), add(m(o[6], s[3]), m(o[7], s[2]))),
                ),
                add(m(o[8], s[1]), m(o[9], s[0])),
            );

            // even output limbs: odd inputs count twice
            let d1 = add(o[1], o[1]);
            let d3 = add(o[3], o[3]);
            let d5 = add(o[5], o[5]);
            let d7 = add(o[7], o[7]);
            let mut m0 = m(o[0], s[0]);
            let mut m2 = add(add(m(o[0], s[2]), m(d1, s[1])), m(o[2], s[0]));
            let mut m4 = add(
                add(add(m(o[0], s[4]), m(d1, s[3])), add(m(o[2], s[2]), m(d3, s[1]))),
                m(o[4], s[0]),
            );
            let mut m6 = add(
                add(add(m(o[0], s[6]), m(d1, s[5])), add(m(o[2], s[4]), m(d3, s[3]))),
                add(add(m(o[4], s[2]), m(d5, s[1])), m(o[6], s[0])),
            );
            let mut m8 = add(
                add(add(m(o[0], s[8]), m(d1, s[7])), add(m(o[2], s[6]), m(d3, s[5]))),
                add(add(m(o[4], s[4]), m(d5, s[3])), add(m(o[6], s[2]), add(m(d7, s[1]), m(o[8], s[0])))),
            );

            // terms that wrap past limb 9 come back multiplied by 19 (or 38 where doubled)
            let n1 = x38(o[1]);
            let n2 = x19(o[2]);
            let n3 = x19(o[3]);
            let n4 = x19(o[4]);
            let n5 = x19(o[5]);
            let n6 = x19(o[6]);
            let n7 = x19(o[7]);
            let n8 = x19(o[8]);
            let n9 = x19(o[9]);
            m1 = add(
                m1,
                add(
                    add(add(m(n9, s[2]), m(n8, s[3])), add(m(n7, s[4]), m(n6, s[5]))),
                    add(add(m(n5, s[6]), m(n4, s[7])), add(m(n3, s[8]), m(n2, s[9]))),
                ),
            );
            m3 = add(
                m3,
                add(
                    add(add(m(n9, s[4]), m(n8, s[5])), add(m(n7, s[6]), m(n6, s[7]))),
                    add(m(n5, s[8]), m(n4, s[9])),
                ),
            );
            m5 = add(m5, add(add(m(n9, s[6]), m(n8, s[7])), add(m(n7, s[8]), m(n6, s[9]))));
            m7 = add(m7, add(m(n9, s[8]), m(n8, s[9])));

            let n3 = x38(o[3]);
            let n5 = x38(o[5]);
            let n7 = x38(o[7]);
            let n9 = x38(o[9]);
            m0 = add(
                m0,
                add(
                    add(add(m(n9, s[1]), m(n8, s[2])), add(m(n7, s[3]), m(n6, s[4]))),
                    add(add(m(n5, s[5]), m(n4, s[6])), add(add(m(n3, s[7]), m(n2, s[8])), m(n1, s[9]))),
                ),
            );
            m2 = add(
                m2,
                add(
                    add(add(m(n9, s[3]), m(n8, s[4])), add(m(n7, s[5]), m(n6, s[6]))),
                    add(add(m(n5, s[7]), m(n4, s[8])), m(n3, s[9])),
                ),
            );
            m4 = add(
                m4,
                add(add(add(m(n9, s[5]), m(n8, s[6])), add(m(n7, s[7]), m(n6, s[8]))), m(n5, s[9])),
            );
            m6 = add(m6, add(add(m(n9, s[7]), m(n8, s[8])), m(n7, s[9])));
            m8 = add(m8, m(n9, s[9]));

            carry_chain([m0, m1, m2, m3, m4, m5, m6, m7, m8, m9])
        }
    }

    /// out = self^2, about 60 products instead of 110 (donna's curve25519_square)
    #[target_feature(enable = "avx2")]
    pub unsafe fn square(&self) -> Fe4 {
        unsafe {
            let o = self.l;
            let m = |a: __m256i, b: __m256i| _mm256_mul_epu32(a, b);
            let add = |a: __m256i, b: __m256i| _mm256_add_epi64(a, b);
            let dbl = |a: __m256i| _mm256_add_epi64(a, a);
            let (k19, k38) = (splat(19), splat(38));

            let (d0, d1, d2, d3) = (dbl(o[0]), dbl(o[1]), dbl(o[2]), dbl(o[3]));
            let (t4, t5, t6, t7) = (dbl(o[4]), dbl(o[5]), dbl(o[6]), dbl(o[7]));
            let mut m0 = m(o[0], o[0]);
            let mut m1 = m(d0, o[1]);
            let mut m2 = add(m(d0, o[2]), m(o[1], d1));
            let mut m3 = add(m(d0, o[3]), m(d1, o[2]));
            let mut m4 = add(add(m(d0, o[4]), m(d1, d3)), m(o[2], o[2]));
            let mut m5 = add(add(m(d0, o[5]), m(d1, o[4])), m(d2, o[3]));
            let mut m6 = add(add(m(d0, o[6]), m(d1, t5)), add(m(d2, o[4]), m(o[3], d3)));
            let mut m7 = add(add(m(d0, o[7]), m(d1, o[6])), add(m(d2, o[5]), m(d3, o[4])));
            let mut m8 = add(add(add(m(d0, o[8]), m(d1, t7)), add(m(d2, o[6]), m(d3, t5))), m(o[4], o[4]));
            let m9 = add(add(add(m(d0, o[9]), m(d1, o[8])), add(m(d2, o[7]), m(d3, o[6]))), m(o[4], t5));

            // terms that wrap past limb 9
            let e6 = m(o[6], k19);
            let e7 = m(o[7], k38);
            let e8 = m(o[8], k19);
            let e9 = m(o[9], k38);
            m0 = add(m0, add(add(add(m(e9, d1), m(e8, d2)), add(m(e7, d3), m(e6, t4))), m(o[5], m(o[5], k38))));
            m1 = add(m1, add(add(m(e9, o[2]), m(e8, d3)), add(m(e7, o[4]), m(e6, t5))));
            m2 = add(m2, add(add(m(e9, d3), m(e8, t4)), add(m(e7, t5), m(e6, o[6]))));
            m3 = add(m3, add(add(m(e9, o[4]), m(e8, t5)), m(e7, o[6])));
            m4 = add(m4, add(add(m(e9, t5), m(e8, t6)), m(e7, o[7])));
            m5 = add(m5, add(m(e9, o[6]), m(e8, t7)));
            m6 = add(m6, add(m(e9, t7), m(e8, o[8])));
            m7 = add(m7, m(e9, o[8]));
            m8 = add(m8, m(e9, o[9]));

            carry_chain([m0, m1, m2, m3, m4, m5, m6, m7, m8, m9])
        }
    }

    /// out = self + other without carrying (donna's curve25519_add). Only use the result as a
    /// multiply input, together with a carried value or another `add_lazy` result.
    #[target_feature(enable = "avx2")]
    pub unsafe fn add_lazy(&self, other: &Fe4) -> Fe4 {
        #[allow(unused_unsafe)]
        unsafe {
            Fe4 { l: core::array::from_fn(|i| _mm256_add_epi64(self.l[i], other.l[i])) }
        }
    }

    /// out = self - other, carrying only the low limbs (donna's curve25519_sub). Only use the
    /// result as a multiply input, together with a carried value or another `sub_lazy` result.
    #[target_feature(enable = "avx2")]
    pub unsafe fn sub_lazy(&self, other: &Fe4) -> Fe4 {
        unsafe {
            let bias = |i: usize| splat(match i {
                0 => TWO_P0,
                i if i % 2 == 1 => TWO_P_ODD,
                _ => TWO_P_EVEN,
            });
            let mut r: [__m256i; 10] =
                core::array::from_fn(|i| _mm256_sub_epi64(_mm256_add_epi64(self.l[i], bias(i)), other.l[i]));
            let (mask26, mask25) = (splat(MASK26), splat(MASK25));
            r[1] = _mm256_add_epi64(r[1], _mm256_srli_epi64::<26>(r[0]));
            r[0] = _mm256_and_si256(r[0], mask26);
            r[2] = _mm256_add_epi64(r[2], _mm256_srli_epi64::<25>(r[1]));
            r[1] = _mm256_and_si256(r[1], mask25);
            r[3] = _mm256_add_epi64(r[3], _mm256_srli_epi64::<26>(r[2]));
            r[2] = _mm256_and_si256(r[2], mask26);
            r[4] = _mm256_add_epi64(r[4], _mm256_srli_epi64::<25>(r[3]));
            r[3] = _mm256_and_si256(r[3], mask25);
            Fe4 { l: r }
        }
    }

    /// out = self + other, carried
    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub unsafe fn add(&self, other: &Fe4) -> Fe4 {
        unsafe { carry_chain(core::array::from_fn(|i| _mm256_add_epi64(self.l[i], other.l[i]))) }
    }

    /// out = self - other, carried
    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub unsafe fn sub(&self, other: &Fe4) -> Fe4 {
        unsafe {
            carry_chain(core::array::from_fn(|i| {
                let bias = match i {
                    0 => TWO_P0,
                    i if i % 2 == 1 => TWO_P_ODD,
                    _ => TWO_P_EVEN,
                };
                _mm256_sub_epi64(_mm256_add_epi64(self.l[i], splat(bias)), other.l[i])
            }))
        }
    }
}

/// reduces 64-bit lane sums back to 26/25-bit limbs (donna's final carry chain)
#[target_feature(enable = "avx2")]
unsafe fn carry_chain(m: [__m256i; 10]) -> Fe4 {
    unsafe {
        let mask26 = splat(MASK26);
        let mask25 = splat(MASK25);
        let mut r = [splat(0); 10];
        let mut m = m;
        // shift counts must be constants, so the chain is written out
        macro_rules! step {
            ($i:expr, $mask:expr, $bits:literal) => {
                r[$i] = _mm256_and_si256(m[$i], $mask);
                let c = _mm256_srli_epi64::<$bits>(m[$i]);
                m[$i + 1] = _mm256_add_epi64(m[$i + 1], c);
            };
        }
        step!(0, mask26, 26);
        step!(1, mask25, 25);
        step!(2, mask26, 26);
        step!(3, mask25, 25);
        step!(4, mask26, 26);
        step!(5, mask25, 25);
        step!(6, mask26, 26);
        step!(7, mask25, 25);
        step!(8, mask26, 26);
        r[9] = _mm256_and_si256(m[9], mask25);
        // what leaves the top limb comes back 19 times at the bottom
        let c = _mm256_srli_epi64::<25>(m[9]);
        let t = _mm256_add_epi64(r[0], _mm256_mul_epu32(c, splat(19)));
        r[0] = _mm256_and_si256(t, mask26);
        r[1] = _mm256_add_epi64(r[1], _mm256_srli_epi64::<26>(t));
        Fe4 { l: r }
    }
}

/// AVX2 availability, checked once at startup
#[derive(Clone, Copy)]
pub struct Simd(());

impl Simd {
    pub const NAME: &str = "avx2";

    pub fn detect() -> Option<Simd> {
        is_x86_feature_detected!("avx2").then_some(Simd(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_fe() -> Fe {
        let mut b = [0u8; 32];
        getrandom::fill(&mut b).unwrap();
        Fe::from_bytes(&b)
    }

    fn lanes() -> [Fe; LANES] {
        core::array::from_fn(|_| random_fe())
    }

    fn check(got: &Fe4, want: &[Fe; LANES]) {
        for (lane, w) in want.iter().enumerate() {
            let g = unsafe { got.lane_bytes(lane) };
            assert_eq!(Fe::from_bytes(&g).to_bytes(), w.to_bytes(), "lane {lane}");
            assert_eq!(g[31] >> 7, 0, "lane {lane} must be below 2^255");
        }
    }

    #[test]
    fn matches_scalar() {
        let Some(_avx2) = Simd::detect() else {
            eprintln!("no AVX2 on this CPU, skipped");
            return;
        };
        for _ in 0..200 {
            let (a, b) = (lanes(), lanes());
            let (va, vb) = unsafe { (Fe4::from_lanes(&a), Fe4::from_lanes(&b)) };
            check(&unsafe { va.mul(&vb) }, &core::array::from_fn(|i| a[i].mul(&b[i])));
            check(&unsafe { va.square() }, &core::array::from_fn(|i| a[i].square()));
            check(&unsafe { va.add(&vb) }, &core::array::from_fn(|i| a[i].add(&b[i]).carry()));
            check(&unsafe { va.sub(&vb) }, &core::array::from_fn(|i| a[i].sub(&b[i]).carry()));
            // chained ops: results of add/sub must be valid multiply inputs
            let s = unsafe { va.add(&vb).mul(&va.sub(&vb)) };
            check(&s, &core::array::from_fn(|i| a[i].add(&b[i]).carry().mul(&a[i].sub(&b[i]).carry())));
        }
    }

    /// limbs at their largest carried values (2^26 - 1 / 2^25 - 1), the worst case for bounds
    fn max_limbs() -> Fe4 {
        unsafe {
            Fe4 { l: core::array::from_fn(|i| splat(if i % 2 == 0 { MASK26 } else { MASK25 })) }
        }
    }

    fn lanes_of(v: &Fe4) -> [Fe; LANES] {
        core::array::from_fn(|k| unsafe { v.lane_fe(k) })
    }

    #[test]
    fn square_and_lazy_ops_match_scalar() {
        let Some(_avx2) = Simd::detect() else { return };
        let one = unsafe { Fe4::one() };
        for round in 0..300 {
            // mul outputs as inputs, like in the search loop; the last rounds use the extremes
            let (va, vb, vc, vd) = if round < 290 {
                let r = || unsafe { Fe4::from_lanes(&lanes()).mul(&Fe4::from_lanes(&lanes())) };
                (r(), r(), r(), r())
            } else {
                let mx = max_limbs();
                let zero = unsafe { Fe4::broadcast(&Fe::ZERO) };
                [(mx, mx, mx, mx), (zero, mx, zero, mx), (mx, zero, mx, zero), (mx, mx, zero, zero)][round % 4]
            };
            let (a, b, c, d) = (lanes_of(&va), lanes_of(&vb), lanes_of(&vc), lanes_of(&vd));
            check(&unsafe { va.square() }, &core::array::from_fn(|i| a[i].square()));
            check(&unsafe { va.square() }, &core::array::from_fn(|i| a[i].mul(&a[i])));
            // sum times sum, difference times difference: donna's ge25519_add_p1p1 pattern
            let s = unsafe { va.add_lazy(&vb).mul(&vc.add_lazy(&vd)) };
            check(&s, &core::array::from_fn(|i| a[i].add(&b[i]).carry().mul(&c[i].add(&d[i]).carry())));
            let s = unsafe { va.sub_lazy(&vb).mul(&vc.sub_lazy(&vd)) };
            check(&s, &core::array::from_fn(|i| a[i].sub(&b[i]).carry().mul(&c[i].sub(&d[i]).carry())));
            // exactly what the search loop computes
            let t = va;
            let den = unsafe { one.sub_lazy(&t.square()) };
            let got = unsafe { vb.mul(&den) };
            check(&got, &core::array::from_fn(|i| b[i].mul(&Fe::ONE.sub(&a[i].square()).carry())));
            let yp = unsafe { vb.add_lazy(&vc).mul(&one.add_lazy(&t)).mul(&vd) };
            check(&yp, &core::array::from_fn(|i| b[i].add(&c[i]).carry().mul(&Fe::ONE.add(&a[i]).carry()).mul(&d[i])));
            let ym = unsafe { vb.sub_lazy(&vc).mul(&one.sub_lazy(&t)).mul(&vd) };
            check(&ym, &core::array::from_fn(|i| b[i].sub(&c[i]).carry().mul(&Fe::ONE.sub(&a[i]).carry()).mul(&d[i])));
        }
    }

    #[test]
    fn broadcast_and_low128() {
        let Some(_avx2) = Simd::detect() else { return };
        for _ in 0..200 {
            let x = random_fe();
            let v = unsafe { Fe4::broadcast(&x) };
            for lane in 0..LANES {
                assert_eq!(unsafe { v.lane_bytes(lane) }, x.to_bytes());
                assert_eq!(unsafe { v.lane_low128(lane) }, x.low128_canonical());
            }
        }
        let one = unsafe { Fe4::one() };
        check(&one, &[Fe::ONE; LANES]);
    }

    #[test]
    fn edge_values() {
        let Some(_avx2) = Simd::detect() else { return };
        let mut pm1 = [0xFFu8; 32];
        pm1[0] = 0xEC;
        pm1[31] = 0x7F;
        let vals = [Fe::ZERO, Fe::ONE, Fe::from_bytes(&pm1), Fe::ONE.neg()];
        let v = unsafe { Fe4::from_lanes(&vals) };
        check(&v, &vals);
        let sq = unsafe { v.square() };
        check(&sq, &core::array::from_fn(|i| vals[i].square()));
        let z = unsafe { v.sub(&v) };
        check(&z, &[Fe::ZERO; LANES]);
    }
}
