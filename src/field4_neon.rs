//! Four field elements at once with NEON, the counterpart of `field4.rs` (AVX2) on ARM.
//!
//! Same 10-limb 26/25-bit layout, but a limb is one `uint32x4_t` with a 32-bit value per lane,
//! because NEON multiplies 32x32->64 and accumulates in one instruction.
//!
//! Bounds: carried limbs are below 2^26 (even) and 2^25 + 2^17 (odd); after `sub_lazy` they are
//! below 3*2^26 and 3*2^25 + 2^17. Times 19 (38 for odd limbs) that still fits 32 bits, and ten
//! products of two such values add up to less than 2^63.

use crate::field::Fe;
use crate::gpu::limbs;
use core::arch::aarch64::*;

pub const LANES: usize = 4;

const MASK26: u32 = (1 << 26) - 1;
const MASK25: u32 = (1 << 25) - 1;

#[derive(Clone, Copy)]
pub struct Fe4 {
    l: [uint32x4_t; 10],
}

/// 64-bit sums of lanes 0, 1 and of lanes 2, 3
type Wide = [uint64x2_t; 2];

#[inline(always)]
unsafe fn mul_add(s: Wide, a: uint32x4_t, b: uint32x4_t) -> Wide {
    unsafe { [vmlal_u32(s[0], vget_low_u32(a), vget_low_u32(b)), vmlal_high_u32(s[1], a, b)] }
}

/// sum of 32x32->64 products. The rows are written out because the same thing as a loop was not
/// unrolled and ran at 40% of the speed.
macro_rules! sum {
    ($a0:ident[$i0:literal] * $b0:ident[$j0:literal] $(+ $a:ident[$i:literal] * $b:ident[$j:literal])*) => {{
        let w = mul_add([vdupq_n_u64(0); 2], $a0[$i0], $b0[$j0]);
        $(let w = mul_add(w, $a[$i], $b[$j]);)*
        w
    }};
}

/// The functions are unsafe only to match `field4.rs`; every 64-bit ARM target has NEON.
impl Fe4 {
    /// same value in all four lanes
    pub unsafe fn broadcast(fe: &Fe) -> Fe4 {
        unsafe { Fe4::from_lanes(&[*fe; LANES]) }
    }

    pub unsafe fn from_lanes(fes: &[Fe; LANES]) -> Fe4 {
        let v = fes.map(|fe| limbs(&fe));
        Fe4 { l: core::array::from_fn(|i| unsafe { vld1q_u32([v[0][i], v[1][i], v[2][i], v[3][i]].as_ptr()) }) }
    }

    #[inline(always)]
    pub unsafe fn one() -> Fe4 {
        unsafe {
            let mut l = [vdupq_n_u32(0); 10];
            l[0] = vdupq_n_u32(1);
            Fe4 { l }
        }
    }

    /// value of one lane as a scalar field element
    pub unsafe fn lane_fe(&self, lane: usize) -> Fe {
        let mut r = Fe::ZERO;
        for i in (0..10).rev() {
            let mut limb = [0u32; LANES];
            unsafe { vst1q_u32(limb.as_mut_ptr(), self.l[i]) };
            let width = if i % 2 == 0 { 26 } else { 25 };
            r = r.mul(&Fe::from_u64(1 << width)).add(&Fe::from_u64(limb[lane] as u64)).carry();
        }
        r
    }

    /// low 128 bits of all four lanes; limbs 0..=4 end exactly at bit 128
    #[inline(always)]
    pub unsafe fn low128_x4(&self) -> [u128; LANES] {
        let mut buf = [[0u32; LANES]; 5];
        for i in 0..5 {
            unsafe { vst1q_u32(buf[i].as_mut_ptr(), self.l[i]) };
        }
        core::array::from_fn(|k| {
            (buf[0][k] as u128)
                .wrapping_add((buf[1][k] as u128) << 26)
                .wrapping_add((buf[2][k] as u128) << 51)
                .wrapping_add((buf[3][k] as u128) << 77)
                .wrapping_add((buf[4][k] as u128) << 102)
        })
    }

    /// out = self * other
    #[inline(always)]
    pub unsafe fn mul(&self, other: &Fe4) -> Fe4 {
        unsafe {
            let (s, o) = (&self.l, &other.l);
            // products that wrap past limb 9 count 19 times, products of two odd limbs twice
            let o2: [_; 10] = core::array::from_fn(|i| vaddq_u32(o[i], o[i]));
            let o19: [_; 10] = core::array::from_fn(|i| vmulq_n_u32(o[i], 19));
            let o38: [_; 10] = core::array::from_fn(|i| vaddq_u32(o19[i], o19[i]));
            carry_chain([
                sum!(s[0] * o[0] + s[1] * o38[9] + s[2] * o19[8] + s[3] * o38[7] + s[4] * o19[6]
                    + s[5] * o38[5] + s[6] * o19[4] + s[7] * o38[3] + s[8] * o19[2] + s[9] * o38[1]),
                sum!(s[0] * o[1] + s[1] * o[0] + s[2] * o19[9] + s[3] * o19[8] + s[4] * o19[7]
                    + s[5] * o19[6] + s[6] * o19[5] + s[7] * o19[4] + s[8] * o19[3] + s[9] * o19[2]),
                sum!(s[0] * o[2] + s[1] * o2[1] + s[2] * o[0] + s[3] * o38[9] + s[4] * o19[8]
                    + s[5] * o38[7] + s[6] * o19[6] + s[7] * o38[5] + s[8] * o19[4] + s[9] * o38[3]),
                sum!(s[0] * o[3] + s[1] * o[2] + s[2] * o[1] + s[3] * o[0] + s[4] * o19[9]
                    + s[5] * o19[8] + s[6] * o19[7] + s[7] * o19[6] + s[8] * o19[5] + s[9] * o19[4]),
                sum!(s[0] * o[4] + s[1] * o2[3] + s[2] * o[2] + s[3] * o2[1] + s[4] * o[0]
                    + s[5] * o38[9] + s[6] * o19[8] + s[7] * o38[7] + s[8] * o19[6] + s[9] * o38[5]),
                sum!(s[0] * o[5] + s[1] * o[4] + s[2] * o[3] + s[3] * o[2] + s[4] * o[1]
                    + s[5] * o[0] + s[6] * o19[9] + s[7] * o19[8] + s[8] * o19[7] + s[9] * o19[6]),
                sum!(s[0] * o[6] + s[1] * o2[5] + s[2] * o[4] + s[3] * o2[3] + s[4] * o[2]
                    + s[5] * o2[1] + s[6] * o[0] + s[7] * o38[9] + s[8] * o19[8] + s[9] * o38[7]),
                sum!(s[0] * o[7] + s[1] * o[6] + s[2] * o[5] + s[3] * o[4] + s[4] * o[3]
                    + s[5] * o[2] + s[6] * o[1] + s[7] * o[0] + s[8] * o19[9] + s[9] * o19[8]),
                sum!(s[0] * o[8] + s[1] * o2[7] + s[2] * o[6] + s[3] * o2[5] + s[4] * o[4]
                    + s[5] * o2[3] + s[6] * o[2] + s[7] * o2[1] + s[8] * o[0] + s[9] * o38[9]),
                sum!(s[0] * o[9] + s[1] * o[8] + s[2] * o[7] + s[3] * o[6] + s[4] * o[5]
                    + s[5] * o[4] + s[6] * o[3] + s[7] * o[2] + s[8] * o[1] + s[9] * o[0]),
            ])
        }
    }

    /// out = self^2, 55 products instead of 100: i*j also stands for j*i
    #[inline(always)]
    pub unsafe fn square(&self) -> Fe4 {
        unsafe {
            let o = &self.l;
            let o2: [_; 10] = core::array::from_fn(|i| vaddq_u32(o[i], o[i]));
            let o19: [_; 10] = core::array::from_fn(|i| vmulq_n_u32(o[i], 19));
            let o38: [_; 10] = core::array::from_fn(|i| vaddq_u32(o19[i], o19[i]));
            carry_chain([
                sum!(o[0] * o[0] + o2[1] * o38[9] + o2[2] * o19[8] + o2[3] * o38[7] + o2[4] * o19[6] + o[5] * o38[5]),
                sum!(o2[0] * o[1] + o2[2] * o19[9] + o2[3] * o19[8] + o2[4] * o19[7] + o2[5] * o19[6]),
                sum!(o2[0] * o[2] + o[1] * o2[1] + o2[3] * o38[9] + o2[4] * o19[8] + o2[5] * o38[7] + o[6] * o19[6]),
                sum!(o2[0] * o[3] + o2[1] * o[2] + o2[4] * o19[9] + o2[5] * o19[8] + o2[6] * o19[7]),
                sum!(o2[0] * o[4] + o2[1] * o2[3] + o[2] * o[2] + o2[5] * o38[9] + o2[6] * o19[8] + o[7] * o38[7]),
                sum!(o2[0] * o[5] + o2[1] * o[4] + o2[2] * o[3] + o2[6] * o19[9] + o2[7] * o19[8]),
                sum!(o2[0] * o[6] + o2[1] * o2[5] + o2[2] * o[4] + o[3] * o2[3] + o2[7] * o38[9] + o[8] * o19[8]),
                sum!(o2[0] * o[7] + o2[1] * o[6] + o2[2] * o[5] + o2[3] * o[4] + o2[8] * o19[9]),
                sum!(o2[0] * o[8] + o2[1] * o2[7] + o2[2] * o[6] + o2[3] * o2[5] + o[4] * o[4] + o[9] * o38[9]),
                sum!(o2[0] * o[9] + o2[1] * o[8] + o2[2] * o[7] + o2[3] * o[6] + o2[4] * o[5]),
            ])
        }
    }

    /// out = self + other without carrying. Both inputs must be carried; only use the result as
    /// a `mul` input.
    #[inline(always)]
    pub unsafe fn add_lazy(&self, other: &Fe4) -> Fe4 {
        Fe4 { l: core::array::from_fn(|i| unsafe { vaddq_u32(self.l[i], other.l[i]) }) }
    }

    /// out = self - other without carrying, with 2*p added so that no limb goes negative.
    /// Same rules as `add_lazy`.
    #[inline(always)]
    pub unsafe fn sub_lazy(&self, other: &Fe4) -> Fe4 {
        Fe4 {
            l: core::array::from_fn(|i| unsafe {
                let two_p = match i {
                    0 => 0x07ffffda,
                    i if i % 2 == 1 => 0x03fffffe,
                    _ => 0x07fffffe,
                };
                vsubq_u32(vaddq_u32(self.l[i], vdupq_n_u32(two_p)), other.l[i])
            }),
        }
    }
}

/// reduces 64-bit sums back to 26/25-bit limbs, in two interleaved chains (as in ref10)
#[inline(always)]
unsafe fn carry_chain(mut m: [Wide; 10]) -> Fe4 {
    unsafe {
        // shift counts must be constants, so the chain is written out
        macro_rules! step {
            ($i:literal, $bits:literal, $mask:expr) => {
                for h in 0..2 {
                    m[$i + 1][h] = vsraq_n_u64::<$bits>(m[$i + 1][h], m[$i][h]);
                    m[$i][h] = vandq_u64(m[$i][h], vdupq_n_u64($mask as u64));
                }
            };
        }
        step!(0, 26, MASK26);
        step!(4, 26, MASK26);
        step!(1, 25, MASK25);
        step!(5, 25, MASK25);
        step!(2, 26, MASK26);
        step!(6, 26, MASK26);
        step!(3, 25, MASK25);
        step!(7, 25, MASK25);
        step!(4, 26, MASK26);
        step!(8, 26, MASK26);
        // what leaves the top limb comes back 19 times at the bottom; it can be wider than 32
        // bits, so 19*c is c + 2*c + 16*c
        for h in 0..2 {
            let c = vshrq_n_u64::<25>(m[9][h]);
            let c19 = vaddq_u64(vaddq_u64(c, vshlq_n_u64::<1>(c)), vshlq_n_u64::<4>(c));
            m[0][h] = vaddq_u64(m[0][h], c19);
            m[9][h] = vandq_u64(m[9][h], vdupq_n_u64(MASK25 as u64));
        }
        step!(0, 26, MASK26);
        Fe4 {
            l: core::array::from_fn(|i| {
                vuzp1q_u32(vreinterpretq_u32_u64(m[i][0]), vreinterpretq_u32_u64(m[i][1]))
            }),
        }
    }
}

/// NEON is part of every 64-bit ARM target, so it is always available
#[derive(Clone, Copy)]
pub struct Simd(());

impl Simd {
    pub const NAME: &str = "neon";

    pub fn detect() -> Option<Simd> {
        Some(Simd(()))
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

    fn check(got: Fe4, want: impl Fn(usize) -> Fe) {
        for lane in 0..LANES {
            assert_eq!(unsafe { got.lane_fe(lane) }.to_bytes(), want(lane).to_bytes(), "lane {lane}");
        }
    }

    #[test]
    fn matches_scalar() {
        // each input is random, zero, or has every limb at its largest carried value
        let largest = Fe4 {
            l: core::array::from_fn(|i| unsafe {
                vdupq_n_u32(if i % 2 == 0 { MASK26 } else { MASK25 + (1 << 17) })
            }),
        };
        let input = |kind: usize| unsafe {
            match kind {
                0 => largest,
                1 => Fe4::broadcast(&Fe::ZERO),
                _ => Fe4::from_lanes(&core::array::from_fn(|_| random_fe())),
            }
        };
        for round in 0..3 * 81 {
            let v: [Fe4; 4] = core::array::from_fn(|n| input(round / 3usize.pow(n as u32) % 3));
            let f: [[Fe; LANES]; 4] = v.map(|x| core::array::from_fn(|k| unsafe { x.lane_fe(k) }));
            let ([a, b, c, d], [fa, fb, fc, fd]) = (v, f);
            unsafe {
                check(a.mul(&b), |k| fa[k].mul(&fb[k]));
                check(a.square(), |k| fa[k].square());
                check(a.add_lazy(&b).mul(&c.add_lazy(&d)), |k| fa[k].add(&fb[k]).mul(&fc[k].add(&fd[k])));
                check(a.sub_lazy(&b).mul(&c.sub_lazy(&d)), |k| fa[k].sub(&fb[k]).mul(&fc[k].sub(&fd[k])));
                check(Fe4::one().sub_lazy(&a).mul(&b), |k| Fe::ONE.sub(&fa[k]).mul(&fb[k].loose()));
            }
        }
    }

    #[test]
    fn lanes_and_low128() {
        for _ in 0..200 {
            let fes: [Fe; LANES] = core::array::from_fn(|_| random_fe());
            let v = unsafe { Fe4::from_lanes(&fes) };
            check(v, |k| fes[k]);
            assert_eq!(unsafe { v.low128_x4() }, fes.map(|f| f.low128_canonical()));
        }
    }
}
