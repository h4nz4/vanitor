//! Points on ed25519 (-x^2 + y^2 = 1 + d*x^2*y^2) in extended coordinates.
//! Only used outside the hot loop: start points, table setup and steps between groups.

use crate::field::Fe;

#[derive(Clone, Copy)]
pub struct Point {
    pub x: Fe,
    pub y: Fe,
    pub z: Fe,
    pub t: Fe,
}

/// affine point with x*y precomputed
#[derive(Clone, Copy)]
pub struct Affine {
    pub x: Fe,
    pub y: Fe,
    pub xy: Fe,
}

impl Affine {
    pub fn new(x: Fe, y: Fe) -> Affine {
        Affine { x, y, xy: x.mul(&y) }
    }

    pub fn point(&self) -> Point {
        Point { x: self.x, y: self.y, z: Fe::ONE, t: self.xy }
    }
}

pub struct Curve {
    pub d: Fe,
    pub d2: Fe,
    pub base: Point,
}

fn le_from_be_hex(hex: &str) -> [u8; 32] {
    let mut b = [0u8; 32];
    for (i, out) in b.iter_mut().rev().enumerate() {
        *out = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
    }
    b
}

impl Curve {
    pub fn new() -> Curve {
        let d = Fe::from_u64(121665).neg().mul(&Fe::from_u64(121666).invert());
        let d2 = d.add(&d).carry();
        let x = Fe::from_bytes(&le_from_be_hex("216936d3cd6e53fec0a4e231fdd6dc5c692cc7609525a7b2c9562d608f25d51a"));
        let y = Fe::from_bytes(&le_from_be_hex("6666666666666666666666666666666666666666666666666666666666666658"));
        Curve { d, d2, base: Affine::new(x, y).point() }
    }

    pub fn identity() -> Point {
        Point { x: Fe::ZERO, y: Fe::ONE, z: Fe::ONE, t: Fe::ZERO }
    }

    /// complete addition (add-2008-hwcd-3), also works for doubling
    pub fn add(&self, p: &Point, q: &Point) -> Point {
        let a = p.y.sub(&p.x).mul(&q.y.sub(&q.x));
        let b = p.y.add(&p.x).mul(&q.y.add(&q.x));
        let c = p.t.mul(&q.t).mul(&self.d2);
        let d = p.z.mul(&q.z);
        let d = d.add(&d).carry();
        let e = b.sub(&a);
        let f = d.sub(&c);
        let g = d.add(&c);
        let h = b.add(&a);
        Point { x: e.mul(&f), y: g.mul(&h), t: e.mul(&h), z: f.mul(&g) }
    }

    /// scalar * B, for a little-endian scalar; not constant time, which is fine here
    pub fn mul_base(&self, scalar: &[u8; 32]) -> Point {
        let mut r = Curve::identity();
        for i in (0..256).rev() {
            r = self.add(&r, &r);
            if scalar[i / 8] >> (i % 8) & 1 == 1 {
                r = self.add(&r, &self.base);
            }
        }
        r
    }
}

impl Point {
    pub fn affine(&self) -> Affine {
        let zi = self.z.invert();
        Affine::new(self.x.mul(&zi), self.y.mul(&zi))
    }

    /// standard 32-byte ed25519 public key encoding
    #[cfg(test)]
    pub fn compress(&self) -> [u8; 32] {
        let a = self.affine();
        let mut b = a.y.to_bytes();
        b[31] |= (a.x.is_negative() as u8) << 7;
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use curve25519_dalek::{EdwardsPoint, Scalar};

    #[test]
    fn base_point_is_on_curve() {
        let c = Curve::new();
        let a = c.base.affine();
        let (x2, y2) = (a.x.square(), a.y.square());
        let lhs = y2.sub(&x2).carry();
        let rhs = Fe::ONE.add(&c.d.mul(&x2).mul(&y2)).carry();
        assert!(lhs.eq(&rhs));
    }

    #[test]
    fn mul_base_matches_dalek() {
        let c = Curve::new();
        for _ in 0..50 {
            let mut s = [0u8; 32];
            getrandom::fill(&mut s).unwrap();
            let ours = c.mul_base(&s).compress();
            let theirs = EdwardsPoint::mul_base(&Scalar::from_bytes_mod_order(s)).compress().to_bytes();
            assert_eq!(ours, theirs);
        }
    }
}
