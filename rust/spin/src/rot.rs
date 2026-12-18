//! 3x3 rotations (row-major) and the rotation-vector exponential.

use golf_trajectory::vec3::{cross, dot, norm, normalize, scale, V3};

pub type M3 = [V3; 3];

pub fn mul_v(m: &M3, v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// `transpose(m) * v`.
pub fn tmul_v(m: &M3, v: V3) -> V3 {
    let mut o = [0.0; 3];
    for (row, x) in m.iter().zip(v) {
        for (o, r) in o.iter_mut().zip(row) {
            *o += r * x;
        }
    }
    o
}

pub fn transpose(m: &M3) -> M3 {
    std::array::from_fn(|r| std::array::from_fn(|c| m[c][r]))
}

pub fn mul(a: &M3, b: &M3) -> M3 {
    let bt = transpose(b);
    std::array::from_fn(|r| std::array::from_fn(|c| dot(a[r], bt[c])))
}

/// Rotation by `|w|` radians about `w` (right-hand rule).
pub fn exp(w: V3) -> M3 {
    let angle = norm(w);
    let k = normalize(w);
    let (s, c) = angle.sin_cos();
    let mut m = [[0.0; 3]; 3];
    for (col, e) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        .into_iter()
        .enumerate()
    {
        let kxe = cross(k, e);
        let kke = scale(k, dot(k, e) * (1.0 - c));
        for r in 0..3 {
            m[r][col] = e[r] * c + kxe[r] * s + kke[r];
        }
    }
    m
}

/// Two unit vectors completing `z` to a right-handed basis `(x, y, z)`.
pub fn basis(z: V3) -> (V3, V3) {
    let up = if z[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let x = normalize(cross(up, z));
    (x, cross(z, x))
}

/// Whether `m` is a proper rotation within `tol`.
pub fn is_rotation(m: &M3, tol: f64) -> bool {
    let p = mul(m, &transpose(m));
    let orthonormal =
        (0..3).all(|r| (0..3).all(|c| (p[r][c] - if r == c { 1.0 } else { 0.0 }).abs() < tol));
    orthonormal && dot(cross(m[0], m[1]), m[2]) > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarter_turn_follows_right_hand_rule() {
        let r = exp([0.0, 0.0, std::f64::consts::FRAC_PI_2]);
        let v = mul_v(&r, [1.0, 0.0, 0.0]);
        assert!((v[1] - 1.0).abs() < 1e-12 && v[0].abs() < 1e-12);
    }

    #[test]
    fn exp_composes_and_stays_orthonormal() {
        let w = [0.3, -0.7, 0.2];
        let twice = mul(&exp(w), &exp(w));
        let direct = exp(scale(w, 2.0));
        assert!(is_rotation(&direct, 1e-12));
        for r in 0..3 {
            for c in 0..3 {
                assert!((twice[r][c] - direct[r][c]).abs() < 1e-12);
            }
        }
    }
}
