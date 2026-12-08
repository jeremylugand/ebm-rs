//! `exp` and `log1p` for the boosting loops. The system's versions are
//! function calls the compiler can't inline or vectorize, and they were a
//! third of the time spent training on log loss. These are inline, branch
//! free and accurate to a few hundred units in the last place (relative
//! error below 3e-14), which is far more than boosting needs: libebm uses coarser
//! approximations.

const LOG2_E: f64 = std::f64::consts::LOG2_E;
/// ln(2) split in two, so `k * LN2_HI` is exact for the `k` used here.
const LN2_HI: f64 = 6.931_471_803_691_238e-1;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;

/// e^x. Saturates to e^-708 (about 3e-308) below -708 and to e^709 (about
/// 8e307) above 709, rather than to 0 and infinity, which the losses don't need.
#[inline(always)]
pub(crate) fn exp(x: f64) -> f64 {
    let x = x.clamp(-708.0, 709.0);
    // x = k ln 2 + r with |r| <= ln(2) / 2, so e^x = 2^k e^r.
    let k = (x * LOG2_E + 0.5).floor();
    let r = (-k).mul_add(LN2_LO, (-k).mul_add(LN2_HI, x));
    // Taylor series of e^r to degree 12: the rest is below 2e-16 of e^r.
    let mut p: f64 = 1.0 / 479_001_600.0;
    p = p.mul_add(r, 1.0 / 39_916_800.0);
    p = p.mul_add(r, 1.0 / 3_628_800.0);
    p = p.mul_add(r, 1.0 / 362_880.0);
    p = p.mul_add(r, 1.0 / 40_320.0);
    p = p.mul_add(r, 1.0 / 5_040.0);
    p = p.mul_add(r, 1.0 / 720.0);
    p = p.mul_add(r, 1.0 / 120.0);
    p = p.mul_add(r, 1.0 / 24.0);
    p = p.mul_add(r, 1.0 / 6.0);
    p = p.mul_add(r, 0.5);
    p = p.mul_add(r, 1.0);
    p = p.mul_add(r, 1.0);
    // 2^k, built from its exponent bits: -1022 <= k <= 1023 here.
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    p * scale
}

/// ln(1 + u) for `0 <= u <= 1`, accurate for small `u` too.
#[inline(always)]
pub(crate) fn log1p_unit(u: f64) -> f64 {
    // ln(1 + u) = 2 atanh(z) with z = u / (2 + u) in [0, 1/3]:
    // 2 (z + z³/3 + z⁵/5 + ...), whose terms past z²³ are below 1e-12 z.
    let z = u / (2.0 + u);
    let z2 = z * z;
    let mut p: f64 = 1.0 / 25.0;
    p = p.mul_add(z2, 1.0 / 23.0);
    p = p.mul_add(z2, 1.0 / 21.0);
    p = p.mul_add(z2, 1.0 / 19.0);
    p = p.mul_add(z2, 1.0 / 17.0);
    p = p.mul_add(z2, 1.0 / 15.0);
    p = p.mul_add(z2, 1.0 / 13.0);
    p = p.mul_add(z2, 1.0 / 11.0);
    p = p.mul_add(z2, 1.0 / 9.0);
    p = p.mul_add(z2, 1.0 / 7.0);
    p = p.mul_add(z2, 1.0 / 5.0);
    p = p.mul_add(z2, 1.0 / 3.0);
    p = p.mul_add(z2, 1.0);
    2.0 * z * p
}

/// 1 / (1 + e^-x), without branches.
#[inline(always)]
pub(crate) fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + exp(-x))
}

/// ln(1 + e^x), without overflow.
#[inline(always)]
pub(crate) fn softplus(x: f64) -> f64 {
    x.max(0.0) + log1p_unit(exp(-x.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(a: f64, b: f64) -> f64 {
        if a == b { 0.0 } else { ((a - b) / b).abs() }
    }

    #[test]
    fn exp_matches_std() {
        let mut worst: f64 = 0.0;
        let mut x = -700.0;
        while x < 700.0 {
            worst = worst.max(rel(exp(x), x.exp()));
            x += 0.0137;
        }
        for x in [0.0, -0.0, 1e-300, -1e-300, 0.5, -0.5, 1.0, 708.9, -707.9] {
            worst = worst.max(rel(exp(x), x.exp()));
        }
        assert!(worst < 1e-14, "{worst}");
        assert_eq!(exp(-1000.0), exp(-708.0));
        assert!(exp(1000.0).is_finite());
        assert_eq!(exp(0.0), 1.0);
    }

    #[test]
    fn log1p_matches_std() {
        let mut worst: f64 = 0.0;
        for i in 0..=100_000 {
            let u = f64::from(i) / 100_000.0;
            worst = worst.max(rel(log1p_unit(u), u.ln_1p()));
        }
        for u in [1e-300, 1e-17, 1e-10, 1e-5] {
            worst = worst.max(rel(log1p_unit(u), u.ln_1p()));
        }
        assert!(worst < 3e-14, "{worst}");
        assert_eq!(log1p_unit(0.0), 0.0);
    }

    #[test]
    fn losses_match_std() {
        // Close in relative terms, or both below 1e-300 (where `exp`
        // saturates instead of underflowing to zero).
        let close = |a: f64, b: f64| rel(a, b) < 3e-14 || (a.abs() < 1e-300 && b.abs() < 1e-300);
        for x in [-800.0, -40.0, -3.0, -1e-9, 0.0, 1e-9, 2.5, 40.0, 800.0f64] {
            assert!(close(sigmoid(x), 1.0 / (1.0 + (-x).exp())), "{x}");
            assert!(
                close(softplus(x), x.max(0.0) + (-x.abs()).exp().ln_1p()),
                "{x}"
            );
        }
    }
}
