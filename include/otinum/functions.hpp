#pragma once

// Public mathematical functions for oti::otinum.
//
// This header provides <cmath>-style overloads such as exp, log, pow, sin, cos,
// and abs. Primitive analytic functions are lifted to OTI values through the
// scalar Taylor-composition helpers in taylor.hpp. Simpler derived functions
// such as sqrt, tan, sinh, and tanh are expressed in terms of those primitives
// and the arithmetic operators from core.hpp.

#include "otinum/taylor.hpp"

namespace oti {

// Public <cmath>-style overloads for otinum. Domain behavior follows the
// underlying scalar <cmath> calls on value.real().
// TODO: Decide whether the public API should document/recommend qualified
// oti:: calls only, or also explicitly support unqualified ADL-style calls.
template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> exp(otinum<M, N, Coeff> const& value) noexcept
{
    OTI_PROFILE_COUNT(exp);
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    // One-pass ODE recurrence (see recur_exp in taylor.hpp).
    return detail::recur_exp(value);
#else
    // Use the same scalar Taylor-composition path as the other analytic
    // functions in this header.
    return detail::apply_scalar_reference(detail::exp_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> log(otinum<M, N, Coeff> const& value) noexcept
{
    OTI_PROFILE_COUNT(log);
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    // One-pass ODE recurrence; falls back to the power chain off its domain.
    return detail::recur_log(value);
#else
    // apply_scalar evaluates the Taylor expansion of log around value.real()
    // and substitutes the nilpotent part of value into that expansion.
    return detail::apply_scalar_reference(detail::log_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> log10(otinum<M, N, Coeff> const& value) noexcept
{
    // Real part from std::log10; derivatives are log's scaled by 1 / ln 10.
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_log10(value);
#else
    Coeff const x0 = value.real();
    return detail::apply_scalar_reference(
        detail::log_base_coeffs<N>(x0, detail::oti_log10(x0),
                                   static_cast<Coeff>(0.43429448190325182765)), // 1 / ln 10
        value);
#endif
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_FUNCTION otinum<M, N, Coeff> log_base(otinum<M, N, Coeff> const& value, Scalar base) noexcept
{
    // User-specified-base logarithm via log(value) / log(base). Deliberately not
    // named logb: std::logb extracts the (radix) exponent of a value and takes a
    // single argument, which is a different operation from a base-b logarithm.
    return log(value) / detail::oti_log(static_cast<Coeff>(base));
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_FUNCTION otinum<M, N, Coeff> pow(otinum<M, N, Coeff> const& value, Scalar exponent) noexcept
{
    OTI_PROFILE_COUNT(pow);
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    // One-pass ODE recurrence; falls back to the power chain off its domain
    // (including a zero base, where integer powers have finite derivatives).
    return detail::recur_pow(value, static_cast<Coeff>(exponent));
#else
    // The exponent is scalar, so use the direct Taylor coefficients of x^p
    // instead of composing exp(p * log(x)). pow(x, 0) is the constant 1 for
    // every base, inf and NaN included, as in recur_pow.
    Coeff const p = static_cast<Coeff>(exponent);
    if (p == Coeff(0)) {
        return otinum<M, N, Coeff>(Coeff(1));
    }
    return detail::apply_scalar_reference(detail::pow_coeffs<N>(value.real(), p), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> pow(otinum<M, N, Coeff> const& lhs,
                                     otinum<M, N, Coeff> const& rhs) noexcept
{
    OTI_PROFILE_COUNT(pow);
    // a^b = exp(b * log(a)) for the derivatives (so they need lhs.real() > 0),
    // with the real part from std::pow (see recur_pow_oti in taylor.hpp).
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_pow_oti(lhs, rhs);
#else
    // exp composed with rhs * log(lhs), seeded with std::pow's value, under the
    // same domain rule as recur_pow_oti: NaN derivatives unless lhs.real() > 0.
    // (The check is explicit: with a zero seed, pow(0, y) > 0, the composition
    // would not carry log's NaN derivatives through.)
    using T = otinum<M, N, Coeff>;
    Coeff const y0 = detail::oti_pow(lhs.real(), rhs.real());
    if (!(lhs.real() > Coeff(0)) || !detail::oti_isfinite(lhs.real()) ||
        !detail::oti_isfinite(rhs.real()) || !detail::oti_isfinite(y0)) {
        return detail::singular_result<T>(y0);
    }
    return detail::apply_scalar(detail::seeded_exp_coeffs<N>(y0), rhs * log(lhs));
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> sqrt(otinum<M, N, Coeff> const& value) noexcept
{
    // One-sum recurrence from y^2 = x, real part from std::sqrt (pow(x, 0.5)
    // was not always bit-identical to it).
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_sqrt(value);
#else
    return detail::apply_scalar_reference(detail::sqrt_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> cbrt(otinum<M, N, Coeff> const& value) noexcept
{
    // cbrt(x) is the real cube root, defined for x < 0 unlike pow(x, 1/3). Its
    // dedicated coefficient generator uses std::cbrt on the real branch.
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_cbrt(value);
#else
    return detail::apply_scalar_reference(detail::cbrt_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> sin(otinum<M, N, Coeff> const& value) noexcept
{
    OTI_PROFILE_COUNT(sin);
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    // The sin/cos recurrence produces both; return sin.
    otinum<M, N, Coeff> s;
    otinum<M, N, Coeff> c;
    detail::recur_sincos(value, s, c);
    return s;
#else
    // sin/cos use precomputed Taylor coefficients with the same generic
    // scalar-function machinery as log and scalar pow.
    return detail::apply_scalar_reference(detail::sin_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> cos(otinum<M, N, Coeff> const& value) noexcept
{
    OTI_PROFILE_COUNT(cos);
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    otinum<M, N, Coeff> s;
    otinum<M, N, Coeff> c;
    detail::recur_sincos(value, s, c);
    return c;
#else
    // See sin(): only the scalar Taylor coefficients differ.
    return detail::apply_scalar_reference(detail::cos_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> tan(otinum<M, N, Coeff> const& value) noexcept
{
    OTI_PROFILE_COUNT(tan);
    // Riccati recurrence t' = 1 + t^2 (one pass, instead of sin / cos).
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_tan(value);
#else
    return detail::apply_scalar_reference(detail::tan_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> sinh(otinum<M, N, Coeff> const& value) noexcept
{
    OTI_PROFILE_COUNT(sinh);
    // The sinh/cosh recurrence produces both; return sinh. (The former
    // (exp(x) - exp(-x)) / 2 cancelled badly near 0.)
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    otinum<M, N, Coeff> s;
    otinum<M, N, Coeff> c;
    detail::recur_sinhcosh(value, s, c);
    return s;
#else
    return detail::apply_scalar_reference(detail::sinh_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> cosh(otinum<M, N, Coeff> const& value) noexcept
{
    OTI_PROFILE_COUNT(cosh);
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    otinum<M, N, Coeff> s;
    otinum<M, N, Coeff> c;
    detail::recur_sinhcosh(value, s, c);
    return c;
#else
    return detail::apply_scalar_reference(detail::cosh_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> tanh(otinum<M, N, Coeff> const& value) noexcept
{
    OTI_PROFILE_COUNT(tanh);
    // Riccati recurrence t' = 1 - t^2, seeded with sech^2 (see recur_tanh).
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_tanh(value);
#else
    return detail::apply_scalar_reference(detail::tanh_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> atan(otinum<M, N, Coeff> const& value) noexcept
{
    // (1 + x^2) atan'(x) = 1, solved in one pass with 1 + x^2 built alongside.
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_atan(value);
#else
    return detail::apply_scalar_reference(detail::atan_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> asin(otinum<M, N, Coeff> const& value) noexcept
{
    // Singular at |real()| >= 1 (vertical tangent / out of domain): the real
    // value with NaN derivatives. Recurrence with companion cos(asin x).
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_asin(value);
#else
    return detail::apply_scalar_reference(detail::asin_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> acos(otinum<M, N, Coeff> const& value) noexcept
{
    // As asin, with companion sin(acos x).
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_acos(value);
#else
    return detail::apply_scalar_reference(detail::acos_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> asinh(otinum<M, N, Coeff> const& value) noexcept
{
    // asinh is entire on the reals. Recurrence with companion cosh(asinh x).
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_asinh(value);
#else
    return detail::apply_scalar_reference(detail::asinh_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> acosh(otinum<M, N, Coeff> const& value) noexcept
{
    // Singular at real() <= 1 (vertical tangent at 1, out of domain below): the
    // real value with NaN derivatives. Recurrence with companion sinh(acosh x).
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_acosh(value);
#else
    return detail::apply_scalar_reference(detail::acosh_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> atanh(otinum<M, N, Coeff> const& value) noexcept
{
    // Singular at |real()| >= 1 (poles at +/-1, out of domain beyond).
    // (1 - x^2) atanh'(x) = 1, solved like atan.
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_atanh(value);
#else
    return detail::apply_scalar_reference(detail::atanh_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> erf(otinum<M, N, Coeff> const& value) noexcept
{
    // erf is entire. erf' = (2 / sqrt(pi)) e^(-x^2), with the Gaussian solved
    // alongside (see table_erf_solve).
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_erf(value);
#else
    return detail::apply_scalar_reference(detail::erf_coeffs<N>(value.real()), value);
#endif
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> erfc(otinum<M, N, Coeff> const& value) noexcept
{
    // erfc = 1 - erf with the real part from the dedicated scalar erfc, which
    // stays accurate for large positive arguments where 1 - erf(x) cancels.
#if OTI_DETAIL_LIBRARY_ALGORITHMS
    return detail::recur_erfc(value);
#else
    return detail::apply_scalar_reference(detail::erfc_coeffs<N>(value.real()), value);
#endif
}

// Two-argument arctangent. The nilpotent (derivative) part of atan2(y, x) equals
// that of atan(y / x); only the real part differs, by a quadrant-dependent
// constant, so we take atan(y / x) and overwrite the real coefficient with the
// quadrant-correct std::atan2 value. Exact for all supported orders when
// x.real() != 0. A non-finite real part in either argument gives the scalar
// atan2 value with NaN derivatives, like every elementary function at a
// non-finite input. On the y-axis (x.real() == 0) the value is still correct but
// the derivatives are NaN, because y / x passes through a pole -- the same
// singular-point convention used elsewhere in the library.
template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> atan2(otinum<M, N, Coeff> const& y,
                                      otinum<M, N, Coeff> const& x) noexcept
{
    if (!detail::oti_isfinite(y.real()) || !detail::oti_isfinite(x.real())) {
        return detail::singular_result<otinum<M, N, Coeff>>(detail::oti_atan2(y.real(), x.real()));
    }
    otinum<M, N, Coeff> out = atan(y / x);
    out[0] = detail::oti_atan2(y.real(), x.real());
    return out;
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_FUNCTION otinum<M, N, Coeff> atan2(otinum<M, N, Coeff> const& y, Scalar x) noexcept
{
    Coeff const xc = static_cast<Coeff>(x);
    if (!detail::oti_isfinite(y.real()) || !detail::oti_isfinite(xc)) {
        return detail::singular_result<otinum<M, N, Coeff>>(detail::oti_atan2(y.real(), xc));
    }
    otinum<M, N, Coeff> out = atan(y / xc);
    out[0] = detail::oti_atan2(y.real(), xc);
    return out;
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_FUNCTION otinum<M, N, Coeff> atan2(Scalar y, otinum<M, N, Coeff> const& x) noexcept
{
    Coeff const yc = static_cast<Coeff>(y);
    if (!detail::oti_isfinite(yc) || !detail::oti_isfinite(x.real())) {
        return detail::singular_result<otinum<M, N, Coeff>>(detail::oti_atan2(yc, x.real()));
    }
    otinum<M, N, Coeff> out = atan(otinum<M, N, Coeff>(yc) / x);
    out[0] = detail::oti_atan2(yc, x.real());
    return out;
}

template <int M, int N, class Coeff>
OTI_FUNCTION otinum<M, N, Coeff> abs(otinum<M, N, Coeff> const& value) noexcept
{
    OTI_PROFILE_COUNT(abs);
    // Away from zero abs is locally linear: for real() != 0,
    //   abs(a + h) = sgn(a) * (a + h),
    // since every derivative of abs above first order vanishes there. So the
    // result is just value scaled by the sign of its real part.
    Coeff const r = value.real();
    if (r > Coeff(0)) {
        return value;
    }
    if (r < Coeff(0)) {
        return -value;
    }
    if (r != r) {
        // NaN real part: propagate it unchanged rather than treat it as a kink.
        return value;
    }
    // real() == 0 exactly: |0| = 0 is well defined, but abs is not
    // differentiable here, and the correct local behavior cannot be recovered
    // from the real part alone -- abs(x) (a genuine kink) and abs(x^2) (smooth,
    // tangent to zero) both arrive with real() == 0 yet differ. Rather than
    // guess a subgradient, signal non-differentiability with NaN derivatives. A
    // value that is exactly zero has no perturbation direction and is returned
    // unchanged.
    constexpr int n = otinum<M, N, Coeff>::ncoeffs;
    for (int i = 1; i < n; ++i) {
        if (value[i] != Coeff(0)) {
            otinum<M, N, Coeff> out; // out[0] == 0 == |0|
            for (int j = 1; j < n; ++j) {
                out[j] = static_cast<Coeff>(NAN);
            }
            return out;
        }
    }
    return value;
}

} // namespace oti
