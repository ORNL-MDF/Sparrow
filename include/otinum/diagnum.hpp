#pragma once

// EXPERIMENTAL: diagonal OTI numbers.
//
// oti::diagnum<M, N, Coeff> keeps the real part plus the *pure* Taylor terms
// eps_i^k (k = 1..N) of M directions, and drops every mixed term eps_i*eps_j.
// The kept monomials form a downward-closed set (every divisor of eps_i^k is
// kept), so truncating to it is a ring homomorphism: every coefficient a
// diagnum stores is exactly the matching pure coefficient a full
// otinum<M, N> would compute. In effect it is M univariate truncated Taylor
// series that share a single real part.
//
// Directions need not be coordinate axes. variable(i, x) seeds input x along
// axis i (one direction per input); seed(x, {c_0, ..., c_{M-1}}) gives an input
// its component along each of M arbitrary directions v_k. Either way,
// deriv(k, n) is the n-th derivative of t -> f(x0 + t * v_k) at t = 0, which
// for axis seeding is the pure partial d^n f / dx_k^n. Mixed derivatives are
// not available from a single diagnum.
//
// Storage is order-major: c[0] is the real part and c[1 + (n-1)*M + k] is the
// order-n coefficient of direction k. All M directions of one order are
// contiguous, so each step of a product is one elementwise vector operation
// across the directions.
//
// Cost per multiplication is 1 + M*((N+1)(N+2)/2 - 1) products, versus
// binomial(2M+N, N) for the full otinum<M, N> (2.9x fewer at <6,2>, 21x fewer at
// <6,4>). Stored coefficients: 1 + M*N versus binomial(M+N, N).
//
// This header is outside the otinum.hpp umbrella while the type is
// experimental. See docs/plans/diagonal_oti.md.

#include "otinum/detail/table_algorithms.hpp"
#include "otinum/taylor.hpp"

namespace oti {

namespace detail {

// Compile-time tables for the diagonal algebra, with the same members as
// tables<M, N> so the shared table algorithms (detail/table_algorithms.hpp)
// run unchanged. Terms are listed by output in flat (graded) order; output
// (k, n) collects the n + 1 terms (k, j) * (k, n - j), j = 0..n.
template <int M, int N>
struct diag_tables {
    static constexpr int ncoeffs = 1 + M * N;
    static constexpr int nproducts = 1 + M * ((N + 1) * (N + 2) / 2 - 1);

    static constexpr int index(int k, int n) noexcept
    {
        return n == 0 ? 0 : 1 + (n - 1) * M + k;
    }

private:
    static constexpr array<int, ncoeffs> make_order_of() noexcept
    {
        array<int, ncoeffs> o{};
        for (int i = 1; i < ncoeffs; ++i) {
            o[static_cast<std::size_t>(i)] = (i - 1) / M + 1;
        }
        return o;
    }

    static constexpr array<int, N + 2> make_order_offset() noexcept
    {
        array<int, N + 2> o{};
        for (int n = 1; n <= N; ++n) {
            o[static_cast<std::size_t>(n)] = index(0, n);
        }
        o[static_cast<std::size_t>(N + 1)] = ncoeffs;
        return o;
    }

    static constexpr array<product_term, nproducts> make_terms() noexcept
    {
        array<product_term, nproducts> t{};
        int p = 0;
        t[static_cast<std::size_t>(p++)] = product_term{0, 0, 0};
        for (int n = 1; n <= N; ++n) {
            for (int k = 0; k < M; ++k) {
                for (int j = 0; j <= n; ++j) {
                    t[static_cast<std::size_t>(p++)] =
                        product_term{index(k, j), index(k, n - j), index(k, n)};
                }
            }
        }
        return t;
    }

    static constexpr array<int, ncoeffs + 1> make_product_offset() noexcept
    {
        array<int, ncoeffs + 1> off{};
        off[1] = 1;
        for (int i = 1; i < ncoeffs; ++i) {
            off[static_cast<std::size_t>(i + 1)] =
                off[static_cast<std::size_t>(i)] + (i - 1) / M + 2;
        }
        return off;
    }

public:
    static constexpr array<int, ncoeffs> order_of = make_order_of();
    static constexpr array<int, N + 2> order_offset = make_order_offset();
    static constexpr array<product_term, nproducts> product_terms_by_output = make_terms();
    static constexpr array<int, ncoeffs + 1> product_offset = make_product_offset();
};

} // namespace detail

template <int M, int N, class Coeff = double>
class alignas(detail::otinum_alignment<Coeff, 1 + M * N>()) diagnum {
    static_assert(std::is_floating_point<Coeff>::value,
                  "diagnum coefficient type must be float, double, or another floating-point type");
    static_assert(M >= 1, "diagnum needs at least one direction");
    static_assert(N >= 0, "diagnum order must be non-negative");

public:
    using coeff_type = Coeff;
    using table_type = detail::diag_tables<M, N>;

    static constexpr int ndirs = M;
    static constexpr int order = N;
    static constexpr int ncoeffs = 1 + M * N;

    // Flat index of the order-n coefficient of direction k (n == 0 is the
    // shared real part).
    static OTI_CONSTEXPR_FUNCTION int index(int k, int n) noexcept
    {
        return n == 0 ? 0 : 1 + (n - 1) * M + k;
    }

    OTI_CONSTEXPR_FUNCTION diagnum() noexcept {}

    // Lift a scalar. Every derivative coefficient is zero.
    OTI_CONSTEXPR_FUNCTION diagnum(Coeff real)
    {
        c_[0] = real;
    }

    // value + eps_i: seed an input along axis i.
    static OTI_CONSTEXPR_FUNCTION diagnum variable(int i, Coeff value = Coeff(0))
    {
        diagnum out(value);
        OTI_ASSERT(i >= 0 && i < M);
        if constexpr (N > 0) {
            out.c_[static_cast<std::size_t>(index(i, 1))] = Coeff(1);
        }
        return out;
    }

    // value + sum_k components[k] * eps_k: seed an input whose component along
    // direction v_k is components[k].
    static OTI_CONSTEXPR_FUNCTION diagnum seed(Coeff value,
                                               detail::array<Coeff, M> const& components)
    {
        diagnum out(value);
        if constexpr (N > 0) {
            for (int k = 0; k < M; ++k) {
                out.c_[static_cast<std::size_t>(index(k, 1))] =
                    components[static_cast<std::size_t>(k)];
            }
        }
        return out;
    }

    static OTI_CONSTEXPR_FUNCTION diagnum from_coeffs(detail::array<Coeff, ncoeffs> const& coeffs)
    {
        diagnum out;
        out.c_ = coeffs;
        return out;
    }

    OTI_CONSTEXPR_FUNCTION Coeff real() const noexcept
    {
        return c_[0];
    }

    explicit OTI_CONSTEXPR_FUNCTION operator Coeff() const noexcept
    {
        return c_[0];
    }

    OTI_CONSTEXPR_FUNCTION Coeff operator[](int flat_index) const noexcept
    {
        return c_[static_cast<std::size_t>(flat_index)];
    }

    OTI_CONSTEXPR_FUNCTION Coeff& operator[](int flat_index) noexcept
    {
        return c_[static_cast<std::size_t>(flat_index)];
    }

    // Normalized Taylor coefficient f^(n) / n! along direction k. Orders above
    // N return zero, mirroring otinum::coeff outside the configured order.
    OTI_CONSTEXPR_FUNCTION Coeff coeff(int k, int n) const noexcept
    {
        OTI_ASSERT(k >= 0 && k < M && n >= 0);
        if (n > N) {
            return Coeff(0);
        }
        return c_[static_cast<std::size_t>(index(k, n))];
    }

    OTI_CONSTEXPR_FUNCTION void set_coeff(int k, int n, Coeff value) noexcept
    {
        OTI_ASSERT(k >= 0 && k < M && n >= 0 && n <= N);
        c_[static_cast<std::size_t>(index(k, n))] = value;
    }

    // Ordinary derivative d^n/dt^n f(x0 + t * v_k) at t = 0, i.e. n! * coeff(k, n).
    OTI_CONSTEXPR_FUNCTION Coeff deriv(int k, int n) const noexcept
    {
        Coeff factorial = Coeff(1);
        for (int j = 2; j <= n; ++j) {
            factorial *= static_cast<Coeff>(j);
        }
        return coeff(k, n) * factorial;
    }

    OTI_CONSTEXPR_FUNCTION detail::array<Coeff, ncoeffs> const& data() const noexcept
    {
        return c_;
    }

    OTI_CONSTEXPR diagnum& operator+=(diagnum const& rhs) noexcept
    {
        for (int i = 0; i < ncoeffs; ++i) {
            c_[static_cast<std::size_t>(i)] += rhs.c_[static_cast<std::size_t>(i)];
        }
        return *this;
    }

    OTI_CONSTEXPR diagnum& operator-=(diagnum const& rhs) noexcept
    {
        for (int i = 0; i < ncoeffs; ++i) {
            c_[static_cast<std::size_t>(i)] -= rhs.c_[static_cast<std::size_t>(i)];
        }
        return *this;
    }

    OTI_CONSTEXPR diagnum& operator*=(diagnum const& rhs) noexcept
    {
        *this = (*this) * rhs;
        return *this;
    }

    diagnum& operator/=(diagnum const& rhs) noexcept
    {
        *this = (*this) / rhs;
        return *this;
    }

    template <class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
    OTI_CONSTEXPR diagnum& operator+=(Scalar rhs) noexcept
    {
        c_[0] += static_cast<Coeff>(rhs);
        return *this;
    }

    template <class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
    OTI_CONSTEXPR diagnum& operator-=(Scalar rhs) noexcept
    {
        c_[0] -= static_cast<Coeff>(rhs);
        return *this;
    }

    template <class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
    OTI_CONSTEXPR diagnum& operator*=(Scalar rhs) noexcept
    {
        Coeff const factor = static_cast<Coeff>(rhs);
        for (int i = 0; i < ncoeffs; ++i) {
            c_[static_cast<std::size_t>(i)] *= factor;
        }
        return *this;
    }

    // Same singular-divisor contract as otinum: dividing by zero keeps the
    // scalar quotient and marks every derivative NaN.
    template <class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
    OTI_CONSTEXPR diagnum& operator/=(Scalar rhs) noexcept
    {
        Coeff const divisor = static_cast<Coeff>(rhs);
        bool const singular = !detail::oti_isfinite(Coeff(1) / divisor);
        c_[0] /= divisor;
        for (int i = 1; i < ncoeffs; ++i) {
            c_[static_cast<std::size_t>(i)] =
                singular ? static_cast<Coeff>(NAN) : c_[static_cast<std::size_t>(i)] / divisor;
        }
        return *this;
    }

private:
    detail::array<Coeff, ncoeffs> c_{};
};

// ---- comparisons: real part only, as for otinum ----------------------------

#define OTI_DIAGNUM_COMPARISON(op)                                                         \
    template <int M, int N, class Coeff>                                                   \
    OTI_CONSTEXPR_FUNCTION bool operator op(diagnum<M, N, Coeff> const& lhs,                \
                                            diagnum<M, N, Coeff> const& rhs) noexcept       \
    {                                                                                      \
        return lhs.real() op rhs.real();                                                   \
    }                                                                                      \
    template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0> \
    OTI_CONSTEXPR_FUNCTION bool operator op(diagnum<M, N, Coeff> const& lhs,                \
                                            Scalar rhs) noexcept                           \
    {                                                                                      \
        return lhs.real() op static_cast<Coeff>(rhs);                                      \
    }                                                                                      \
    template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0> \
    OTI_CONSTEXPR_FUNCTION bool operator op(Scalar lhs,                                     \
                                            diagnum<M, N, Coeff> const& rhs) noexcept       \
    {                                                                                      \
        return static_cast<Coeff>(lhs) op rhs.real();                                      \
    }

OTI_DIAGNUM_COMPARISON(==)
OTI_DIAGNUM_COMPARISON(!=)
OTI_DIAGNUM_COMPARISON(<)
OTI_DIAGNUM_COMPARISON(<=)
OTI_DIAGNUM_COMPARISON(>)
OTI_DIAGNUM_COMPARISON(>=)

#undef OTI_DIAGNUM_COMPARISON

// ---- linear arithmetic -------------------------------------------------------

template <int M, int N, class Coeff>
OTI_CONSTEXPR diagnum<M, N, Coeff> operator+(diagnum<M, N, Coeff> lhs,
                                             diagnum<M, N, Coeff> const& rhs) noexcept
{
    lhs += rhs;
    return lhs;
}

template <int M, int N, class Coeff>
OTI_CONSTEXPR diagnum<M, N, Coeff> operator-(diagnum<M, N, Coeff> lhs,
                                             diagnum<M, N, Coeff> const& rhs) noexcept
{
    lhs -= rhs;
    return lhs;
}

template <int M, int N, class Coeff>
OTI_CONSTEXPR diagnum<M, N, Coeff> operator-(diagnum<M, N, Coeff> value) noexcept
{
    for (int i = 0; i < diagnum<M, N, Coeff>::ncoeffs; ++i) {
        value[i] = -value[i];
    }
    return value;
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_CONSTEXPR diagnum<M, N, Coeff> operator+(diagnum<M, N, Coeff> lhs, Scalar rhs) noexcept
{
    lhs += rhs;
    return lhs;
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_CONSTEXPR diagnum<M, N, Coeff> operator+(Scalar lhs, diagnum<M, N, Coeff> rhs) noexcept
{
    rhs += lhs;
    return rhs;
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_CONSTEXPR diagnum<M, N, Coeff> operator-(diagnum<M, N, Coeff> lhs, Scalar rhs) noexcept
{
    lhs -= rhs;
    return lhs;
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_CONSTEXPR diagnum<M, N, Coeff> operator-(Scalar lhs, diagnum<M, N, Coeff> rhs) noexcept
{
    rhs = -rhs;
    rhs += lhs;
    return rhs;
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_CONSTEXPR diagnum<M, N, Coeff> operator*(diagnum<M, N, Coeff> lhs, Scalar rhs) noexcept
{
    lhs *= rhs;
    return lhs;
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_CONSTEXPR diagnum<M, N, Coeff> operator*(Scalar lhs, diagnum<M, N, Coeff> rhs) noexcept
{
    rhs *= lhs;
    return rhs;
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_CONSTEXPR diagnum<M, N, Coeff> operator/(diagnum<M, N, Coeff> lhs, Scalar rhs) noexcept
{
    lhs /= rhs;
    return lhs;
}

// ---- multiplication and division ---------------------------------------------

namespace detail {

// The same unrolled fold as otinum's product: each (lhs, rhs, out) triple is
// read at a compile-time pack index, so it folds to literal offsets.
template <int M, int N, class Coeff, std::size_t... P>
OTI_CONSTEXPR_FUNCTION void diag_mul_into(diagnum<M, N, Coeff>& out,
                                          diagnum<M, N, Coeff> const& a,
                                          diagnum<M, N, Coeff> const& b,
                                          std::index_sequence<P...>) noexcept
{
    using tb = diag_tables<M, N>;
    ((out[tb::product_terms_by_output[P].out] +=
      a[tb::product_terms_by_output[P].lhs] * b[tb::product_terms_by_output[P].rhs]),
     ...);
}

} // namespace detail

// Truncated product: per direction k and order n,
//   out[n][k] = sum_{j=0}^{n} a[j][k] * b[n-j][k]   (a[0][k] = a0, the shared real part)
template <int M, int N, class Coeff>
OTI_CONSTEXPR diagnum<M, N, Coeff> operator*(diagnum<M, N, Coeff> const& a,
                                             diagnum<M, N, Coeff> const& b) noexcept
{
    diagnum<M, N, Coeff> out;
    detail::diag_mul_into(out, a, b,
                          std::make_index_sequence<detail::diag_tables<M, N>::nproducts>{});
    return out;
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> operator/(diagnum<M, N, Coeff> const& a,
                                            diagnum<M, N, Coeff> const& b) noexcept
{
    return detail::table_divide(a, b);
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_FUNCTION diagnum<M, N, Coeff> operator/(Scalar lhs, diagnum<M, N, Coeff> const& rhs) noexcept
{
    return detail::table_divide(diagnum<M, N, Coeff>(static_cast<Coeff>(lhs)), rhs);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> inv(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::table_divide(diagnum<M, N, Coeff>(Coeff(1)), value);
}

// ---- scalar-function composition ---------------------------------------------
//
// f(a + h) = sum_k t[k] h^k with t[k] = f^(k)(a) / k!, through the shared
// table_apply_scalar (detail/table_algorithms.hpp). The scalar coefficients t
// are computed once and shared by all M directions; in the diagonal algebra
// h^k is just the univariate power along each direction.

namespace detail {

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> apply_scalar_diag(array<Coeff, N + 1> const& t,
                                                    diagnum<M, N, Coeff> const& value) noexcept
{
    return table_apply_scalar(t, value);
}

} // namespace detail

// ---- the functions.hpp surface -------------------------------------------------

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> exp(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_exp(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> log(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_log(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> log10(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_log10(value);
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_FUNCTION diagnum<M, N, Coeff> log_base(diagnum<M, N, Coeff> const& value, Scalar base) noexcept
{
    return log(value) / detail::oti_log(static_cast<Coeff>(base));
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_FUNCTION diagnum<M, N, Coeff> pow(diagnum<M, N, Coeff> const& value, Scalar exponent) noexcept
{
    return detail::recur_pow(value, static_cast<Coeff>(exponent));
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> pow(diagnum<M, N, Coeff> const& lhs,
                                      diagnum<M, N, Coeff> const& rhs) noexcept
{
    return detail::recur_pow_oti(lhs, rhs);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> sqrt(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_sqrt(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> cbrt(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_cbrt(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> sin(diagnum<M, N, Coeff> const& value) noexcept
{
    diagnum<M, N, Coeff> s;
    diagnum<M, N, Coeff> c;
    detail::recur_sincos(value, s, c);
    return s;
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> cos(diagnum<M, N, Coeff> const& value) noexcept
{
    diagnum<M, N, Coeff> s;
    diagnum<M, N, Coeff> c;
    detail::recur_sincos(value, s, c);
    return c;
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> tan(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_tan(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> sinh(diagnum<M, N, Coeff> const& value) noexcept
{
    diagnum<M, N, Coeff> s;
    diagnum<M, N, Coeff> c;
    detail::recur_sinhcosh(value, s, c);
    return s;
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> cosh(diagnum<M, N, Coeff> const& value) noexcept
{
    diagnum<M, N, Coeff> s;
    diagnum<M, N, Coeff> c;
    detail::recur_sinhcosh(value, s, c);
    return c;
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> tanh(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_tanh(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> atan(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_atan(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> asin(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_asin(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> acos(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_acos(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> asinh(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_asinh(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> acosh(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_acosh(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> atanh(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_atanh(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> erf(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_erf(value);
}

template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> erfc(diagnum<M, N, Coeff> const& value) noexcept
{
    return detail::recur_erfc(value);
}

// atan2: derivatives of atan(y / x), real part from the quadrant-correct
// scalar atan2 (see the otinum version in functions.hpp).
template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> atan2(diagnum<M, N, Coeff> const& y,
                                        diagnum<M, N, Coeff> const& x) noexcept
{
    if (!detail::oti_isfinite(y.real()) || !detail::oti_isfinite(x.real())) {
        return detail::singular_result<diagnum<M, N, Coeff>>(detail::oti_atan2(y.real(), x.real()));
    }
    diagnum<M, N, Coeff> out = atan(y / x);
    out[0] = detail::oti_atan2(y.real(), x.real());
    return out;
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_FUNCTION diagnum<M, N, Coeff> atan2(diagnum<M, N, Coeff> const& y, Scalar x) noexcept
{
    Coeff const xc = static_cast<Coeff>(x);
    if (!detail::oti_isfinite(y.real()) || !detail::oti_isfinite(xc)) {
        return detail::singular_result<diagnum<M, N, Coeff>>(detail::oti_atan2(y.real(), xc));
    }
    diagnum<M, N, Coeff> out = atan(y / xc);
    out[0] = detail::oti_atan2(y.real(), xc);
    return out;
}

template <int M, int N, class Coeff, class Scalar, scalar_enable_t<Coeff, Scalar> = 0>
OTI_FUNCTION diagnum<M, N, Coeff> atan2(Scalar y, diagnum<M, N, Coeff> const& x) noexcept
{
    Coeff const yc = static_cast<Coeff>(y);
    if (!detail::oti_isfinite(yc) || !detail::oti_isfinite(x.real())) {
        return detail::singular_result<diagnum<M, N, Coeff>>(detail::oti_atan2(yc, x.real()));
    }
    diagnum<M, N, Coeff> out = atan(diagnum<M, N, Coeff>(yc) / x);
    out[0] = detail::oti_atan2(yc, x.real());
    return out;
}

// abs: sign-scaled away from zero; NaN derivatives at an exact zero with a
// nonzero perturbation (see the otinum version for the reasoning).
template <int M, int N, class Coeff>
OTI_FUNCTION diagnum<M, N, Coeff> abs(diagnum<M, N, Coeff> const& value) noexcept
{
    Coeff const r = value.real();
    if (r > Coeff(0) || r != r) {
        return value;
    }
    if (r < Coeff(0)) {
        return -value;
    }
    constexpr int n = diagnum<M, N, Coeff>::ncoeffs;
    for (int i = 1; i < n; ++i) {
        if (value[i] != Coeff(0)) {
            diagnum<M, N, Coeff> out;
            for (int j = 1; j < n; ++j) {
                out[j] = static_cast<Coeff>(NAN);
            }
            return out;
        }
    }
    return value;
}

} // namespace oti
