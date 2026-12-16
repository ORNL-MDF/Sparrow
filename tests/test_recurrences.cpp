// Tests for the one-pass algorithms in otinum/detail/table_algorithms.hpp: the
// ODE recurrences behind every elementary function (exp, log, pow, sqrt, cbrt,
// sin/cos, tan, sinh/cosh, tanh, the inverse trig and hyperbolic functions,
// erf/erfc, exp2/log2/log10, hypot) and one-pass division. otinum and diagnum run this same code, so test_diagnum's
// diagnum-against-otinum comparison cannot catch a mistake in it. Every check
// here uses a reference that does not go through the recurrences:
//
//  1. Closed form, with no product tables. For a linear input
//     x = u0 + sum_k a_k eps_k, the coefficient of eps^alpha in f(x) is
//         f^(n)(u0) * prod_k a_k^alpha_k / alpha_k!,   n = |alpha|,
//     with f^(n) written out by hand, or for tan, tanh and the inverse
//     functions from textbook 1-D series arithmetic, in long double. Checked
//     up to order 8, including small and large arguments where the former
//     compositions lost accuracy. Where the closed form is exactly zero (a direction with
//     a_k = 0, or an integer power above its degree), the result must be
//     exactly zero as well.
//  2. The power chain (master's algorithm, table_apply_scalar) on inputs with
//     nonzero higher-order coefficients, across the edge cases: zero, tiny,
//     huge and negative real parts, NaN and infinities. NaN and infinity
//     patterns must agree exactly, and real parts bit for bit. Functions
//     without a chain are checked against their former compositions at
//     moderate arguments, and the domain rule (off the domain or at a
//     non-finite input: scalar value, NaN derivatives) directly.
//  3. Exact results: constants keep exactly zero derivatives, pow(x, 0) and
//     pow(x, 1) are exact, and every real part equals the scalar <cmath> call
//     (and double a / b) bit for bit, at fixed points and over 20000 random
//     inputs per function. The exception is sin and cos, within 1 ulp (the
//     compiler may compute them with one sincos call).
//  4. Division against otinum's inv() (a separate solver), b * (a / b) = a,
//     and the singular-divisor contract.

#include "test_utils.hpp"

#include <cstdio>
#include <limits>
#include <random>
#include <type_traits>

#include "otinum/diagnum.hpp"

namespace {

namespace d = oti::detail;
using ld = long double;

int failures = 0;

// ---- shapes and functions --------------------------------------------------------

template <class T>
struct shape_name;

template <int M, int N, class C>
struct shape_name<oti::otinum<M, N, C>> {
    static void print(char* buf, std::size_t n)
    {
        std::snprintf(buf, n, "otinum<%d,%d%s>", M, N, sizeof(C) == 4 ? ",float" : "");
    }
};

template <int M, int N, class C>
struct shape_name<oti::diagnum<M, N, C>> {
    static void print(char* buf, std::size_t n)
    {
        std::snprintf(buf, n, "diagnum<%d,%d%s>", M, N, sizeof(C) == 4 ? ",float" : "");
    }
};

template <class T>
struct is_otinum : std::false_type {};

template <int M, int N, class C>
struct is_otinum<oti::otinum<M, N, C>> : std::true_type {};

enum class fn {
    exp, log, pow, cbrt, sin, cos, recip, inv, // the first recurrences (2026-11-30)
    sqrt, tan, sinh, cosh, tanh, atan, asin, acos, asinh, acosh, atanh, erf, erfc,
    exp2, log2, log10 // given recurrences on 2026-12-01
};

struct func {
    fn f;
    double p; // exponent, for fn::pow
    char const* name;
};

// exp2 and log2 exist for otinum only (interop.hpp).
bool otinum_only(fn f)
{
    return f == fn::exp2 || f == fn::log2;
}

// Every elementary function follows one rule at a non-finite input (decided
// 2026-12-01): the scalar value with NaN derivatives. The one exception is
// pow(x, 0), the constant 1.
bool nonfinite_rule(func const& f)
{
    return !(f.f == fn::pow && f.p == 0.0);
}

// Every function that also has a power-chain reference (a *_coeffs generator).
func const chain_funcs[] = {
    {fn::exp, 0, "exp"},          {fn::log, 0, "log"},          {fn::pow, 2.0, "pow(2)"},
    {fn::pow, 3.0, "pow(3)"},     {fn::pow, -1.5, "pow(-1.5)"}, {fn::pow, 0.5, "pow(0.5)"},
    {fn::pow, 2.5, "pow(2.5)"},   {fn::pow, 0.0, "pow(0)"},     {fn::cbrt, 0, "cbrt"},
    {fn::sin, 0, "sin"},          {fn::cos, 0, "cos"},          {fn::atan, 0, "atan"},
    {fn::asin, 0, "asin"},        {fn::acos, 0, "acos"},        {fn::asinh, 0, "asinh"},
    {fn::acosh, 0, "acosh"},      {fn::atanh, 0, "atanh"},      {fn::erf, 0, "erf"},
    {fn::erfc, 0, "erfc"},
};

template <class T>
T apply(func const& f, T const& x)
{
    using C = typename T::coeff_type;
    switch (f.f) {
    case fn::exp: return oti::exp(x);
    case fn::log: return oti::log(x);
    case fn::pow: return oti::pow(x, static_cast<C>(f.p));
    case fn::cbrt: return oti::cbrt(x);
    case fn::sin: return oti::sin(x);
    case fn::cos: return oti::cos(x);
    case fn::recip: return T(C(1)) / x; // one-pass division
    case fn::inv: return oti::inv(x);
    case fn::sqrt: return oti::sqrt(x);
    case fn::tan: return oti::tan(x);
    case fn::sinh: return oti::sinh(x);
    case fn::cosh: return oti::cosh(x);
    case fn::tanh: return oti::tanh(x);
    case fn::atan: return oti::atan(x);
    case fn::asin: return oti::asin(x);
    case fn::acos: return oti::acos(x);
    case fn::asinh: return oti::asinh(x);
    case fn::acosh: return oti::acosh(x);
    case fn::atanh: return oti::atanh(x);
    case fn::erf: return oti::erf(x);
    case fn::erfc: return oti::erfc(x);
    case fn::log10: return oti::log10(x);
    case fn::exp2:
    case fn::log2:
        if constexpr (is_otinum<T>::value) {
            return f.f == fn::exp2 ? oti::exp2(x) : oti::log2(x);
        }
        break;
    }
    return x;
}

// The scalar <cmath> call each real part must equal bit for bit.
double scalar(func const& f, double u)
{
    switch (f.f) {
    case fn::exp: return std::exp(u);
    case fn::log: return std::log(u);
    case fn::pow: return std::pow(u, f.p);
    case fn::cbrt: return std::cbrt(u);
    case fn::sin: return std::sin(u);
    case fn::cos: return std::cos(u);
    case fn::recip:
    case fn::inv: return 1.0 / u;
    case fn::sqrt: return std::sqrt(u);
    case fn::tan: return std::tan(u);
    case fn::sinh: return std::sinh(u);
    case fn::cosh: return std::cosh(u);
    case fn::tanh: return std::tanh(u);
    case fn::atan: return std::atan(u);
    case fn::asin: return std::asin(u);
    case fn::acos: return std::acos(u);
    case fn::asinh: return std::asinh(u);
    case fn::acosh: return std::acosh(u);
    case fn::atanh: return std::atanh(u);
    case fn::erf: return std::erf(u);
    case fn::erfc: return std::erfc(u);
    case fn::exp2: return std::exp2(u);
    case fn::log2: return std::log2(u);
    case fn::log10: return std::log10(u);
    }
    return 0;
}

// Same bits, signed zeros included, or both NaN.
bool same_bits(double a, double b)
{
    return (std::isnan(a) && std::isnan(b)) || (a == b && std::signbit(a) == std::signbit(b));
}

// The power chain with the same scalar coefficients: master's algorithm.
template <class T>
T chain(func const& f, T const& x)
{
    using C = typename T::coeff_type;
    constexpr int N = T::order;
    C const u0 = x.real();
    switch (f.f) {
    case fn::exp: return d::table_apply_scalar(d::exp_coeffs<N>(u0), x);
    case fn::log: return d::table_apply_scalar(d::log_coeffs<N>(u0), x);
    case fn::pow: return d::table_apply_scalar(d::pow_coeffs<N>(u0, static_cast<C>(f.p)), x);
    case fn::cbrt: return d::table_apply_scalar(d::cbrt_coeffs<N>(u0), x);
    case fn::sin: return d::table_apply_scalar(d::sin_coeffs<N>(u0), x);
    case fn::cos: return d::table_apply_scalar(d::cos_coeffs<N>(u0), x);
    case fn::atan: return d::table_apply_scalar(d::atan_coeffs<N>(u0), x);
    case fn::asin: return d::table_apply_scalar(d::asin_coeffs<N>(u0), x);
    case fn::acos: return d::table_apply_scalar(d::acos_coeffs<N>(u0), x);
    case fn::asinh: return d::table_apply_scalar(d::asinh_coeffs<N>(u0), x);
    case fn::acosh: return d::table_apply_scalar(d::acosh_coeffs<N>(u0), x);
    case fn::atanh: return d::table_apply_scalar(d::atanh_coeffs<N>(u0), x);
    case fn::erf: return d::table_apply_scalar(d::erf_coeffs<N>(u0), x);
    case fn::erfc: return d::table_apply_scalar(d::erfc_coeffs<N>(u0), x);
    default: break;
    }
    return x;
}

// ---- part 1: closed form ---------------------------------------------------------

ld factorial(int n)
{
    ld r = 1;
    for (int j = 2; j <= n; ++j) {
        r *= j;
    }
    return r;
}

ld falling(ld p, int n)
{
    ld r = 1;
    for (int j = 0; j < n; ++j) {
        r *= p - j;
    }
    return r;
}

// f^(n)(u), written out by hand.
ld nth_derivative(func const& f, ld u, int n)
{
    switch (f.f) {
    case fn::exp: return std::exp(u);
    case fn::log: // (-1)^(n-1) (n-1)! / u^n
        return n == 0 ? std::log(u) : (n % 2 ? 1 : -1) * factorial(n - 1) / std::pow(u, n);
    case fn::pow: return falling(static_cast<ld>(f.p), n) * std::pow(u, static_cast<ld>(f.p) - n);
    case fn::cbrt: { // sign(u)^(n+1) * (1/3)_n * |u|^(1/3 - n)
        ld const s = (u < 0 && n % 2 == 0) ? -1 : 1;
        return s * falling(1.0L / 3, n) * std::pow(std::fabs(u), 1.0L / 3 - n);
    }
    case fn::sin: {
        ld const v[4] = {std::sin(u), std::cos(u), -std::sin(u), -std::cos(u)};
        return v[n % 4];
    }
    case fn::cos: {
        ld const v[4] = {std::cos(u), -std::sin(u), -std::cos(u), std::sin(u)};
        return v[n % 4];
    }
    case fn::recip:
    case fn::inv: // (-1)^n n! / u^(n+1)
        return (n % 2 ? -1 : 1) * factorial(n) / std::pow(u, n + 1);
    default: break; // the rest come from taylor() below
    }
    return 0;
}

// A univariate long double series toolkit for the remaining closed forms: plain
// 1-D Taylor-series arithmetic with textbook formulas, independent of the
// library's tables and recurrences. c[n] is the coefficient of s^n.
constexpr int max_order = 8;

struct series {
    ld c[max_order + 1] = {};
};

series ser_poly(ld a0, ld a1, ld a2)
{
    series s;
    s.c[0] = a0;
    s.c[1] = a1;
    s.c[2] = a2;
    return s;
}

series ser_div(series const& a, series const& b)
{
    series q;
    for (int k = 0; k <= max_order; ++k) {
        ld acc = a.c[k];
        for (int j = 1; j <= k; ++j) {
            acc -= b.c[j] * q.c[k - j];
        }
        q.c[k] = acc / b.c[0];
    }
    return q;
}

// a^p (J. C. P. Miller): k a0 b_k = sum_{j=1..k} ((p + 1) j - k) a_j b_{k-j}.
series ser_pow(series const& a, ld p)
{
    series b;
    b.c[0] = std::pow(a.c[0], p);
    for (int k = 1; k <= max_order; ++k) {
        ld acc = 0;
        for (int j = 1; j <= k; ++j) {
            acc += ((p + 1) * j - k) * a.c[j] * b.c[k - j];
        }
        b.c[k] = acc / (k * a.c[0]);
    }
    return b;
}

// exp(a): k b_k = sum_{j=1..k} j a_j b_{k-j}.
series ser_exp(series const& a)
{
    series b;
    b.c[0] = std::exp(a.c[0]);
    for (int k = 1; k <= max_order; ++k) {
        ld acc = 0;
        for (int j = 1; j <= k; ++j) {
            acc += j * a.c[j] * b.c[k - j];
        }
        b.c[k] = acc / k;
    }
    return b;
}

series ser_scale(series s, ld factor)
{
    for (ld& v : s.c) {
        v *= factor;
    }
    return s;
}

// The antiderivative with constant term c0.
series ser_integral(series const& g, ld c0)
{
    series out;
    out.c[0] = c0;
    for (int k = 1; k <= max_order; ++k) {
        out.c[k] = g.c[k - 1] / k;
    }
    return out;
}

// Taylor coefficients f^(n)(u) / n! of f(u + s).
series taylor(func const& f, ld u)
{
    ld const pi = 3.14159265358979323846264338327950288L;
    series const one = ser_poly(1, 0, 0);
    series t;
    switch (f.f) {
    case fn::sqrt:
        for (int n = 0; n <= max_order; ++n) {
            t.c[n] = falling(0.5L, n) * std::pow(u, 0.5L - n) / factorial(n);
        }
        return t;
    case fn::sinh:
    case fn::cosh: // sinh: sinh, cosh, sinh, ...; cosh: cosh, sinh, ...
        for (int n = 0; n <= max_order; ++n) {
            bool const sinh_term = (f.f == fn::sinh) == (n % 2 == 0);
            t.c[n] = (sinh_term ? std::sinh(u) : std::cosh(u)) / factorial(n);
        }
        return t;
    case fn::tan: {
        series s;
        series c;
        for (int n = 0; n <= max_order; ++n) {
            s.c[n] = nth_derivative({fn::sin, 0, "sin"}, u, n) / factorial(n);
            c.c[n] = nth_derivative({fn::cos, 0, "cos"}, u, n) / factorial(n);
        }
        return ser_div(s, c);
    }
    case fn::tanh: {
        if (std::fabs(u) < 1) { // sinh / cosh: every term the size of the result
            return ser_div(taylor({fn::sinh, 0, "sinh"}, u), taylor({fn::cosh, 0, "cosh"}, u));
        }
        // tanh = 1 - 2 / (1 + e^(2(u + s))): no cancellation at large |u| (but it
        // cancels near 0, where the derivatives are O(u) and its terms O(1)).
        ld const e = std::exp(2 * u);
        series den;
        den.c[0] = 1 + e;
        for (int k = 1; k <= max_order; ++k) {
            den.c[k] = e * std::pow(2.0L, k) / factorial(k);
        }
        series const q = ser_div(one, den);
        t.c[0] = std::tanh(u);
        for (int k = 1; k <= max_order; ++k) {
            t.c[k] = -2 * q.c[k];
        }
        return t;
    }
    case fn::atan: return ser_integral(ser_div(one, ser_poly(1 + u * u, 2 * u, 1)), std::atan(u));
    case fn::atanh:
        return ser_integral(ser_div(one, ser_poly((1 - u) * (1 + u), -2 * u, -1)), std::atanh(u));
    case fn::asin:
        return ser_integral(ser_pow(ser_poly((1 - u) * (1 + u), -2 * u, -1), -0.5L), std::asin(u));
    case fn::acos:
        return ser_integral(ser_scale(ser_pow(ser_poly((1 - u) * (1 + u), -2 * u, -1), -0.5L), -1),
                            std::acos(u));
    case fn::asinh:
        return ser_integral(ser_pow(ser_poly(1 + u * u, 2 * u, 1), -0.5L), std::asinh(u));
    case fn::acosh:
        return ser_integral(ser_pow(ser_poly((u - 1) * (u + 1), 2 * u, 1), -0.5L), std::acosh(u));
    case fn::erf:
    case fn::erfc: {
        ld const a = (f.f == fn::erf ? 2 : -2) / std::sqrt(pi);
        return ser_integral(ser_scale(ser_exp(ser_poly(-u * u, -2 * u, -1)), a),
                            f.f == fn::erf ? std::erf(u) : std::erfc(u));
    }
    case fn::exp2:
        for (int n = 0; n <= max_order; ++n) {
            t.c[n] = std::exp2(u) * std::pow(std::log(2.0L), n) / factorial(n);
        }
        return t;
    case fn::log2:
    case fn::log10: {
        ld const ln_base = std::log(f.f == fn::log2 ? 2.0L : 10.0L);
        t.c[0] = f.f == fn::log2 ? std::log2(u) : std::log10(u);
        for (int n = 1; n <= max_order; ++n) {
            t.c[n] = nth_derivative({fn::log, 0, "log"}, u, n) / factorial(n) / ln_base;
        }
        return t;
    }
    default:
        for (int n = 0; n <= max_order; ++n) {
            t.c[n] = nth_derivative(f, u, n) / factorial(n);
        }
        return t;
    }
}

// Direction components a_k: mixed signs, and a_2 = 0, so direction 2 (where it
// exists) is untouched and its coefficients must stay exactly zero.
constexpr double comp[6] = {0.8, -0.55, 0.0, 1.3, -0.35, 0.9};

// Relative to the closed form (which has no cancellation for a linear input);
// exact where the closed form is zero.
constexpr double closed_rtol = 1e-13;
double closed_worst = 0.0;

void check_closed(char const* shape, func const& f, double u0, int index, double got, ld ref)
{
    bool ok;
    if (ref == 0) {
        ok = got == 0.0;
    } else {
        double const rel = static_cast<double>(std::fabs(static_cast<ld>(got) - ref) / std::fabs(ref));
        closed_worst = std::fmax(closed_worst, rel);
        ok = rel <= closed_rtol;
    }
    if (!ok) {
        std::fprintf(stderr, "FAIL closed form %s %s u0=%g coeff %d: got %.17g, expected %.17Lg\n",
                     shape, f.name, u0, index, got, ref);
        ++failures;
    }
}

template <int M, int N>
void closed_form(func const& f, double u0)
{
    using T = oti::otinum<M, N>;
    char shape[48];
    shape_name<T>::print(shape, sizeof shape);

    T x(u0);
    for (int k = 0; k < M; ++k) {
        d::alpha_t<M> e{};
        e[static_cast<std::size_t>(k)] = 1;
        x.set_coeff(e, comp[k]);
    }
    T const y = apply(f, x);

    series const t = taylor(f, u0);
    // Every alpha with |alpha| <= N, odometer order.
    d::alpha_t<M> alpha{};
    for (;;) {
        int n = 0;
        for (int k = 0; k < M; ++k) {
            n += alpha[static_cast<std::size_t>(k)];
        }
        if (n <= N) {
            ld ref = t.c[n] * factorial(n);
            for (int k = 0; k < M; ++k) {
                int const ak = alpha[static_cast<std::size_t>(k)];
                ref *= std::pow(static_cast<ld>(comp[k]), ak) / factorial(ak);
            }
            check_closed(shape, f, u0, d::rank<M, N>(alpha), y.coeff(alpha), ref);
        }
        int k = 0;
        while (k < M && ++alpha[static_cast<std::size_t>(k)] > N) {
            alpha[static_cast<std::size_t>(k)] = 0;
            ++k;
        }
        if (k == M) {
            break;
        }
    }
}

template <int M, int N>
void closed_form_diag(func const& f, double u0)
{
    using T = oti::diagnum<M, N>;
    char shape[48];
    shape_name<T>::print(shape, sizeof shape);

    d::array<double, M> c{};
    for (int k = 0; k < M; ++k) {
        c[static_cast<std::size_t>(k)] = comp[k];
    }
    T const y = apply(f, T::seed(u0, c));
    series const t = taylor(f, u0);
    for (int n = 0; n <= N; ++n) {
        for (int k = 0; k < M; ++k) {
            ld const ref = t.c[n] * std::pow(static_cast<ld>(comp[k]), n);
            check_closed(shape, f, u0, d::diag_tables<M, N>::index(k, n), y.coeff(k, n), ref);
        }
    }
}

struct closed_case {
    func f;
    double u0[4];
    int nu;
};

closed_case const closed_cases[] = {
    {{fn::exp, 0, "exp"}, {0.7, -2.5, 3.0}, 3},
    {{fn::log, 0, "log"}, {0.4, 2.3, 0}, 2},
    {{fn::pow, 2.5, "pow(2.5)"}, {0.6, 3.0, 0}, 2},
    {{fn::pow, -1.5, "pow(-1.5)"}, {0.6, 3.0, 0}, 2},
    {{fn::pow, 0.5, "pow(0.5)"}, {0.6, 4.0, 0}, 2},
    // Integer powers: exact polynomials, so every coefficient above the degree
    // must be exactly zero.
    {{fn::pow, 2.0, "pow(2)"}, {-1.3, 0.6, 0}, 2},
    {{fn::pow, 3.0, "pow(3)"}, {-1.3, 0.6, 0}, 2},
    {{fn::pow, 5.0, "pow(5)"}, {-1.3, 0.6, 0}, 2},
    {{fn::cbrt, 0, "cbrt"}, {-2.7, 0.8, 0}, 2},
    {{fn::sin, 0, "sin"}, {0.7, -1.9, 12.0}, 3},
    {{fn::cos, 0, "cos"}, {0.7, -1.9, 12.0}, 3},
    {{fn::recip, 0, "1/x"}, {0.6, -1.7, 0}, 2},
    {{fn::inv, 0, "inv"}, {0.6, -1.7, 0}, 2},
    // Given recurrences on 2026-12-01. Tiny arguments (1e-8) are where sinh and
    // tanh used to cancel; tanh(25), exp2(900) and acosh(1.0001) stress the
    // seeds (sech^2, the exp2 value, the companion near its zero).
    {{fn::sqrt, 0, "sqrt"}, {0.6, 4.0, 1e-8, 0}, 3},
    {{fn::tan, 0, "tan"}, {0.7, -1.4, 1e-8, 0}, 3},
    {{fn::sinh, 0, "sinh"}, {0.7, -2.5, 1e-8, 30.0}, 4},
    {{fn::cosh, 0, "cosh"}, {0.7, -2.5, 1e-8, 30.0}, 4},
    {{fn::tanh, 0, "tanh"}, {0.7, -2.5, 1e-8, 25.0}, 4},
    {{fn::atan, 0, "atan"}, {0.7, -3.0, 1e-8, 0}, 3},
    {{fn::asin, 0, "asin"}, {0.3, -0.95, 1e-8, 0}, 3},
    {{fn::acos, 0, "acos"}, {0.3, -0.95, 1e-8, 0}, 3},
    {{fn::asinh, 0, "asinh"}, {0.7, -40.0, 1e-8, 0}, 3},
    {{fn::acosh, 0, "acosh"}, {1.5, 1.0001, 40.0, 0}, 3},
    {{fn::atanh, 0, "atanh"}, {0.3, -0.95, 1e-8, 0}, 3},
    {{fn::erf, 0, "erf"}, {0.7, -1.8, 4.0, 1e-8}, 4},
    {{fn::erfc, 0, "erfc"}, {0.7, -1.8, 4.0, 0}, 3},
    {{fn::exp2, 0, "exp2"}, {0.7, -3.3, 900.0, 0}, 3},
    {{fn::log2, 0, "log2"}, {0.4, 2.3, 1e20, 0}, 3},
    {{fn::log10, 0, "log10"}, {0.4, 2.3, 1e20, 0}, 3},
};

template <int M, int N>
void closed_form_all()
{
    for (auto const& c : closed_cases) {
        for (int j = 0; j < c.nu; ++j) {
            closed_form<M, N>(c.f, c.u0[j]);
        }
    }
}

template <int M, int N>
void closed_form_all_diag()
{
    for (auto const& c : closed_cases) {
        if (otinum_only(c.f.f)) {
            continue;
        }
        for (int j = 0; j < c.nu; ++j) {
            closed_form_diag<M, N>(c.f, c.u0[j]);
        }
    }
}

// ---- part 2: against the power chain -------------------------------------------

double pseudo_random(unsigned& state)
{
    state = state * 1664525u + 1013904223u;
    return static_cast<double>(state >> 8) / static_cast<double>(1u << 24) - 0.5;
}

// Real part u0, every other coefficient random (nonlinear input).
template <class T>
T random_input(double u0, unsigned& state)
{
    using C = typename T::coeff_type;
    T x(static_cast<C>(u0));
    for (int i = 1; i < T::ncoeffs; ++i) {
        x[i] = static_cast<C>(0.4 * pseudo_random(state));
    }
    return x;
}

bool same_bits_or_both_nan(double a, double b)
{
    return a == b || (std::isnan(a) && std::isnan(b));
}

double chain_worst = 0.0;

template <class T>
void compare_to_chain(char const* shape, func const& f, double u0, T const& got, T const& ref,
                      double rtol)
{
    bool ok = same_bits_or_both_nan(got[0], ref[0]);
    for (int i = 1; i < T::ncoeffs; ++i) {
        double const a = got[i];
        double const b = ref[i];
        if (std::isnan(a) || std::isnan(b)) {
            ok = ok && std::isnan(a) && std::isnan(b);
        } else if (std::isinf(a) || std::isinf(b)) {
            ok = ok && a == b;
        } else {
            double const rel = std::abs(a - b) / (1.0 + std::abs(b));
            if (rtol < 1e-9) {
                chain_worst = std::fmax(chain_worst, rel);
            }
            ok = ok && rel <= rtol;
        }
    }
    if (!ok) {
        std::fprintf(stderr, "FAIL vs chain %s %s u0=%g\n", shape, f.name, u0);
        for (int i = 0; i < T::ncoeffs; ++i) {
            std::fprintf(stderr, "  [%d] got %.17g chain %.17g\n", i, double(got[i]),
                         double(ref[i]));
        }
        ++failures;
    }
}

template <class T>
void against_chain(double rtol)
{
    char shape[48];
    shape_name<T>::print(shape, sizeof shape);
    constexpr double inf = std::numeric_limits<double>::infinity();
    double const u0s[] = {1.3,   0.2,    4.0,  -0.7, -2.5, 0.0,
                          1e-3,  800.0, -800.0, std::nan(""), inf, -inf};
    unsigned state = 7u;
    for (double u0 : u0s) {
        T const x = random_input<T>(u0, state);
        for (auto const& f : chain_funcs) {
            T const got = apply(f, x);
            T const ref = chain(f, x);
            if (nonfinite_rule(f) && !std::isfinite(u0)) {
                // The non-finite rule, which the chain does not follow (its
                // inf * 0 terms made it order-dependent, and exp(-inf) had zero
                // derivatives).
                bool ok = same_bits_or_both_nan(got[0], ref[0]);
                for (int i = 1; i < T::ncoeffs; ++i) {
                    ok = ok && std::isnan(got[i]);
                }
                if (!ok) {
                    std::fprintf(stderr, "FAIL domain rule %s %s u0=%g\n", shape, f.name, u0);
                    ++failures;
                }
            } else {
                compare_to_chain(shape, f, u0, got, ref, rtol);
            }
        }
    }
}

// ---- part 2b: functions without a chain ------------------------------------------

double identity_worst = 0.0;

template <class T>
void check_identity(char const* shape, char const* what, double u0, T const& got, T const& ref)
{
    bool ok = true;
    for (int i = 0; i < T::ncoeffs; ++i) {
        double const rel = std::abs(got[i] - ref[i]) / (1.0 + std::abs(ref[i]));
        identity_worst = std::fmax(identity_worst, rel);
        ok = ok && rel <= 1e-12;
    }
    if (!ok) {
        std::fprintf(stderr, "FAIL identity %s %s u0=%g\n", shape, what, u0);
        ++failures;
    }
}

// Nonlinear inputs against the former compositions (independent code paths) at
// moderate arguments, where the compositions are accurate.
template <class T>
void identities()
{
    char shape[48];
    shape_name<T>::print(shape, sizeof shape);
    unsigned state = 31u;
    for (double u0 : {0.7, 1.3, -0.9, 2.2}) {
        T const x = random_input<T>(u0, state);
        T const ax = random_input<T>(std::fabs(u0), state); // positive real part
        T const y = random_input<T>(0.6, state);
        check_identity(shape, "tan = sin / cos", u0, oti::tan(x), oti::sin(x) / oti::cos(x));
        check_identity(shape, "sinh = (e^x - e^-x) / 2", u0, oti::sinh(x),
                       (oti::exp(x) - oti::exp(-x)) / 2.0);
        check_identity(shape, "cosh = (e^x + e^-x) / 2", u0, oti::cosh(x),
                       (oti::exp(x) + oti::exp(-x)) / 2.0);
        check_identity(shape, "tanh = sinh / cosh", u0, oti::tanh(x), oti::sinh(x) / oti::cosh(x));
        check_identity(shape, "sqrt = pow(x, 0.5)", u0, oti::sqrt(ax), oti::pow(ax, 0.5));
        check_identity(shape, "sqrt(x)^2 = x", u0, oti::sqrt(ax) * oti::sqrt(ax), ax);
        check_identity(shape, "log10 = log / ln 10", u0, oti::log10(ax),
                       oti::log(ax) / std::log(10.0));
        check_identity(shape, "pow(x, y) = exp(y log x)", u0, oti::pow(ax, y),
                       oti::exp(y * oti::log(ax)));
        if constexpr (is_otinum<T>::value) {
            check_identity(shape, "exp2 = exp(x ln 2)", u0, oti::exp2(x),
                           oti::exp(x * std::log(2.0)));
            check_identity(shape, "log2 = log / ln 2", u0, oti::log2(ax),
                           oti::log(ax) / std::log(2.0));
            check_identity(shape, "hypot(x, y)", u0, oti::hypot(x, y), oti::sqrt(x * x + y * y));
            check_identity(shape, "hypot(x, y, z)", u0, oti::hypot(x, y, ax),
                           oti::sqrt(x * x + y * y + ax * ax));
            check_identity(shape, "hypot(x, 0.6)", u0, oti::hypot(x, 0.6),
                           oti::sqrt(x * x + 0.36));
            check_identity(shape, "hypot(0.6, x)", u0, oti::hypot(0.6, x),
                           oti::sqrt(x * x + 0.36));
        }
    }
}

// The domain rule and the finite limits, function by function.
template <class T>
void edge_rules()
{
    char shape[48];
    shape_name<T>::print(shape, sizeof shape);
    constexpr double inf = std::numeric_limits<double>::infinity();
    double const nan = std::nan("");
    struct edge {
        func f;
        double u0;
    };
    // Scalar value, every derivative NaN.
    edge const singular[] = {
        {{fn::sqrt, 0, "sqrt"}, 0.0},     {{fn::sqrt, 0, "sqrt"}, -0.0},
        {{fn::sqrt, 0, "sqrt"}, -1.0},    {{fn::sqrt, 0, "sqrt"}, inf},
        {{fn::sqrt, 0, "sqrt"}, nan},     {{fn::tan, 0, "tan"}, inf},
        {{fn::tan, 0, "tan"}, nan},       {{fn::sinh, 0, "sinh"}, 800.0},
        {{fn::sinh, 0, "sinh"}, -800.0},  {{fn::sinh, 0, "sinh"}, -inf},
        {{fn::cosh, 0, "cosh"}, 800.0},   {{fn::cosh, 0, "cosh"}, -inf},
        {{fn::tanh, 0, "tanh"}, inf},     {{fn::tanh, 0, "tanh"}, -inf},
        {{fn::tanh, 0, "tanh"}, nan},     {{fn::atan, 0, "atan"}, inf},
        {{fn::atan, 0, "atan"}, -inf},    {{fn::asinh, 0, "asinh"}, inf},
        {{fn::asin, 0, "asin"}, 1.0},     {{fn::asin, 0, "asin"}, -1.0},
        {{fn::asin, 0, "asin"}, 1.5},     {{fn::acos, 0, "acos"}, 1.0},
        {{fn::acos, 0, "acos"}, -1.0},    {{fn::acos, 0, "acos"}, -2.0},
        {{fn::acosh, 0, "acosh"}, 1.0},   {{fn::acosh, 0, "acosh"}, 0.5},
        {{fn::acosh, 0, "acosh"}, inf},   {{fn::atanh, 0, "atanh"}, 1.0},
        {{fn::atanh, 0, "atanh"}, -1.0},  {{fn::atanh, 0, "atanh"}, 2.0},
        {{fn::erf, 0, "erf"}, inf},       {{fn::erf, 0, "erf"}, -inf},
        {{fn::erfc, 0, "erfc"}, inf},     {{fn::erfc, 0, "erfc"}, nan},
        {{fn::log10, 0, "log10"}, 0.0},   {{fn::log10, 0, "log10"}, -1.0},
        {{fn::log10, 0, "log10"}, inf},   {{fn::exp2, 0, "exp2"}, 2000.0},
        {{fn::exp2, 0, "exp2"}, inf},     {{fn::log2, 0, "log2"}, 0.0},
        {{fn::log2, 0, "log2"}, -2.0},    {{fn::log2, 0, "log2"}, inf},
        // Non-finite inputs of the functions the chain used to handle, where
        // the value is finite: zero derivatives before 2026-12-01, NaN now.
        {{fn::exp, 0, "exp"}, -inf},      {{fn::exp2, 0, "exp2"}, -inf},
        {{fn::pow, -1.5, "pow(-1.5)"}, inf}, {{fn::pow, 2.0, "pow(2)"}, -inf},
        {{fn::exp, 0, "exp"}, nan},       {{fn::sin, 0, "sin"}, inf},
    };
    // Finite limits: the derivatives underflow, so they are exactly zero.
    edge const vanishing[] = {
        {{fn::tanh, 0, "tanh"}, 800.0}, {{fn::tanh, 0, "tanh"}, -800.0},
        {{fn::erf, 0, "erf"}, 30.0},    {{fn::erf, 0, "erf"}, -30.0},
        {{fn::erfc, 0, "erfc"}, 30.0},  {{fn::erfc, 0, "erfc"}, -30.0},
        {{fn::exp2, 0, "exp2"}, -2000.0},
    };
    unsigned state = 37u;
    for (auto const& e : singular) {
        if (otinum_only(e.f.f) && !is_otinum<T>::value) {
            continue;
        }
        T const y = apply(e.f, random_input<T>(e.u0, state));
        bool ok = same_bits(y[0], scalar(e.f, e.u0));
        for (int i = 1; i < T::ncoeffs; ++i) {
            ok = ok && std::isnan(y[i]);
        }
        if (!ok) {
            std::fprintf(stderr, "FAIL singular %s %s(%g): real %.17g\n", shape, e.f.name, e.u0, y[0]);
            ++failures;
        }
    }
    for (auto const& e : vanishing) {
        if (otinum_only(e.f.f) && !is_otinum<T>::value) {
            continue;
        }
        T const y = apply(e.f, random_input<T>(e.u0, state));
        bool ok = same_bits(y[0], scalar(e.f, e.u0));
        for (int i = 1; i < T::ncoeffs; ++i) {
            ok = ok && y[i] == 0.0;
        }
        if (!ok) {
            std::fprintf(stderr, "FAIL vanishing %s %s(%g)\n", shape, e.f.name, e.u0);
            ++failures;
        }
    }
    // expm1, log1p and atan2 (no fn entry) at non-finite inputs.
    if constexpr (is_otinum<T>::value) {
        struct one {
            char const* what;
            T y;
            double value;
        };
        T const xinf = random_input<T>(inf, state);
        T const xminf = random_input<T>(-inf, state);
        T const x1 = random_input<T>(1.0, state);
        one const cases[] = {
            {"expm1(-inf)", oti::expm1(xminf), std::expm1(-inf)},
            {"log1p(inf)", oti::log1p(xinf), std::log1p(inf)},
            {"atan2(1, inf)", oti::atan2(x1, xinf), std::atan2(1.0, inf)},
            {"atan2(inf, 1)", oti::atan2(xinf, x1), std::atan2(inf, 1.0)},
            {"atan2(1, -inf scalar)", oti::atan2(x1, -inf), std::atan2(1.0, -inf)},
            {"atan2(inf scalar, 1)", oti::atan2(inf, x1), std::atan2(inf, 1.0)},
        };
        for (auto const& c : cases) {
            bool ok = same_bits(c.y[0], c.value);
            for (int i = 1; i < T::ncoeffs; ++i) {
                ok = ok && std::isnan(c.y[i]);
            }
            if (!ok) {
                std::fprintf(stderr, "FAIL non-finite %s %s\n", shape, c.what);
                ++failures;
            }
        }
    }
    // Between exp's overflow (709.78) and sinh's (710.48), sinh and cosh are
    // finite; the former (exp(x) -+ exp(-x)) / 2 overflowed there.
    for (double u0 : {710.0, -710.0}) {
        T const x = T::variable(0, u0);
        T const sh = oti::sinh(x);
        T const ch = oti::cosh(x);
        bool ok = same_bits(sh[0], std::sinh(u0)) && same_bits(ch[0], std::cosh(u0));
        for (int i = 1; i < T::ncoeffs; ++i) {
            ok = ok && std::isfinite(sh[i]) && std::isfinite(ch[i]);
        }
        if (!ok) {
            std::fprintf(stderr, "FAIL sinh/cosh near overflow %s u0=%g\n", shape, u0);
            ++failures;
        }
    }
    // pow with an otinum exponent: std::pow's real part even where log (and so
    // every derivative) is undefined; overflow is singular.
    struct pow_case {
        double x0, y0;
    };
    for (auto const& c : {pow_case{-2.0, 3.0}, pow_case{0.0, 2.5}, pow_case{10.0, 400.0}}) {
        T const y = oti::pow(random_input<T>(c.x0, state), random_input<T>(c.y0, state));
        bool ok = same_bits(y[0], std::pow(c.x0, c.y0));
        for (int i = 1; i < T::ncoeffs; ++i) {
            ok = ok && std::isnan(y[i]);
        }
        if (!ok) {
            std::fprintf(stderr, "FAIL pow(x, y) %s at (%g, %g)\n", shape, c.x0, c.y0);
            ++failures;
        }
    }
}

// hypot's derivatives against closed forms, at moderate and extreme magnitudes
// (the former sqrt(x*x + y*y) overflowed beyond about 1e154 and underflowed
// below about 1e-154).
void hypot_check()
{
    using T = oti::otinum<2, 2>;
    double worst = 0.0;
    auto rel = [&](double got, ld ref) {
        double const r = static_cast<double>(std::fabs(static_cast<ld>(got) - ref) / std::fabs(ref));
        worst = std::fmax(worst, r);
        return r <= 1e-13;
    };
    for (double scale : {1.0, 1e200, 1e-200, 1e160, 1e-160, 1e300}) {
        double const a = 3 * scale;
        double const b = 4 * scale;
        ld const A = a;
        ld const B = b;
        ld const R = std::sqrt(A * A + B * B);
        ld const R3 = R * R * R;
        T const x = T::variable(0, a);
        T const y = T::variable(1, b);
        bool ok = true;
        T const h = oti::hypot(x, y);
        ok = ok && same_bits(h.real(), std::hypot(a, b));
        ok = ok && rel(h.partial({1, 0}), A / R) && rel(h.partial({0, 1}), B / R);
        ok = ok && rel(h.partial({2, 0}), B * B / R3) && rel(h.partial({1, 1}), -A * B / R3) &&
             rel(h.partial({0, 2}), A * A / R3);
        // 3 arguments, z constant: r = 13 scale.
        double const c = 12 * scale;
        ld const Rz = std::sqrt(A * A + B * B + static_cast<ld>(c) * c);
        T const h3 = oti::hypot(x, y, T(c));
        ok = ok && same_bits(h3.real(), std::hypot(a, b, c));
        ok = ok && rel(h3.partial({1, 0}), A / Rz) && rel(h3.partial({0, 1}), B / Rz);
        // Scalar second argument, either side.
        T const hs = oti::hypot(x, b);
        T const hs2 = oti::hypot(b, x);
        ok = ok && same_bits(hs.real(), std::hypot(a, b)) && same_bits(hs2.real(), hs.real());
        ok = ok && rel(hs.partial({1, 0}), A / R) && rel(hs.partial({2, 0}), B * B / R3);
        ok = ok && rel(hs2.partial({1, 0}), A / R);
        if (!ok) {
            std::fprintf(stderr, "FAIL hypot at scale %g (worst %.3g)\n", scale, worst);
            ++failures;
        }
    }
    // The origin: value 0, derivatives NaN.
    T const h0 = oti::hypot(T::variable(0, 0.0), T::variable(1, 0.0));
    bool ok0 = h0.real() == 0.0;
    for (int i = 1; i < T::ncoeffs; ++i) {
        ok0 = ok0 && std::isnan(h0[i]);
    }
    if (!ok0) {
        std::fprintf(stderr, "FAIL hypot at the origin\n");
        ++failures;
    }
    std::printf("hypot: worst relative error %.2e (tolerance 1e-13)\n", worst);
}

// ---- part 3: exact results -------------------------------------------------------

template <class T>
void exact_results()
{
    char shape[48];
    shape_name<T>::print(shape, sizeof shape);
    func const all[] = {
        {fn::exp, 0, "exp"},     {fn::log, 0, "log"},     {fn::pow, 2.5, "pow(2.5)"},
        {fn::pow, 3.0, "pow(3)"}, {fn::cbrt, 0, "cbrt"},   {fn::sin, 0, "sin"},
        {fn::cos, 0, "cos"},     {fn::recip, 0, "1/x"},   {fn::inv, 0, "inv"},
        {fn::sqrt, 0, "sqrt"},   {fn::tan, 0, "tan"},     {fn::sinh, 0, "sinh"},
        {fn::cosh, 0, "cosh"},   {fn::tanh, 0, "tanh"},   {fn::atan, 0, "atan"},
        {fn::asin, 0, "asin"},   {fn::acos, 0, "acos"},   {fn::asinh, 0, "asinh"},
        {fn::acosh, 0, "acosh"}, {fn::atanh, 0, "atanh"}, {fn::erf, 0, "erf"},
        {fn::erfc, 0, "erfc"},   {fn::exp2, 0, "exp2"},   {fn::log2, 0, "log2"},
        {fn::log10, 0, "log10"}};

    // A constant has exactly zero derivatives, through every function.
    for (double u0 : {1.3, -0.7, 0.4}) {
        for (auto const& f : all) {
            if (otinum_only(f.f) && !is_otinum<T>::value) {
                continue;
            }
            T const y = apply(f, T(u0));
            if (!std::isfinite(y[0])) {
                continue; // off the domain (log(-0.7)): the singular contract, checked in part 2
            }
            for (int i = 1; i < T::ncoeffs; ++i) {
                if (y[i] != 0.0) {
                    std::fprintf(stderr, "FAIL constant %s %s u0=%g coeff %d = %.17g\n", shape,
                                 f.name, u0, i, y[i]);
                    ++failures;
                }
            }
        }
    }

    // pow(x, 0) is exactly 1 (even at 0, inf and NaN), pow(x, 1) exactly x.
    unsigned state = 19u;
    for (double u0 : {1.3, 0.0, -2.0, std::numeric_limits<double>::infinity(), std::nan("")}) {
        T const x = random_input<T>(u0, state);
        T const p0 = oti::pow(x, 0.0);
        bool ok = p0[0] == 1.0;
        for (int i = 1; i < T::ncoeffs; ++i) {
            ok = ok && p0[i] == 0.0;
        }
        if (std::isfinite(u0)) {
            T const p1 = oti::pow(x, 1.0);
            for (int i = 0; i < T::ncoeffs; ++i) {
                ok = ok && p1[i] == x[i];
            }
        }
        if (!ok) {
            std::fprintf(stderr, "FAIL pow(x, 0) or pow(x, 1) %s u0=%g\n", shape, u0);
            ++failures;
        }
    }

    // Real parts equal the scalar computation bit for bit.
    std::mt19937_64 gen(5);
    std::uniform_real_distribution<double> mag(-3.0, 3.0);
    int mismatches = 0;
    for (int trial = 0; trial < 2000; ++trial) {
        double const pos = std::pow(10.0, mag(gen)); // [1e-3, 1e3]
        double const any = trial % 2 ? pos : -pos;
        T const xp = random_input<T>(pos, state);
        T const xa = random_input<T>(any, state);
        mismatches += oti::exp(xa).real() != std::exp(any);
        mismatches += oti::log(xp).real() != std::log(pos);
        mismatches += oti::pow(xp, 2.5).real() != std::pow(pos, 2.5);
        mismatches += oti::pow(xp, -1.5).real() != std::pow(pos, -1.5);
        mismatches += oti::pow(xa, 3.0).real() != std::pow(any, 3.0);
        mismatches += oti::cbrt(xa).real() != std::cbrt(any);
        mismatches += oti::sin(xa).real() != std::sin(any);
        mismatches += oti::cos(xa).real() != std::cos(any);
        T const yb = random_input<T>(std::pow(10.0, mag(gen)) * (trial % 3 ? 1 : -1), state);
        mismatches += (xa / yb).real() != any / yb.real();
        // The functions given recurrences on 2026-12-01 (signed zeros included).
        double const unit = std::tanh(any);   // (-1, 1)
        double const above1 = 1.0 + pos;      // acosh's domain
        T const xu = random_input<T>(unit, state);
        T const xb = random_input<T>(above1, state);
        mismatches += !same_bits(oti::sqrt(xp).real(), std::sqrt(pos));
        mismatches += !same_bits(oti::tan(xa).real(), std::tan(any));
        mismatches += !same_bits(oti::sinh(xa).real(), std::sinh(any));
        mismatches += !same_bits(oti::cosh(xa).real(), std::cosh(any));
        mismatches += !same_bits(oti::tanh(xa).real(), std::tanh(any));
        mismatches += !same_bits(oti::atan(xa).real(), std::atan(any));
        mismatches += !same_bits(oti::asin(xu).real(), std::asin(unit));
        mismatches += !same_bits(oti::acos(xu).real(), std::acos(unit));
        mismatches += !same_bits(oti::asinh(xa).real(), std::asinh(any));
        mismatches += !same_bits(oti::acosh(xb).real(), std::acosh(above1));
        mismatches += !same_bits(oti::atanh(xu).real(), std::atanh(unit));
        mismatches += !same_bits(oti::erf(xa).real(), std::erf(any));
        mismatches += !same_bits(oti::erfc(xa).real(), std::erfc(any));
        mismatches += !same_bits(oti::log10(xp).real(), std::log10(pos));
        // pow with an otinum exponent, exponents up to +-60 (results up to the
        // edges of the range, where exp(y log x) was off by up to 880 ulp).
        double const ey = 120.0 * (std::pow(10.0, mag(gen) / 3.0) / 10.0 - 0.5);
        T const ty = random_input<T>(ey, state);
        mismatches += !same_bits(oti::pow(xp, ty).real(), std::pow(pos, ey));
        if constexpr (is_otinum<T>::value) {
            mismatches += !same_bits(oti::exp2(xa).real(), std::exp2(any));
            mismatches += !same_bits(oti::log2(xp).real(), std::log2(pos));
            mismatches += !same_bits(oti::hypot(xa, yb).real(), std::hypot(any, yb.real()));
            // Extreme magnitudes, where squaring would overflow or underflow.
            double const huge = any * 1e250;
            double const tiny = any * 1e-250;
            mismatches += !same_bits(oti::hypot(random_input<T>(huge, state), yb * 1e250).real(),
                                     std::hypot(huge, yb.real() * 1e250));
            mismatches += !same_bits(oti::hypot(random_input<T>(tiny, state), yb * 1e-250).real(),
                                     std::hypot(tiny, yb.real() * 1e-250));
        }
    }
    if (mismatches) {
        std::fprintf(stderr, "FAIL real parts %s: %d differ from the scalar computation\n", shape,
                     mismatches);
        ++failures;
    }
}

// ---- part 4: division -----------------------------------------------------------

template <class T>
void division_identities()
{
    char shape[48];
    shape_name<T>::print(shape, sizeof shape);
    unsigned state = 23u;
    double worst = 0.0;
    for (int trial = 0; trial < 50; ++trial) {
        T const a = random_input<T>(4.0 * pseudo_random(state), state);
        T const b = random_input<T>((trial % 2 ? 1.0 : -1.0) * (0.5 + 2.0 * (pseudo_random(state) + 0.5)), state);
        T const q = a / b;
        T const back = b * q;
        for (int i = 0; i < T::ncoeffs; ++i) {
            worst = std::fmax(worst, std::abs(back[i] - a[i]) / (1.0 + std::abs(a[i])));
        }
        if constexpr (is_otinum<T>::value) {
            T const via_inv = a * oti::inv(b); // separate solver
            for (int i = 0; i < T::ncoeffs; ++i) {
                worst = std::fmax(worst, std::abs(q[i] - via_inv[i]) / (1.0 + std::abs(via_inv[i])));
            }
        }
    }
    if (!(worst <= 1e-12)) {
        std::fprintf(stderr, "FAIL division identities %s: worst %.3g\n", shape, worst);
        ++failures;
    }

    // Singular divisor: the scalar quotient, NaN derivatives.
    for (double b0 : {0.0, -0.0, std::nan("")}) {
        T const a = random_input<T>(1.5, state);
        T const b = random_input<T>(b0, state);
        T const q = a / b;
        bool ok = same_bits_or_both_nan(q[0], 1.5 / b0);
        for (int i = 1; i < T::ncoeffs; ++i) {
            ok = ok && std::isnan(q[i]);
        }
        if (!ok) {
            std::fprintf(stderr, "FAIL singular divisor %s b0=%g\n", shape, b0);
            ++failures;
        }
    }
}

// otinum<M, 0> is a plain double: its quotient must match a / b bit for bit
// (master's inv-then-multiply did not, in about a quarter of cases).
template <class T>
void division_real_part_bits()
{
    std::mt19937_64 gen(1);
    std::uniform_real_distribution<double> u(0.1, 10.0);
    int mismatches = 0;
    for (int i = 0; i < 20000; ++i) {
        double const a = u(gen);
        double const b = (i % 2 ? 1.0 : -1.0) * u(gen);
        mismatches += (T(a) / T(b)).real() != a / b;
    }
    if (mismatches) {
        char shape[48];
        shape_name<T>::print(shape, sizeof shape);
        std::fprintf(stderr, "FAIL %s: real part of a / b differs from double a / b in %d of 20000\n",
                     shape, mismatches);
        ++failures;
    }
}

// Every real part equals its <cmath> call bit for bit, over 20000 random inputs
// per function; exact_results() checks only a handful of points. The one
// exception is sin and cos, which compute both sin(u0) and cos(u0): GCC (and
// Clang without math errno) merge the pair into one sincos call, as they would
// in double code that computes both, and glibc's sincos differs from sin and
// cos by 1 ulp on about 0.06% of inputs, equally accurate (both within 0.52
// ulp). So sin and cos must be within 1 ulp of the standalone call (decided
// 2026-12-04, not worth an asm barrier). The reference reads u through a
// volatile so the compiler can't merge it into the OTI call's sincos.
bool within_one_ulp(double got, double ref)
{
    return same_bits(got, ref) || got == std::nextafter(ref, HUGE_VAL) ||
           got == std::nextafter(ref, -HUGE_VAL);
}

template <class T>
void real_part_bits_dense()
{
    char shape[48];
    shape_name<T>::print(shape, sizeof shape);
    struct ranged {
        func f;
        double lo, hi;
    };
    ranged const all[] = {
        {{fn::exp, 0, "exp"}, -20, 20},      {{fn::log, 0, "log"}, 1e-3, 1e3},
        {{fn::pow, 2.5, "pow(2.5)"}, 1e-2, 1e2}, {{fn::cbrt, 0, "cbrt"}, -1e2, 1e2},
        {{fn::sin, 0, "sin"}, -10, 10},      {{fn::cos, 0, "cos"}, -10, 10},
        {{fn::recip, 0, "1/x"}, 0.1, 10},    {{fn::sqrt, 0, "sqrt"}, 1e-3, 1e2},
        {{fn::tan, 0, "tan"}, -1.5, 1.5},    {{fn::sinh, 0, "sinh"}, -10, 10},
        {{fn::cosh, 0, "cosh"}, -10, 10},    {{fn::tanh, 0, "tanh"}, -5, 5},
        {{fn::atan, 0, "atan"}, -10, 10},    {{fn::asin, 0, "asin"}, -0.999, 0.999},
        {{fn::acos, 0, "acos"}, -0.999, 0.999}, {{fn::asinh, 0, "asinh"}, -10, 10},
        {{fn::acosh, 0, "acosh"}, 1.001, 100}, {{fn::atanh, 0, "atanh"}, -0.999, 0.999},
        {{fn::erf, 0, "erf"}, -4, 4},        {{fn::erfc, 0, "erfc"}, -4, 6},
        {{fn::exp2, 0, "exp2"}, -30, 30},    {{fn::log2, 0, "log2"}, 1e-3, 1e3},
        {{fn::log10, 0, "log10"}, 1e-3, 1e3}};
    std::mt19937_64 gen(2026);
    unsigned state = 41u;
    for (auto const& r : all) {
        if (otinum_only(r.f.f) && !is_otinum<T>::value) {
            continue;
        }
        std::uniform_real_distribution<double> u(r.lo, r.hi);
        bool const sincos_pair = r.f.f == fn::sin || r.f.f == fn::cos;
        int mismatches = 0;
        double first = 0.0;
        for (int i = 0; i < 20000; ++i) {
            double const u0 = u(gen);
            volatile double opaque = u0;
            double const ref = scalar(r.f, opaque);
            double const got = apply(r.f, random_input<T>(u0, state))[0];
            if (!(sincos_pair ? within_one_ulp(got, ref) : same_bits(got, ref))) {
                first = mismatches++ ? first : u0;
            }
        }
        if (mismatches) {
            std::fprintf(stderr, "FAIL %s %s: real part differs from <cmath>%s in %d of 20000 (first at %a)\n",
                         shape, r.f.name, sincos_pair ? " by more than 1 ulp" : "", mismatches, first);
            ++failures;
        }
    }
}

} // namespace

int main()
{
    // 1. Closed form, up to order 8.
    closed_form_all<1, 1>();
    closed_form_all<1, 8>();
    closed_form_all<2, 2>();
    closed_form_all<2, 6>();
    closed_form_all<3, 3>();
    closed_form_all<3, 4>();
    closed_form_all<4, 0>();
    closed_form_all<5, 2>();
    closed_form_all_diag<2, 6>();
    closed_form_all_diag<3, 4>();
    closed_form_all_diag<6, 2>();

    // 2. Against the power chain, edge cases included.
    constexpr double rtol = 1e-13;
    against_chain<oti::otinum<1, 1>>(rtol);
    against_chain<oti::otinum<1, 8>>(rtol);
    against_chain<oti::otinum<2, 2>>(rtol);
    against_chain<oti::otinum<2, 6>>(rtol);
    against_chain<oti::otinum<3, 3>>(rtol);
    against_chain<oti::otinum<3, 4>>(rtol);
    against_chain<oti::otinum<4, 0>>(rtol);
    against_chain<oti::otinum<5, 2>>(rtol);
    against_chain<oti::diagnum<2, 6>>(rtol);
    against_chain<oti::diagnum<3, 4>>(rtol);
    against_chain<oti::diagnum<6, 2>>(rtol);
    against_chain<oti::otinum<2, 4, float>>(1e-5);

    identities<oti::otinum<1, 8>>();
    identities<oti::otinum<2, 6>>();
    identities<oti::otinum<3, 4>>();
    identities<oti::otinum<5, 2>>();
    identities<oti::diagnum<3, 4>>();
    identities<oti::diagnum<6, 2>>();
    edge_rules<oti::otinum<1, 1>>();
    edge_rules<oti::otinum<3, 4>>();
    edge_rules<oti::diagnum<3, 4>>();
    hypot_check();

    // 3. Exact results.
    exact_results<oti::otinum<2, 0>>();
    exact_results<oti::otinum<2, 6>>();
    exact_results<oti::otinum<3, 4>>();
    exact_results<oti::diagnum<3, 4>>();
    real_part_bits_dense<oti::otinum<2, 2>>();
    real_part_bits_dense<oti::diagnum<3, 4>>();

    // 4. Division.
    division_identities<oti::otinum<1, 8>>();
    division_identities<oti::otinum<2, 6>>();
    division_identities<oti::otinum<3, 4>>();
    division_identities<oti::otinum<5, 2>>();
    division_identities<oti::diagnum<3, 4>>();
    division_identities<oti::diagnum<6, 2>>();
    division_real_part_bits<oti::otinum<2, 0>>();
    division_real_part_bits<oti::otinum<2, 2>>();
    division_real_part_bits<oti::diagnum<3, 2>>();

    std::printf("closed form: worst relative error %.2e (tolerance %.0e)\n", closed_worst,
                closed_rtol);
    std::printf("vs chain: worst relative difference %.2e (tolerance %.0e)\n", chain_worst, rtol);
    std::printf("identities: worst relative difference %.2e (tolerance 1e-12)\n", identity_worst);
    if (failures) {
        std::printf("test_recurrences: %d FAILURES\n", failures);
        return 1;
    }
    std::printf("test_recurrences: all checks passed\n");
    return 0;
}
