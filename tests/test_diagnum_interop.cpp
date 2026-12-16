// Tests for the standard-library interoperability of oti::diagnum: streaming,
// std::numeric_limits and the <cmath> overloads that otinum/interop.hpp gives
// otinum (rounding, predicates, fmin/fmax, copysign, hypot, fmod, remainder,
// exp2, log2, expm1, log1p).
//
// The reference is the full otinum<M, N>, whose interop layer test_interop.cpp
// checks against analytic forms and finite differences. For inputs whose mixed
// coefficients are zero, every coefficient a diagnum stores must equal the
// matching pure coefficient of the full computation. Real parts are also
// compared with the scalar <cmath> call.

#include "test_utils.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>

#include "otinum/diagnum.hpp"

namespace {

bool close(double actual, double expected, double rtol)
{
    if (std::isnan(expected)) {
        return std::isnan(actual);
    }
    if (std::isinf(expected)) {
        return actual == expected;
    }
    return std::abs(actual - expected) <= rtol * (1.0 + std::abs(expected));
}

void expect_close(double actual, double expected, double rtol, char const* what, int k = -1,
                  int n = -1)
{
    if (!close(actual, expected, rtol)) {
        std::fprintf(stderr, "FAIL %s (direction %d, order %d): got %.17g, expected %.17g\n",
                     what, k, n, actual, expected);
        std::abort();
    }
}

void expect_true(bool condition, char const* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL %s\n", what);
        std::abort();
    }
}

// Deterministic coefficients in [-0.5, 0.5), damped by order.
double pseudo_random(unsigned& state)
{
    state = state * 1664525u + 1013904223u;
    return static_cast<double>(state >> 8) / static_cast<double>(1u << 24) - 0.5;
}

template <int M, int N, class Coeff = double>
struct twin {
    oti::diagnum<M, N, Coeff> d;
    oti::otinum<M, N, Coeff> f;
};

// The same input in both algebras: a real part plus arbitrary pure coefficients,
// with every mixed coefficient zero.
template <int M, int N, class Coeff = double>
twin<M, N, Coeff> make_input(double real, unsigned seed)
{
    twin<M, N, Coeff> out{oti::diagnum<M, N, Coeff>(static_cast<Coeff>(real)),
                          oti::otinum<M, N, Coeff>(static_cast<Coeff>(real))};
    for (int k = 0; k < M; ++k) {
        for (int n = 1; n <= N; ++n) {
            Coeff const c = static_cast<Coeff>(pseudo_random(seed) / n);
            out.d.set_coeff(k, n, c);
            oti::detail::alpha_t<M> alpha{};
            alpha[static_cast<std::size_t>(k)] = n;
            out.f.set_coeff(alpha, c);
        }
    }
    return out;
}

template <int M, int N, class Coeff>
void expect_matches(oti::diagnum<M, N, Coeff> const& d, oti::otinum<M, N, Coeff> const& f,
                    double rtol, char const* what)
{
    expect_close(d.real(), f.real(), rtol, what, -1, 0);
    for (int k = 0; k < M; ++k) {
        for (int n = 1; n <= N; ++n) {
            oti::detail::alpha_t<M> alpha{};
            alpha[static_cast<std::size_t>(k)] = n;
            expect_close(d.coeff(k, n), f.coeff(alpha), rtol, what, k, n);
        }
    }
}

#define CHECK_SAME(expr_d, expr_f, what) expect_matches((expr_d), (expr_f), rtol, what)

template <int M, int N, class Coeff = double>
void check_against_full(double rtol)
{
    auto const x = make_input<M, N, Coeff>(1.3, 11u);
    auto const y = make_input<M, N, Coeff>(0.7, 23u);
    auto const z = make_input<M, N, Coeff>(-0.4, 37u);
    auto const g = make_input<M, N, Coeff>(-2.2, 67u);   // negative
    auto const s = make_input<M, N, Coeff>(0.02, 71u);   // near zero, for expm1 / log1p
    auto const b = make_input<M, N, Coeff>(7.3, 83u);    // several multiples of y

    // Rounding: constants with the rounded real part.
    CHECK_SAME(oti::floor(b.d), oti::floor(b.f), "floor");
    CHECK_SAME(oti::ceil(b.d), oti::ceil(b.f), "ceil");
    CHECK_SAME(oti::trunc(g.d), oti::trunc(g.f), "trunc");
    CHECK_SAME(oti::round(g.d), oti::round(g.f), "round");
    CHECK_SAME(oti::nearbyint(b.d), oti::nearbyint(b.f), "nearbyint");
    CHECK_SAME(oti::rint(b.d), oti::rint(b.f), "rint");
    CHECK_SAME(oti::fabs(g.d), oti::fabs(g.f), "fabs");

    // Selection and sign.
    CHECK_SAME(oti::fmax(x.d, y.d), oti::fmax(x.f, y.f), "fmax");
    CHECK_SAME(oti::fmin(x.d, y.d), oti::fmin(x.f, y.f), "fmin");
    CHECK_SAME(oti::fmax(x.d, 2.0), oti::fmax(x.f, 2.0), "fmax scalar");
    CHECK_SAME(oti::fmax(2.0, x.d), oti::fmax(2.0, x.f), "scalar fmax");
    CHECK_SAME(oti::fmin(x.d, 2.0), oti::fmin(x.f, 2.0), "fmin scalar");
    CHECK_SAME(oti::fmin(0.5, x.d), oti::fmin(0.5, x.f), "scalar fmin");
    CHECK_SAME(oti::copysign(x.d, g.d), oti::copysign(x.f, g.f), "copysign");
    CHECK_SAME(oti::copysign(g.d, x.d), oti::copysign(g.f, x.f), "copysign positive");
    CHECK_SAME(oti::copysign(x.d, -1.0), oti::copysign(x.f, -1.0), "copysign scalar");

    // hypot, every overload.
    CHECK_SAME(oti::hypot(x.d, z.d), oti::hypot(x.f, z.f), "hypot");
    CHECK_SAME(oti::hypot(x.d, y.d, z.d), oti::hypot(x.f, y.f, z.f), "hypot 3");
    CHECK_SAME(oti::hypot(x.d, 2.5), oti::hypot(x.f, 2.5), "hypot scalar");
    CHECK_SAME(oti::hypot(2.5, z.d), oti::hypot(2.5, z.f), "scalar hypot");

    // fmod / remainder.
    CHECK_SAME(oti::fmod(b.d, y.d), oti::fmod(b.f, y.f), "fmod");
    CHECK_SAME(oti::fmod(b.d, 2.0), oti::fmod(b.f, 2.0), "fmod scalar");
    CHECK_SAME(oti::fmod(9.0, y.d), oti::fmod(9.0, y.f), "scalar fmod");
    CHECK_SAME(oti::remainder(b.d, y.d), oti::remainder(b.f, y.f), "remainder");
    CHECK_SAME(oti::remainder(b.d, 2.0), oti::remainder(b.f, 2.0), "remainder scalar");
    CHECK_SAME(oti::remainder(9.0, y.d), oti::remainder(9.0, y.f), "scalar remainder");

    // Base-2 and near-zero exponentials and logarithms.
    CHECK_SAME(oti::exp2(x.d), oti::exp2(x.f), "exp2");
    CHECK_SAME(oti::log2(x.d), oti::log2(x.f), "log2");
    CHECK_SAME(oti::expm1(s.d), oti::expm1(s.f), "expm1");
    CHECK_SAME(oti::log1p(s.d), oti::log1p(s.f), "log1p");
    CHECK_SAME(oti::expm1(z.d), oti::expm1(z.f), "expm1 negative");
    CHECK_SAME(oti::log1p(x.d), oti::log1p(x.f), "log1p large");

    // Singular points: NaN derivatives, the scalar's real part.
    auto const origin = make_input<M, N, Coeff>(0.0, 91u);
    CHECK_SAME(oti::hypot(origin.d, origin.d), oti::hypot(origin.f, origin.f), "hypot at the origin");
    CHECK_SAME(oti::log2(g.d), oti::log2(g.f), "log2 of a negative");
}

// Real parts are the dedicated scalar calls, bit for bit.
void test_real_parts()
{
    using D = oti::diagnum<3, 3>;
    double const pts[] = {0.37, 1.0e-9, 2.5, 17.25, 300.0};
    for (double a : pts) {
        D x = D::variable(0, a);
        D y = D::variable(1, 0.5 * a + 0.1);
        expect_true(oti::exp2(x).real() == std::exp2(a), "exp2 real part");
        expect_true(oti::log2(x).real() == std::log2(a), "log2 real part");
        expect_true(oti::expm1(x).real() == std::expm1(a), "expm1 real part");
        expect_true(oti::log1p(x).real() == std::log1p(a), "log1p real part");
        expect_true(oti::hypot(x, y).real() == std::hypot(a, 0.5 * a + 0.1), "hypot real part");
    }
    // hypot at magnitudes where x*x overflows or underflows.
    D big = D::variable(0, 1.0e200);
    D tiny = D::variable(1, 1.0e-200);
    expect_true(oti::hypot(big, big).real() == std::hypot(1.0e200, 1.0e200), "hypot large");
    expect_true(oti::hypot(tiny, tiny).real() == std::hypot(1.0e-200, 1.0e-200), "hypot small");
    // hypot(x, x) = sqrt(2) |x|: the derivative is sqrt(2) at any magnitude.
    expect_close(oti::hypot(big, big).deriv(0, 1), std::sqrt(2.0), 1e-14, "hypot large derivative");
    expect_close(oti::hypot(tiny, tiny).deriv(1, 1), std::sqrt(2.0), 1e-14, "hypot small derivative");
}

void test_numeric_limits()
{
    using T = oti::diagnum<3, 2>;
    using L = std::numeric_limits<T>;
    using D = std::numeric_limits<double>;

    static_assert(L::is_specialized, "diagnum numeric_limits must be specialized");
    static_assert(!L::is_iec559, "a diagnum is not a bit-exact IEEE float");
    static_assert(L::digits == D::digits, "digits must forward from the scalar");
    static_assert(std::numeric_limits<oti::diagnum<2, 2, float>>::digits == std::numeric_limits<float>::digits,
                  "float coefficients forward float's limits");

    expect_true(L::max().real() == D::max(), "max");
    expect_true(L::lowest().real() == D::lowest(), "lowest");
    expect_true(L::min().real() == D::min(), "min");
    expect_true(L::epsilon().real() == D::epsilon(), "epsilon");
    expect_true(std::isinf(L::infinity().real()), "infinity");
    expect_true(std::isnan(L::quiet_NaN().real()), "quiet_NaN");
    for (int i = 1; i < T::ncoeffs; ++i) {
        expect_true(L::max()[i] == 0.0 && L::epsilon()[i] == 0.0, "lifted constants carry no derivatives");
    }
}

void test_streaming()
{
    using T = oti::diagnum<2, 2>;
    T x = T::seed(1.5, {2.0, -1.0});
    x.set_coeff(1, 2, 0.25);

    // operator<< prints only the real part, as streaming the double does.
    std::ostringstream got;
    std::ostringstream want;
    got << std::setprecision(12) << x;
    want << std::setprecision(12) << 1.5;
    expect_true(got.str() == want.str(), "operator<< prints the real part");

    // print_coeffs lists the coefficients in flat order: order 1 of each
    // direction, then order 2.
    std::ostringstream full;
    oti::print_coeffs(full, x);
    expect_true(full.str() == "1.5 | [2, -1, 0, 0.25]", "print_coeffs");
}

void test_predicates()
{
    using T = oti::diagnum<2, 1>;
    double const nan = std::numeric_limits<double>::quiet_NaN();
    double const inf = std::numeric_limits<double>::infinity();

    expect_true(oti::signbit(T(-3.0)) && !oti::signbit(T(3.0)), "signbit");
    expect_true(oti::isnan(T(nan)) && !oti::isnan(T(1.0)), "isnan");
    expect_true(oti::isinf(T(inf)) && !oti::isinf(T(1.0)) && !oti::isinf(T(nan)), "isinf");
    expect_true(oti::isfinite(T(1.0)) && !oti::isfinite(T(inf)) && !oti::isfinite(T(nan)), "isfinite");

    // fmax / fmin ignore a NaN operand and return the other whole.
    T x = T::variable(0, 2.0);
    expect_true(oti::fmax(T(nan), x).deriv(0, 1) == 1.0, "fmax ignores NaN");
    expect_true(oti::fmin(x, T(nan)).deriv(0, 1) == 1.0, "fmin ignores NaN");
}

// The functions are found by argument-dependent lookup, as in scalar code that
// calls unqualified floor(x) or hypot(x, y) after including <cmath>.
template <class T>
T scalar_shaped(T const& x, T const& y)
{
    using std::exp2;
    using std::floor;
    using std::fmax;
    using std::hypot;
    using std::log1p;
    return hypot(x, y) + exp2(x) + log1p(y) + fmax(x, y) - floor(x);
}

void test_scalar_shaped_code()
{
    using D = oti::diagnum<2, 2>;
    double const a = 1.25, b = 0.5;
    D const f = scalar_shaped(D::variable(0, a), D::variable(1, b));
    expect_close(f.real(), scalar_shaped(a, b), 1e-15, "scalar-shaped code, value");
    // d/dx: x / hypot + exp2(x) ln 2 + 1 (fmax selects x); d/dy: y / hypot + 1 / (1 + y).
    double const r = std::hypot(a, b);
    expect_close(f.deriv(0, 1), a / r + std::exp2(a) * std::log(2.0) + 1.0, 1e-14, "scalar-shaped code, d/dx");
    expect_close(f.deriv(1, 1), b / r + 1.0 / (1.0 + b), 1e-14, "scalar-shaped code, d/dy");
}

} // namespace

int main()
{
    check_against_full<1, 1>(1e-13);
    check_against_full<2, 2>(1e-12);
    check_against_full<3, 4>(1e-11);
    check_against_full<6, 2>(1e-12);
    check_against_full<2, 0>(1e-13);
    check_against_full<3, 2, float>(2e-5);

    test_real_parts();
    test_numeric_limits();
    test_streaming();
    test_predicates();
    test_scalar_shaped_code();

    std::puts("test_diagnum_interop: all checks passed");
    return 0;
}
