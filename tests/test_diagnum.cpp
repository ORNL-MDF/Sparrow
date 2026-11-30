// Tests for the experimental diagonal OTI type oti::diagnum.
//
// The reference is the full otinum<M, N>: diagonal truncation is a ring
// homomorphism, so for inputs whose mixed coefficients are zero, every
// coefficient diagnum stores must equal the matching *pure* coefficient of the
// full computation (to round-off). Direction seeding is checked against one
// otinum<1, N> run per direction.

#include "test_utils.hpp"

#include <cstdio>
#include <cstdlib>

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

// Deterministic coefficients in [-0.5, 0.5), damped by order so high powers stay tame.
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

// The same input in both algebras: a real part plus arbitrary pure coefficients
// (as appear mid-computation), with every mixed coefficient zero.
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
            expect_close(d.deriv(k, n), f.partial(alpha), rtol, what, k, n);
        }
    }
}

// Apply the same expression to both halves of every twin and compare.
#define CHECK_SAME(expr_d, expr_f, what) expect_matches((expr_d), (expr_f), rtol, what)

template <int M, int N, class Coeff = double>
void check_against_full(double rtol)
{
    auto const x = make_input<M, N, Coeff>(1.3, 11u);
    auto const y = make_input<M, N, Coeff>(0.7, 23u);
    auto const z = make_input<M, N, Coeff>(-0.4, 37u);
    auto const u = make_input<M, N, Coeff>(0.3, 41u);   // inside (-1, 1)
    auto const w = make_input<M, N, Coeff>(1.7, 53u);   // > 1
    auto const g = make_input<M, N, Coeff>(-2.2, 67u);  // negative

    // Linear arithmetic and scalar mixing.
    CHECK_SAME(x.d + y.d, x.f + y.f, "add");
    CHECK_SAME(x.d - y.d, x.f - y.f, "sub");
    CHECK_SAME(-z.d, -z.f, "negate");
    CHECK_SAME(x.d + 2.5, x.f + 2.5, "add scalar");
    CHECK_SAME(2.5 + x.d, 2.5 + x.f, "scalar add");
    CHECK_SAME(x.d - 2.5, x.f - 2.5, "sub scalar");
    CHECK_SAME(2.5 - x.d, 2.5 - x.f, "scalar sub");
    CHECK_SAME(x.d * 3.0, x.f * 3.0, "mul scalar");
    CHECK_SAME(3.0 * x.d, 3.0 * x.f, "scalar mul");
    CHECK_SAME(x.d / 3.0, x.f / 3.0, "div scalar");
    CHECK_SAME(3.0 / x.d, 3.0 / x.f, "scalar div");

    // Products and quotients.
    CHECK_SAME(x.d * y.d, x.f * y.f, "mul");
    CHECK_SAME(x.d * y.d * z.d, x.f * y.f * z.f, "mul3");
    CHECK_SAME(x.d / y.d, x.f / y.f, "div");
    CHECK_SAME(inv(z.d), inv(z.f), "inv");
    CHECK_SAME((x.d * y.d) / (z.d - x.d), (x.f * y.f) / (z.f - x.f), "mixed quotient");

    {
        auto d = x.d;
        auto f = x.f;
        d += y.d;  f += y.f;
        d *= z.d;  f *= z.f;
        d -= u.d;  f -= u.f;
        d /= w.d;  f /= w.f;
        d += 1.5;  f += 1.5;
        d *= -2.0; f *= -2.0;
        d -= 0.5;  f -= 0.5;
        d /= 4.0;  f /= 4.0;
        CHECK_SAME(d, f, "compound assignment");
    }

    // The functions.hpp surface.
    CHECK_SAME(exp(z.d), exp(z.f), "exp");
    CHECK_SAME(log(x.d), log(x.f), "log");
    CHECK_SAME(log10(x.d), log10(x.f), "log10");
    CHECK_SAME(log_base(x.d, 3.0), log_base(x.f, 3.0), "log_base");
    CHECK_SAME(pow(x.d, 2.5), pow(x.f, 2.5), "pow scalar");
    CHECK_SAME(pow(x.d, -1.5), pow(x.f, -1.5), "pow negative scalar");
    CHECK_SAME(pow(x.d, 3), pow(x.f, 3), "pow integer");
    CHECK_SAME(pow(x.d, y.d), pow(x.f, y.f), "pow oti");
    CHECK_SAME(sqrt(x.d), sqrt(x.f), "sqrt");
    CHECK_SAME(cbrt(g.d), cbrt(g.f), "cbrt negative");
    CHECK_SAME(sin(x.d), sin(x.f), "sin");
    CHECK_SAME(cos(x.d), cos(x.f), "cos");
    CHECK_SAME(tan(z.d), tan(z.f), "tan");
    CHECK_SAME(sinh(z.d), sinh(z.f), "sinh");
    CHECK_SAME(cosh(z.d), cosh(z.f), "cosh");
    CHECK_SAME(tanh(z.d), tanh(z.f), "tanh");
    CHECK_SAME(atan(x.d), atan(x.f), "atan");
    CHECK_SAME(asin(u.d), asin(u.f), "asin");
    CHECK_SAME(acos(u.d), acos(u.f), "acos");
    CHECK_SAME(asinh(z.d), asinh(z.f), "asinh");
    CHECK_SAME(acosh(w.d), acosh(w.f), "acosh");
    CHECK_SAME(atanh(u.d), atanh(u.f), "atanh");
    CHECK_SAME(erf(z.d), erf(z.f), "erf");
    CHECK_SAME(erfc(z.d), erfc(z.f), "erfc");
    CHECK_SAME(atan2(y.d, g.d), atan2(y.f, g.f), "atan2");
    CHECK_SAME(atan2(y.d, -2.0), atan2(y.f, -2.0), "atan2 scalar x");
    CHECK_SAME(atan2(-1.0, x.d), atan2(-1.0, x.f), "atan2 scalar y");
    CHECK_SAME(abs(x.d), abs(x.f), "abs positive");
    CHECK_SAME(abs(g.d), abs(g.f), "abs negative");

    // A composite kernel.
    CHECK_SAME(exp(x.d * y.d) / (1.0 + sin(z.d) * sin(z.d)) + pow(x.d, 2.5) * log(y.d + 1.0),
               exp(x.f * y.f) / (1.0 + sin(z.f) * sin(z.f)) + pow(x.f, 2.5) * log(y.f + 1.0),
               "composite");
}

#undef CHECK_SAME

// Arbitrary directions: diagnum<K, N> with K seeded directions must match one
// otinum<1, N> run per direction, where each input is x0 + v_k[input] * eps.
template <int K, int N>
void check_direction_seeding(double rtol)
{
    using D = oti::diagnum<K, N>;
    using U = oti::otinum<1, N>;

    double const x0 = 1.3;
    double const y0 = 0.7;
    // Components of the two inputs along each of the K directions.
    oti::detail::array<double, K> vx{};
    oti::detail::array<double, K> vy{};
    unsigned seed = 101u;
    for (int k = 0; k < K; ++k) {
        vx[static_cast<std::size_t>(k)] = 2.0 * pseudo_random(seed);
        vy[static_cast<std::size_t>(k)] = 2.0 * pseudo_random(seed);
    }

    auto const kernel = [](auto const& x, auto const& y) {
        return exp(x * y) / (1.0 + x * x) + sin(y) * pow(x, 1.5) - atan(x / y);
    };

    D const fd = kernel(D::seed(x0, vx), D::seed(y0, vy));
    for (int k = 0; k < K; ++k) {
        U const xu = U(x0) + vx[static_cast<std::size_t>(k)] * U::variable(0);
        U const yu = U(y0) + vy[static_cast<std::size_t>(k)] * U::variable(0);
        U const fu = kernel(xu, yu);
        expect_close(fd.real(), fu.real(), rtol, "direction seeding real", k, 0);
        for (int n = 1; n <= N; ++n) {
            oti::detail::alpha_t<1> alpha{};
            alpha[0] = n;
            expect_close(fd.coeff(k, n), fu.coeff(alpha), rtol, "direction seeding", k, n);
        }
    }
}

void check_construction_and_layout()
{
    using D = oti::diagnum<3, 4>;
    static_assert(D::ncoeffs == 1 + 3 * 4, "ncoeffs");
    static_assert(D::ndirs == 3 && D::order == 4, "shape");
    static_assert(sizeof(oti::diagnum<6, 4>) == 25 * sizeof(double), "no padding");
    static_assert(D::index(0, 0) == 0 && D::index(2, 1) == 3 && D::index(0, 2) == 4, "order-major");

    D const x = D::variable(1, 2.0);
    assert(x.real() == 2.0);
    assert(static_cast<double>(x) == 2.0);
    for (int k = 0; k < 3; ++k) {
        for (int n = 1; n <= 4; ++n) {
            assert(x.coeff(k, n) == ((k == 1 && n == 1) ? 1.0 : 0.0));
        }
    }
    assert(x.coeff(1, 7) == 0.0);  // above the configured order

    D const s = D::seed(0.5, {0.25, -1.0, 3.0});
    assert(s.coeff(0, 1) == 0.25 && s.coeff(1, 1) == -1.0 && s.coeff(2, 1) == 3.0);

    // x^4 along direction 1: coefficient 1 at order 4, derivative 4! = 24.
    D const p = (x - 2.0) * (x - 2.0) * (x - 2.0) * (x - 2.0);
    assert(p.coeff(1, 4) == 1.0);
    assert(p.deriv(1, 4) == 24.0);

    // Order 0 keeps only the real part.
    using D0 = oti::diagnum<3, 0>;
    static_assert(D0::ncoeffs == 1, "order 0");
    assert(exp(D0::variable(2, 1.0)).real() == std::exp(1.0));
}

void check_comparisons()
{
    using D = oti::diagnum<2, 2>;
    D const a = D::variable(0, 1.0);
    D const b = D::variable(1, 2.0);
    assert(a < b && a <= b && b > a && b >= a && a != b && !(a == b));
    assert(a == 1.0 && 1.0 == a && a < 1.5 && 0.5 < a && a >= 1.0 && 2.0 > a);
    assert(D::variable(0, 1.0) == D::variable(1, 1.0));  // real part only
}

void check_singular_points()
{
    using D = oti::diagnum<2, 3>;
    D const zero = D::variable(0, 0.0);

    D const l = log(zero);
    assert(std::isinf(l.real()) && l.real() < 0.0);
    for (int i = 1; i < D::ncoeffs; ++i) {
        assert(std::isnan(l[i]));
    }

    D const q = D::variable(1, 1.0) / zero;
    assert(std::isinf(q.real()));
    for (int i = 1; i < D::ncoeffs; ++i) {
        assert(std::isnan(q[i]));
    }

    D const r = inv(zero);
    assert(std::isinf(r.real()));
    assert(std::isnan(r.coeff(0, 1)));

    D const scaled = D::variable(0, 1.0) / 0.0;
    assert(std::isinf(scaled.real()) && std::isnan(scaled.coeff(0, 1)));

    // abs at an exact zero: NaN derivatives when perturbed, unchanged when not.
    D const kink = abs(zero);
    assert(kink.real() == 0.0 && std::isnan(kink.coeff(0, 1)));
    D const flat = abs(D(0.0));
    for (int i = 0; i < D::ncoeffs; ++i) {
        assert(flat[i] == 0.0);
    }
}

} // namespace

int main()
{
    check_construction_and_layout();
    check_comparisons();
    check_singular_points();

    constexpr double rtol = 1e-12;
    check_against_full<1, 5>(rtol);
    check_against_full<2, 3>(rtol);
    check_against_full<3, 4>(rtol);
    check_against_full<4, 2>(rtol);
    check_against_full<5, 1>(rtol);
    check_against_full<3, 0>(rtol);
    check_against_full<2, 3, float>(2e-5);

    check_direction_seeding<1, 4>(rtol);
    check_direction_seeding<4, 3>(rtol);
    check_direction_seeding<6, 2>(rtol);

    std::puts("test_diagnum: all checks passed");
    return 0;
}
