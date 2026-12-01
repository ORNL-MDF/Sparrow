// Tests for the one-pass algorithms in otinum/detail/table_algorithms.hpp: the
// ODE recurrences behind exp, log, pow, cbrt, sin and cos, and one-pass
// division. otinum and diagnum run this same code, so test_diagnum's
// diagnum-against-otinum comparison cannot catch a mistake in it. Every check
// here uses a reference that does not go through the recurrences:
//
//  1. Closed form, with no product tables. For a linear input
//     x = u0 + sum_k a_k eps_k, the coefficient of eps^alpha in f(x) is
//         f^(n)(u0) * prod_k a_k^alpha_k / alpha_k!,   n = |alpha|,
//     with f^(n) written out by hand and evaluated in long double. Checked up
//     to order 8. Where the closed form is exactly zero (a direction with
//     a_k = 0, or an integer power above its degree), the result must be
//     exactly zero as well.
//  2. The power chain (master's algorithm, table_apply_scalar) on inputs with
//     nonzero higher-order coefficients, across the edge cases: zero, tiny,
//     huge and negative real parts, NaN and infinities. NaN and infinity
//     patterns must agree exactly, and real parts bit for bit.
//  3. Exact results: constants keep exactly zero derivatives, pow(x, 0) and
//     pow(x, 1) are exact, and real parts equal the scalar <cmath> call (and
//     double a / b) bit for bit.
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

enum class fn { exp, log, pow, cbrt, sin, cos, recip, inv };

struct func {
    fn f;
    double p; // exponent, for fn::pow
    char const* name;
};

// The six functions with a recurrence (pow at several exponents).
func const recurrence_funcs[] = {
    {fn::exp, 0, "exp"},          {fn::log, 0, "log"},          {fn::pow, 2.0, "pow(2)"},
    {fn::pow, 3.0, "pow(3)"},     {fn::pow, -1.5, "pow(-1.5)"}, {fn::pow, 0.5, "pow(0.5)"},
    {fn::pow, 2.5, "pow(2.5)"},   {fn::pow, 0.0, "pow(0)"},     {fn::cbrt, 0, "cbrt"},
    {fn::sin, 0, "sin"},          {fn::cos, 0, "cos"},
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
    }
    return x;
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
    case fn::recip:
    case fn::inv: break;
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
    }
    return 0;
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

    ld deriv[N + 1];
    for (int n = 0; n <= N; ++n) {
        deriv[n] = nth_derivative(f, u0, n);
    }
    // Every alpha with |alpha| <= N, odometer order.
    d::alpha_t<M> alpha{};
    for (;;) {
        int n = 0;
        for (int k = 0; k < M; ++k) {
            n += alpha[static_cast<std::size_t>(k)];
        }
        if (n <= N) {
            ld ref = deriv[n];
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
    for (int n = 0; n <= N; ++n) {
        ld const dn = nth_derivative(f, u0, n);
        for (int k = 0; k < M; ++k) {
            ld const ref = dn * std::pow(static_cast<ld>(comp[k]), n) / factorial(n);
            check_closed(shape, f, u0, d::diag_tables<M, N>::index(k, n), y.coeff(k, n), ref);
        }
    }
}

struct closed_case {
    func f;
    double u0[3];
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
        for (auto const& f : recurrence_funcs) {
            compare_to_chain(shape, f, u0, apply(f, x), chain(f, x), rtol);
        }
    }
}

// ---- part 3: exact results -------------------------------------------------------

template <class T>
void exact_results()
{
    char shape[48];
    shape_name<T>::print(shape, sizeof shape);
    func const all[] = {{fn::exp, 0, "exp"},        {fn::log, 0, "log"},
                        {fn::pow, 2.5, "pow(2.5)"}, {fn::pow, 3.0, "pow(3)"},
                        {fn::cbrt, 0, "cbrt"},      {fn::sin, 0, "sin"},
                        {fn::cos, 0, "cos"},        {fn::recip, 0, "1/x"},
                        {fn::inv, 0, "inv"}};

    // A constant has exactly zero derivatives, through every function.
    for (double u0 : {1.3, -0.7}) {
        for (auto const& f : all) {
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

    // 3. Exact results.
    exact_results<oti::otinum<2, 0>>();
    exact_results<oti::otinum<2, 6>>();
    exact_results<oti::otinum<3, 4>>();
    exact_results<oti::diagnum<3, 4>>();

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
    if (failures) {
        std::printf("test_recurrences: %d FAILURES\n", failures);
        return 1;
    }
    std::printf("test_recurrences: all checks passed\n");
    return 0;
}
