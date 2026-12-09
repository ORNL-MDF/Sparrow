// The naive and lookup paths (OTI_BENCHMARK_ARITHMETIC_PATH 0 and 1) run the
// reference algorithms: products from loops over the tables, division as
// a * inv(b), and functions by Taylor composition. They must not instantiate
// the unrolled algorithms, whose compile cost is what those paths avoid: at
// <7,5>, one unrolled function call needs more than 8 GiB to compile, against
// 0.5 GiB on the lookup path.
//
// Every unrolled fold reads its term indices through term_by_output or
// term_flat. On paths 0 and 1 this file leaves both undefined for its shapes,
// so any unrolled code reached from the calls below is a compile error. The
// value checks cover every elementary function: real part bit-identical to
// <cmath>, first derivative against its closed form, and the domain rule.

#include <cmath>
#include <iostream>
#include <limits>

#include "test_utils.hpp"

#if OTI_BENCHMARK_ARITHMETIC_PATH != 2
namespace oti::detail {
template <int P>
struct term_by_output<tables<2, 3>, P>; // undefined on purpose (see above)
template <int P>
struct term_flat<tables<2, 3>, P>;
template <int P>
struct term_by_output<tables<3, 2>, P>;
template <int P>
struct term_flat<tables<3, 2>, P>;
} // namespace oti::detail
#endif

namespace {

// d/dx of the first variable.
template <class T>
double d0(T const& v)
{
    typename T::alpha_type a{};
    a[0] = 1;
    return v.partial(a);
}

bool same_bits(double a, double b)
{
    return (std::isnan(a) && std::isnan(b)) || a == b;
}

// The scalar call at run time: with a constant argument GCC folds some <cmath>
// calls at compile time, correctly rounded, which can differ from the run-time
// library by an ulp (cbrt and atanh do here).
template <class G>
double runtime(G scalar, double x0)
{
    volatile double v = x0;
    return scalar(v);
}

// Real part bit-identical to the scalar call; first derivative within a
// relative tolerance of the closed form.
template <class T, class F, class G>
void check(F f, G scalar, double x0, double derivative)
{
    T const x = T::variable(0, x0);
    T const y = f(x);
    assert(same_bits(y.real(), runtime(scalar, x0)));
    oti_test::expect_near(d0(y), derivative, 1e-12 * (1.0 + std::abs(derivative)));
}

// Off the open domain or at a non-finite input: the scalar value, NaN derivatives.
template <class T, class F, class G>
void check_singular(F f, G scalar, double x0)
{
    T const x = T::variable(0, x0);
    T const y = f(x);
    assert(same_bits(y.real(), runtime(scalar, x0)));
    for (int i = 1; i < T::ncoeffs; ++i) {
        assert(std::isnan(y[i]));
    }
}

template <class T>
void run()
{
    double const pi = 3.14159265358979323846;
    double const inf = std::numeric_limits<double>::infinity();
    double const x0 = 0.3;

    check<T>([](T const& v) { return oti::exp(v); }, [](double v) { return std::exp(v); }, x0, std::exp(x0));
    check<T>([](T const& v) { return oti::log(v); }, [](double v) { return std::log(v); }, x0, 1.0 / x0);
    check<T>([](T const& v) { return oti::log10(v); }, [](double v) { return std::log10(v); }, x0,
             1.0 / (x0 * std::log(10.0)));
    check<T>([](T const& v) { return oti::log2(v); }, [](double v) { return std::log2(v); }, x0,
             1.0 / (x0 * std::log(2.0)));
    check<T>([](T const& v) { return oti::exp2(v); }, [](double v) { return std::exp2(v); }, x0,
             std::exp2(x0) * std::log(2.0));
    check<T>([](T const& v) { return oti::sqrt(v); }, [](double v) { return std::sqrt(v); }, x0,
             0.5 / std::sqrt(x0));
    check<T>([](T const& v) { return oti::cbrt(v); }, [](double v) { return std::cbrt(v); }, -x0,
             1.0 / (3.0 * std::cbrt(x0) * std::cbrt(x0)));
    check<T>([](T const& v) { return oti::pow(v, 2.5); }, [](double v) { return std::pow(v, 2.5); }, x0,
             2.5 * std::pow(x0, 1.5));
    check<T>([](T const& v) { return oti::sin(v); }, [](double v) { return std::sin(v); }, x0, std::cos(x0));
    check<T>([](T const& v) { return oti::cos(v); }, [](double v) { return std::cos(v); }, x0, -std::sin(x0));
    check<T>([](T const& v) { return oti::tan(v); }, [](double v) { return std::tan(v); }, x0,
             1.0 + std::tan(x0) * std::tan(x0));
    check<T>([](T const& v) { return oti::sinh(v); }, [](double v) { return std::sinh(v); }, x0, std::cosh(x0));
    check<T>([](T const& v) { return oti::cosh(v); }, [](double v) { return std::cosh(v); }, x0, std::sinh(x0));
    check<T>([](T const& v) { return oti::tanh(v); }, [](double v) { return std::tanh(v); }, x0,
             1.0 / (std::cosh(x0) * std::cosh(x0)));
    check<T>([](T const& v) { return oti::atan(v); }, [](double v) { return std::atan(v); }, x0,
             1.0 / (1.0 + x0 * x0));
    check<T>([](T const& v) { return oti::asin(v); }, [](double v) { return std::asin(v); }, x0,
             1.0 / std::sqrt(1.0 - x0 * x0));
    check<T>([](T const& v) { return oti::acos(v); }, [](double v) { return std::acos(v); }, x0,
             -1.0 / std::sqrt(1.0 - x0 * x0));
    check<T>([](T const& v) { return oti::asinh(v); }, [](double v) { return std::asinh(v); }, x0,
             1.0 / std::sqrt(1.0 + x0 * x0));
    check<T>([](T const& v) { return oti::acosh(v); }, [](double v) { return std::acosh(v); }, 1.0 + x0,
             1.0 / std::sqrt((1.0 + x0) * (1.0 + x0) - 1.0));
    check<T>([](T const& v) { return oti::atanh(v); }, [](double v) { return std::atanh(v); }, x0,
             1.0 / (1.0 - x0 * x0));
    check<T>([](T const& v) { return oti::erf(v); }, [](double v) { return std::erf(v); }, x0,
             2.0 / std::sqrt(pi) * std::exp(-x0 * x0));
    check<T>([](T const& v) { return oti::erfc(v); }, [](double v) { return std::erfc(v); }, x0,
             -2.0 / std::sqrt(pi) * std::exp(-x0 * x0));

    // Two-argument functions, the second argument a constant or the second variable.
    double const y0 = 1.7;
    T const y = T::variable(1, y0);
    check<T>([&](T const& v) { return oti::pow(v, y); }, [&](double v) { return std::pow(v, y0); }, x0,
             y0 * std::pow(x0, y0 - 1.0));
    check<T>([&](T const& v) { return oti::hypot(v, y); }, [&](double v) { return std::hypot(v, y0); }, x0,
             x0 / std::hypot(x0, y0));
    check<T>([&](T const& v) { return oti::hypot(v, y, y); },
             [&](double v) { return std::hypot(v, y0, y0); }, x0, x0 / std::hypot(x0, y0, y0));
    check<T>([&](T const& v) { return oti::hypot(v, y0); }, [&](double v) { return std::hypot(v, y0); }, x0,
             x0 / std::hypot(x0, y0));
    check<T>([&](T const& v) { return oti::hypot(y0, v); }, [&](double v) { return std::hypot(y0, v); }, x0,
             x0 / std::hypot(x0, y0));

    // Division (on these paths a * inv(b), whose real part need not be bit-identical to a / b).
    T const q = T::variable(0, x0) / y;
    oti_test::expect_near(q.real(), x0 / y0, 1e-15);
    oti_test::expect_near(d0(q), 1.0 / y0, 1e-14);

    // hypot at magnitudes where x * x overflows: the derivative is still x / r.
    check<T>([](T const& v) { return oti::hypot(v, 3e200); }, [](double v) { return std::hypot(v, 3e200); },
             4e200, 0.8);

    // Domain rule.
    check_singular<T>([](T const& v) { return oti::sqrt(v); }, [](double v) { return std::sqrt(v); }, 0.0);
    check_singular<T>([](T const& v) { return oti::log10(v); }, [](double v) { return std::log10(v); }, -1.0);
    check_singular<T>([](T const& v) { return oti::exp2(v); }, [](double v) { return std::exp2(v); }, -inf);
    check_singular<T>([](T const& v) { return oti::cosh(v); }, [](double v) { return std::cosh(v); }, 1000.0);
    check_singular<T>([](T const& v) { return oti::tanh(v); }, [](double v) { return std::tanh(v); }, inf);
    check_singular<T>([](T const& v) { return oti::atan(v); }, [](double v) { return std::atan(v); }, inf);
    check_singular<T>([](T const& v) { return oti::asin(v); }, [](double v) { return std::asin(v); }, 1.0);
    check_singular<T>([](T const& v) { return oti::acosh(v); }, [](double v) { return std::acosh(v); }, 1.0);
    check_singular<T>([](T const& v) { return oti::erfc(v); }, [](double v) { return std::erfc(v); }, -inf);
    check_singular<T>([&](T const& v) { return oti::pow(v, y); }, [&](double v) { return std::pow(v, y0); },
                      0.0);
    check_singular<T>([](T const& v) { return oti::hypot(v, 0.0); }, [](double v) { return std::hypot(v, 0.0); },
                      0.0);
}

} // namespace

int main()
{
    run<oti::otinum<2, 3>>();
    run<oti::otinum<3, 2>>();
    std::cout << "test_reference_paths passed (OTI_BENCHMARK_ARITHMETIC_PATH="
              << OTI_BENCHMARK_ARITHMETIC_PATH << ")\n";
    return 0;
}
