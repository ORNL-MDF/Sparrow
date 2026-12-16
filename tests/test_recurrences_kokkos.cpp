// Device against host for the one-pass algorithms (ODE recurrences, one-pass
// division) and the functions built on them, for otinum and diagnum. Each case
// runs the same function inside a Kokkos kernel and on the host and compares
// every coefficient. On a CUDA build this is the check that the shared table
// code is device-clean and gives the host's answer; on a host backend it checks
// that the code compiles and runs under the Kokkos macros.
//
// Inputs are a regular point and two edge points (a negative x and a zero
// divisor; a large x that overflows exp and cosh and leaves asin's domain), so
// the singular-point contract (scalar value, NaN derivatives) is checked on
// the device too. Real parts are compared
// to the same relative tolerance as the rest: device libm is not bit-identical
// to the host's.

#include <cmath>
#include <cstdio>
#include <type_traits>

#include <Kokkos_Core.hpp>

#include "otinum/diagnum.hpp"
#include "otinum/otinum.hpp"

namespace {

#define OTI_DEVICE_FUNCTION(NAME, EXPR)                                                    \
    struct NAME {                                                                          \
        static constexpr char const* name = #NAME;                                         \
        template <class T>                                                                 \
        KOKKOS_INLINE_FUNCTION T operator()(T const& x, T const& y) const                  \
        {                                                                                  \
            (void)x;                                                                       \
            (void)y;                                                                       \
            return EXPR;                                                                   \
        }                                                                                  \
    };

OTI_DEVICE_FUNCTION(f_exp, oti::exp(x))
OTI_DEVICE_FUNCTION(f_log, oti::log(x))
OTI_DEVICE_FUNCTION(f_pow_2_5, oti::pow(x, 2.5))
OTI_DEVICE_FUNCTION(f_pow_3, oti::pow(x, 3))
OTI_DEVICE_FUNCTION(f_sqrt, oti::sqrt(x))
OTI_DEVICE_FUNCTION(f_cbrt, oti::cbrt(-x))
OTI_DEVICE_FUNCTION(f_sin, oti::sin(x))
OTI_DEVICE_FUNCTION(f_cos, oti::cos(x))
OTI_DEVICE_FUNCTION(f_tan, oti::tan(y))
OTI_DEVICE_FUNCTION(f_atan, oti::atan(x))
OTI_DEVICE_FUNCTION(f_div, x / y)
OTI_DEVICE_FUNCTION(f_inv, oti::inv(y))
OTI_DEVICE_FUNCTION(f_sinh, oti::sinh(y))
OTI_DEVICE_FUNCTION(f_mul, x * y)
OTI_DEVICE_FUNCTION(f_composite,
                    oti::exp(x * y) / (1.0 + x * x) + oti::sin(y) * oti::pow(x, 1.5))
// Arguments shifted so the regular point (1.3, 0.7) is inside every domain.
OTI_DEVICE_FUNCTION(f_cosh, oti::cosh(x))
OTI_DEVICE_FUNCTION(f_tanh, oti::tanh(y))
OTI_DEVICE_FUNCTION(f_asin, oti::asin(y - 0.2))
OTI_DEVICE_FUNCTION(f_acos, oti::acos(y - 0.2))
OTI_DEVICE_FUNCTION(f_atanh, oti::atanh(y - 0.2))
OTI_DEVICE_FUNCTION(f_asinh, oti::asinh(x))
OTI_DEVICE_FUNCTION(f_acosh, oti::acosh(x + 0.5))
OTI_DEVICE_FUNCTION(f_erf, oti::erf(y))
OTI_DEVICE_FUNCTION(f_erfc, oti::erfc(x))
OTI_DEVICE_FUNCTION(f_log10, oti::log10(x))
OTI_DEVICE_FUNCTION(f_pow_xy, oti::pow(x, y))
// otinum only (interop.hpp)
OTI_DEVICE_FUNCTION(f_exp2, oti::exp2(x))
OTI_DEVICE_FUNCTION(f_log2, oti::log2(x))
OTI_DEVICE_FUNCTION(f_hypot, oti::hypot(x, y))
OTI_DEVICE_FUNCTION(f_hypot3, oti::hypot(x, y, x - y))

#undef OTI_DEVICE_FUNCTION

// Real part plus deterministic coefficients in [-0.15, 0.15).
template <class T>
T make_input(double real, unsigned seed)
{
    T v(real);
    for (int i = 1; i < T::ncoeffs; ++i) {
        seed = seed * 1664525u + 1013904223u;
        v[i] = 0.3 * (static_cast<double>(seed >> 8) / static_cast<double>(1u << 24) - 0.5);
    }
    return v;
}

bool agree(double device, double host)
{
    if (std::isnan(device) || std::isnan(host)) {
        return std::isnan(device) && std::isnan(host);
    }
    if (std::isinf(device) || std::isinf(host)) {
        return device == host;
    }
    return std::abs(device - host) <= 1e-12 * (1.0 + std::abs(host));
}

// (x real, y real): regular; negative x with a zero divisor y; overflowing exp.
constexpr double points[3][2] = {{1.3, 0.7}, {-0.7, 0.0}, {800.0, 1.5}};

template <class T, class F>
int check(char const* shape)
{
    int bad = 0;
    for (auto const& pt : points) {
        T const x = make_input<T>(pt[0], 11u);
        T const y = make_input<T>(pt[1], 29u);

        Kokkos::View<double*> dx("x", T::ncoeffs);
        Kokkos::View<double*> dy("y", T::ncoeffs);
        Kokkos::View<double*> dout("out", T::ncoeffs);
        auto hx = Kokkos::create_mirror_view(dx);
        auto hy = Kokkos::create_mirror_view(dy);
        for (int i = 0; i < T::ncoeffs; ++i) {
            hx(i) = x[i];
            hy(i) = y[i];
        }
        Kokkos::deep_copy(dx, hx);
        Kokkos::deep_copy(dy, hy);

        Kokkos::parallel_for(
            "recurrence_device", 1, KOKKOS_LAMBDA(int) {
                T a;
                T b;
                for (int i = 0; i < T::ncoeffs; ++i) {
                    a[i] = dx(i);
                    b[i] = dy(i);
                }
                T const r = F{}(a, b);
                for (int i = 0; i < T::ncoeffs; ++i) {
                    dout(i) = r[i];
                }
            });
        auto hout = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, dout);

        T const ref = F{}(x, y);
        for (int i = 0; i < T::ncoeffs; ++i) {
            if (!agree(hout(i), ref[i])) {
                std::fprintf(stderr,
                             "FAIL %s %s at (%g, %g), coeff %d: device %.17g, host %.17g\n",
                             shape, F::name, pt[0], pt[1], i, hout(i), ref[i]);
                ++bad;
                break;
            }
        }
    }
    return bad;
}

template <class T>
struct is_otinum : std::false_type {};

template <int M, int N, class C>
struct is_otinum<oti::otinum<M, N, C>> : std::true_type {};

int cases = 0;

template <class T>
int check_all(char const* shape)
{
    int bad = check<T, f_exp>(shape) + check<T, f_log>(shape) + check<T, f_pow_2_5>(shape) +
              check<T, f_pow_3>(shape) + check<T, f_sqrt>(shape) + check<T, f_cbrt>(shape) +
              check<T, f_sin>(shape) + check<T, f_cos>(shape) + check<T, f_tan>(shape) +
              check<T, f_atan>(shape) + check<T, f_div>(shape) + check<T, f_inv>(shape) +
              check<T, f_sinh>(shape) + check<T, f_mul>(shape) + check<T, f_composite>(shape) +
              check<T, f_cosh>(shape) + check<T, f_tanh>(shape) + check<T, f_asin>(shape) +
              check<T, f_acos>(shape) + check<T, f_atanh>(shape) + check<T, f_asinh>(shape) +
              check<T, f_acosh>(shape) + check<T, f_erf>(shape) + check<T, f_erfc>(shape) +
              check<T, f_log10>(shape) + check<T, f_pow_xy>(shape);
    cases += 26 * 3;
    if constexpr (is_otinum<T>::value) {
        bad += check<T, f_exp2>(shape) + check<T, f_log2>(shape) + check<T, f_hypot>(shape) +
               check<T, f_hypot3>(shape);
        cases += 4 * 3;
    }
    return bad;
}

} // namespace

int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    int bad = 0;
    {
        std::printf("execution space: %s\n", Kokkos::DefaultExecutionSpace::name());
        bad += check_all<oti::otinum<2, 2>>("otinum<2,2>");
        bad += check_all<oti::otinum<3, 4>>("otinum<3,4>");
        bad += check_all<oti::otinum<2, 6>>("otinum<2,6>");
        bad += check_all<oti::diagnum<3, 4>>("diagnum<3,4>");
        bad += check_all<oti::diagnum<6, 2>>("diagnum<6,2>");
    }
    Kokkos::finalize();
    if (bad) {
        std::printf("test_recurrences_kokkos: %d of %d cases FAILED\n", bad, cases);
        return 1;
    }
    std::printf("test_recurrences_kokkos: device matches host in all %d cases\n", cases);
    return 0;
}
