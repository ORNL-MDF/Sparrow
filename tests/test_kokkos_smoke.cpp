#include <array>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <Kokkos_Core.hpp>

#include "otinum/otinum.hpp"

namespace {

constexpr double tol = 1e-10;

void expect_near(double actual, double expected, double tolerance = tol)
{
    if (std::abs(actual - expected) <= tolerance) {
        return;
    }

    std::ostringstream message;
    message << "Kokkos result mismatch: actual=" << actual
            << ", expected=" << expected
            << ", tolerance=" << tolerance;
    throw std::runtime_error(message.str());
}

template <class T>
void run_device_math_checks(char const* label)
{
    constexpr int nchecks = 10;

    Kokkos::View<double**> device_values(label, nchecks, T::ncoeffs);

    Kokkos::parallel_for(
        label,
        1,
        KOKKOS_LAMBDA(int) {
            T x = T::variable(0, 1.5);
            T y = T::variable(T::nvars > 1 ? 1 : 0, 0.25);
            T z = x + 0.5 * y;
            oti::detail::array<typename T::coeff_type, T::nvars> direction{};
            for (int k = 0; k < T::nvars; ++k) {
                direction[k] = static_cast<typename T::coeff_type>(0.5 + k);
            }
            T s = T::seed(0.75, direction);

            T checks[nchecks] = {
                x + y,
                x * y,
                (x * y) / y,
                oti::exp(z),
                oti::log(oti::exp(z)),
                oti::pow(z, 2.0),
                oti::sin(z) * oti::sin(z) + oti::cos(z) * oti::cos(z),
                oti::trunc_mul(x, y, 1),
                oti::gem(x, y, T(3.0)),
                s * x,
            };

            for (int row = 0; row < nchecks; ++row) {
                for (int i = 0; i < T::ncoeffs; ++i) {
                    device_values(row, i) = checks[row][i];
                }
            }
        });
    Kokkos::fence();

    auto host_values = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), device_values);

    T x = T::variable(0, 1.5);
    T y = T::variable(T::nvars > 1 ? 1 : 0, 0.25);
    T z = x + 0.5 * y;
    oti::detail::array<typename T::coeff_type, T::nvars> direction{};
    for (int k = 0; k < T::nvars; ++k) {
        direction[k] = static_cast<typename T::coeff_type>(0.5 + k);
    }
    T s = T::seed(0.75, direction);
    std::array<T, nchecks> expected = {
        x + y,
        x * y,
        (x * y) / y,
        oti::exp(z),
        oti::log(oti::exp(z)),
        oti::pow(z, 2.0),
        oti::sin(z) * oti::sin(z) + oti::cos(z) * oti::cos(z),
        oti::trunc_mul(x, y, 1),
        oti::gem(x, y, T(3.0)),
        s * x,
    };

    for (int row = 0; row < nchecks; ++row) {
        for (int i = 0; i < T::ncoeffs; ++i) {
            expect_near(host_values(row, i), expected[static_cast<std::size_t>(row)][i]);
        }
    }

    expect_near(host_values(6, 0), 1.0);
    expect_near(host_values(7, 4), 0.0);
}

void run_kokkos_smoke()
{
    run_device_math_checks<oti::otinum<1, 4>>("otinum_kokkos_smoke_1_4");
    run_device_math_checks<oti::otinum<2, 3>>("otinum_kokkos_smoke_2_3");
    run_device_math_checks<oti::otinum<3, 2>>("otinum_kokkos_smoke_3_2");
    run_device_math_checks<oti::otinum<4, 2>>("otinum_kokkos_smoke_4_2");
}

} // namespace

int main(int argc, char* argv[])
{
    Kokkos::initialize(argc, argv);
    int exit_code = 0;

    try {
        run_kokkos_smoke();
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        exit_code = 1;
    }

    Kokkos::finalize();

    if (exit_code == 0) {
        std::cout << "Kokkos otinum kernel tests passed\n";
    }
    return exit_code;
}
