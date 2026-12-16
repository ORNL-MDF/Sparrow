#include <cmath>
#include <iomanip>
#include <iostream>

#include "otinum/diagnum.hpp"
#include "otinum/otinum.hpp"

void print_check(const char* name, double analytic, double ad)
{
    std::cout << std::setw(22) << name
              << " analytic=" << std::setw(12) << analytic
              << " ad=" << std::setw(12) << ad
              << " abs_diff=" << std::abs(analytic - ad) << '\n';
}

int main()
{
    // 1. One direction per input: gradient, pure second derivatives, Laplacian.
    //    f(x, y, z) = exp(x) sin(y) + x z^2
    {
        using D = oti::diagnum<3, 2>;

        double x0 = 0.7, y0 = 1.1, z0 = -0.4;
        D x = D::variable(0, x0);
        D y = D::variable(1, y0);
        D z = D::variable(2, z0);

        D f = oti::exp(x) * oti::sin(y) + x * z * z;

        std::cout << "one direction per input\n";
        print_check("df/dx", std::exp(x0) * std::sin(y0) + z0 * z0, f.deriv(0, 1));
        print_check("df/dy", std::exp(x0) * std::cos(y0), f.deriv(1, 1));
        print_check("df/dz", 2.0 * x0 * z0, f.deriv(2, 1));
        print_check("d2f/dx2", std::exp(x0) * std::sin(y0), f.deriv(0, 2));
        print_check("d2f/dy2", -std::exp(x0) * std::sin(y0), f.deriv(1, 2));
        print_check("d2f/dz2", 2.0 * x0, f.deriv(2, 2));

        double laplacian = f.deriv(0, 2) + f.deriv(1, 2) + f.deriv(2, 2);
        print_check("Laplacian", 2.0 * x0, laplacian);
    }

    // 2. Arbitrary directions: derivatives along v and w through (x0, y0).
    //    f(x, y) = sin(x y) + exp(x)
    {
        using D = oti::diagnum<2, 2>;   // 2 directions, order 2

        double x0 = 1.5, y0 = 0.3;
        double vx = 2.0, vy = -1.0;     // direction 0
        double wx = 1.0, wy = 1.0;      // direction 1

        D x = D::seed(x0, {vx, wx});    // x0 + vx eps_0 + wx eps_1
        D y = D::seed(y0, {vy, wy});    // y0 + vy eps_0 + wy eps_1

        D f = oti::sin(x * y) + oti::exp(x);

        double xy = x0 * y0;
        double fx = y0 * std::cos(xy) + std::exp(x0);
        double fy = x0 * std::cos(xy);
        double fxx = -y0 * y0 * std::sin(xy) + std::exp(x0);
        double fxy = std::cos(xy) - xy * std::sin(xy);
        double fyy = -x0 * x0 * std::sin(xy);

        std::cout << "\ntwo directions through one point\n";
        print_check("along v, d1", fx * vx + fy * vy, f.deriv(0, 1));
        print_check("along v, d2", fxx * vx * vx + 2.0 * fxy * vx * vy + fyy * vy * vy, f.deriv(0, 2));
        print_check("along w, d1", fx * wx + fy * wy, f.deriv(1, 1));
        print_check("along w, d2", fxx * wx * wx + 2.0 * fxy * wx * wy + fyy * wy * wy, f.deriv(1, 2));
    }

    // 3. What is not kept: mixed derivatives. For g = x y the only nonzero
    //    second derivative is the mixed one, and a diagonal number has no slot
    //    for it.
    {
        using D = oti::diagnum<2, 2>;
        using T = oti::otinum<2, 2>;

        D gd = D::variable(0, 3.0) * D::variable(1, 5.0);
        T gt = T::variable(0, 3.0) * T::variable(1, 5.0);

        std::cout << "\ng = x y at (3, 5)\n";
        std::cout << "  diagnum<2, 2>: d2g/dx2=" << gd.deriv(0, 2) << " d2g/dy2=" << gd.deriv(1, 2)
                  << "  (" << D::ncoeffs << " coefficients, no mixed term)\n";
        std::cout << "  otinum<2, 2>:  d2g/dx2=" << gt.partial({2, 0}) << " d2g/dy2=" << gt.partial({0, 2})
                  << " d2g/dxdy=" << gt.partial({1, 1}) << "  (" << T::ncoeffs << " coefficients)\n";
    }

    // 4. Printing. operator<< writes the value, as it would for a double.
    //    print_coeffs adds the stored Taylor coefficients: every direction at
    //    order 1, then every direction at order 2.
    {
        using D = oti::diagnum<2, 2>;

        D x = D::variable(0, 3.0);
        D y = D::variable(1, 5.0);
        D h = x * x * y;

        std::cout << "\nh = x^2 y at (3, 5)\n";
        std::cout << "  operator<<:   " << h << '\n';
        std::cout << "  print_coeffs: ";
        oti::print_coeffs(std::cout, h) << '\n';
    }
}
