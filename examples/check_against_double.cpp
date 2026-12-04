// Checking an integration: the value check and the derivative check.
//
// The kernel is an explicit 1-D heat solve, written once against a Scalar
// template parameter, the way a simulation code is prepared for OTI numbers.
// Its inputs are the conductivity scale k and the source strength q.
//
//   value check:      the OTI run's real parts must equal the double run bit
//                     for bit (build with -ffp-contract=off -fno-builtin).
//   derivative check: the OTI derivatives must agree with central finite
//                     differences of the double run.
//
// Two broken integrations follow the correct one. Both pass the value check;
// only the derivative check catches them.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "otinum/otinum.hpp"

using OTI = oti::otinum<2, 1>; // two inputs (k, q), first derivatives

double real_part(double x) { return x; }
double real_part(OTI const& x) { return x.real(); }

// The heat source, q sin(pi x). In the "stray .real()" integration it was
// called as heat_source(real_part(q), x): the double-only original needed a
// double, and .real() made the code compile.
template <class Scalar>
Scalar heat_source(Scalar q, double x)
{
    return q * std::sin(3.141592653589793 * x);
}

enum class variant { correct, stray_real };

// Explicit heat solve on [0, 1] with fixed zero ends. The conductivity
// k exp(0.3 u) rises with temperature, so the problem is nonlinear in k and q.
template <class Scalar>
std::vector<Scalar> heat(Scalar k, Scalar q, variant v)
{
    using std::exp;
    int const n = 41;
    double const dx = 1.0 / (n - 1);
    double const dt = 0.2 * dx * dx;
    std::vector<Scalar> u(n, Scalar(0.0));
    std::vector<Scalar> next(n, Scalar(0.0));
    for (int step = 0; step < 2000; ++step) {
        for (int i = 1; i < n - 1; ++i) {
            double const x = i * dx;
            Scalar const conductivity = k * exp(0.3 * u[i]);
            Scalar const source = v == variant::correct
                                      ? heat_source(q, x)
                                      : Scalar(heat_source(real_part(q), x));
            next[i] = u[i] + dt / (dx * dx) * conductivity * (u[i + 1] - 2.0 * u[i] + u[i - 1])
                      + dt * source;
        }
        std::swap(u, next);
    }
    return u;
}

// One integration, checked both ways. seed_q = false is the third broken
// integration: q enters as a constant, so nothing tracks its derivative.
void check(char const* name, variant v, bool seed_q)
{
    double const k = 1.0;
    double const q = 2.0;

    // Value check: real parts against the double run, bit for bit.
    std::vector<double> const plain = heat<double>(k, q, variant::correct);
    std::vector<OTI> const ad =
        heat<OTI>(OTI::variable(0, k), seed_q ? OTI::variable(1, q) : OTI(q), v);
    int identical = 0;
    for (std::size_t i = 0; i < plain.size(); ++i) {
        double const r = ad[i].real();
        identical += std::memcmp(&r, &plain[i], sizeof r) == 0;
    }

    // Derivative check: central differences of the double run, relative to
    // the largest finite-difference derivative over the grid.
    double worst[2] = {0.0, 0.0};
    double const h[2] = {1e-6 * k, 1e-6 * q};
    for (int p = 0; p < 2; ++p) {
        std::vector<double> const up = heat<double>(k + (p == 0) * h[p], q + (p == 1) * h[p], variant::correct);
        std::vector<double> const dn = heat<double>(k - (p == 0) * h[p], q - (p == 1) * h[p], variant::correct);
        double scale = 0.0;
        double diff = 0.0;
        for (std::size_t i = 0; i < plain.size(); ++i) {
            double const fd = (up[i] - dn[i]) / (2.0 * h[p]);
            double const exact = p == 0 ? ad[i].partial({1, 0}) : ad[i].partial({0, 1});
            scale = std::fmax(scale, std::fabs(fd));
            diff = std::fmax(diff, std::fabs(exact - fd));
        }
        worst[p] = diff / scale;
    }
    bool const values_ok = identical == static_cast<int>(plain.size());
    bool const derivatives_ok = worst[0] < 1e-6 && worst[1] < 1e-6;
    std::printf("%-20s  %2d of %zu identical (%s)   d/dk %.1e  d/dq %.1e (%s)\n", name, identical,
                plain.size(), values_ok ? "pass" : "FAIL", worst[0], worst[1],
                derivatives_ok ? "pass" : "FAIL");
}

int main()
{
    std::printf("%-20s  %-25s   %s\n", "integration", "value check", "derivative check");
    check("correct", variant::correct, true);
    check("stray .real() on q", variant::stray_real, true);
    check("q never seeded", variant::correct, false);
}
