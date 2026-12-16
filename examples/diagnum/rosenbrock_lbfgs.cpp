// Minimizing the Rosenbrock function with L-BFGS started from the Hessian diagonal.
//
// One evaluation with oti::diagnum<n, 2> returns the value, the gradient and the
// pure second derivatives d^2 f / du_i^2, which are the diagonal of the Hessian.
// L-BFGS takes that diagonal as its starting matrix. The program minimizes the
// chained Rosenbrock function in plain variables and in badly scaled ones
// (x_i = s_i u_i), with and without the diagonal, and writes the convergence
// histories to data/rosenbrock_history.csv.
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "otinum/diagnum.hpp"
#include "otinum/otinum.hpp"

constexpr int n = 16;                  // number of variables
constexpr int max_iterations = 2000;
constexpr double target = 1e-12;       // the minimum value is 0, at x = (1, ..., 1)
using Vector = std::array<double, n>;

// f(u) = sum_i 100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2, with x_i = s_i u_i.
template <class T>
T rosenbrock(const std::array<T, n>& u, const Vector& s)
{
    T f(0.0);
    for (int i = 0; i + 1 < n; ++i) {
        const T x = s[i] * u[i];
        const T a = s[i + 1] * u[i + 1] - x * x;
        const T b = 1.0 - x;
        f += 100.0 * a * a + b * b;
    }
    return f;
}

// Value and gradient from a first-order OTI number.
double gradient(const Vector& u, const Vector& s, Vector& g)
{
    using T = oti::otinum<n, 1>;
    std::array<T, n> v;
    for (int i = 0; i < n; ++i) v[i] = T::variable(i, u[i]);
    const T f = rosenbrock(v, s);
    for (int i = 0; i < n; ++i) g[i] = f.partial(oti::sparse({{i, 1}}));
    return f.real();
}

// Value, gradient and Hessian diagonal from one diagonal OTI number.
double gradient_and_diagonal(const Vector& u, const Vector& s, Vector& g, Vector& h)
{
    using D = oti::diagnum<n, 2>;
    std::array<D, n> v;
    for (int i = 0; i < n; ++i) v[i] = D::variable(i, u[i]);
    const D f = rosenbrock(v, s);
    for (int i = 0; i < n; ++i) {
        g[i] = f.deriv(i, 1);   // df / du_i
        h[i] = f.deriv(i, 2);   // d^2 f / du_i^2
    }
    return f.real();
}

double dot(const Vector& a, const Vector& b)
{
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

// L-BFGS with ten stored pairs and a backtracking line search. The starting
// matrix of the two-loop recursion is either the usual scalar s.y / y.y or the
// inverse of the Hessian diagonal. Returns f at every iteration.
std::vector<double> lbfgs(const Vector& s, bool use_diagonal)
{
    Vector u{}, g{}, h{}, u_old{}, g_old{};   // start at u = 0
    std::deque<std::pair<Vector, Vector>> pairs;
    std::vector<double> history;

    for (int iteration = 0; iteration <= max_iterations; ++iteration) {
        const double f = use_diagonal ? gradient_and_diagonal(u, s, g, h) : gradient(u, s, g);
        history.push_back(f);
        if (f <= target) break;

        if (iteration > 0) {
            Vector step, change;
            for (int i = 0; i < n; ++i) {
                step[i] = u[i] - u_old[i];
                change[i] = g[i] - g_old[i];
            }
            if (dot(step, change) > 0.0) {   // keep only pairs with positive curvature
                pairs.emplace_back(step, change);
                if (pairs.size() > 10) pairs.pop_front();
            }
        }

        // Two-loop recursion: q = (approximate inverse Hessian) * g.
        Vector q = g;
        std::vector<double> alpha(pairs.size());
        for (int k = static_cast<int>(pairs.size()) - 1; k >= 0; --k) {
            alpha[k] = dot(pairs[k].first, q) / dot(pairs[k].first, pairs[k].second);
            for (int i = 0; i < n; ++i) q[i] -= alpha[k] * pairs[k].second[i];
        }
        if (use_diagonal) {
            // The diagonal can be negative away from the minimum: use its size,
            // kept away from zero.
            double largest = 0.0;
            for (int i = 0; i < n; ++i) largest = std::max(largest, std::abs(h[i]));
            for (int i = 0; i < n; ++i) q[i] /= std::max(std::abs(h[i]), 1e-8 * largest);
        } else if (!pairs.empty()) {
            const Vector& y = pairs.back().second;
            const double gamma = dot(pairs.back().first, y) / dot(y, y);
            for (int i = 0; i < n; ++i) q[i] *= gamma;
        }
        for (std::size_t k = 0; k < pairs.size(); ++k) {
            const double beta = dot(pairs[k].second, q) / dot(pairs[k].first, pairs[k].second);
            for (int i = 0; i < n; ++i) q[i] += (alpha[k] - beta) * pairs[k].first[i];
        }

        // Backtracking (Armijo) line search along -q.
        const double slope = -dot(g, q);
        double t = (pairs.empty() && !use_diagonal) ? 1.0 / std::sqrt(dot(g, g)) : 1.0;
        Vector trial;
        for (int halvings = 0; halvings < 60; ++halvings) {
            for (int i = 0; i < n; ++i) trial[i] = u[i] - t * q[i];
            if (rosenbrock(trial, s) <= f + 1e-4 * t * slope) break;
            t *= 0.5;
        }
        u_old = u;
        g_old = g;
        u = trial;
    }
    return history;
}

int main()
{
    Vector plain, scaled;
    for (int i = 0; i < n; ++i) {
        plain[i] = 1.0;
        scaled[i] = std::pow(10.0, -2.0 + 4.0 * i / (n - 1));   // 0.01 ... 100
    }

    // The diagonal against its closed form, at a test point in plain variables.
    {
        Vector u, g, h;
        for (int i = 0; i < n; ++i) u[i] = (i % 2 == 0) ? -1.2 : 1.0;
        gradient_and_diagonal(u, plain, g, h);
        double worst = 0.0;
        for (int i = 0; i < n; ++i) {
            double exact = (i > 0) ? 200.0 : 0.0;
            if (i + 1 < n) exact += 1200.0 * u[i] * u[i] - 400.0 * u[i + 1] + 2.0;
            worst = std::max(worst, std::abs(h[i] - exact));
        }
        std::cout << "Hessian diagonal, largest difference from the closed form: " << worst << "\n\n";
    }

    std::ofstream csv("data/rosenbrock_history.csv");
    csv << "variables,start,iteration,f\n" << std::setprecision(17);

    std::cout << "Rosenbrock function, " << n << " variables, start at zero\n";
    std::cout << std::left << std::setw(20) << "variables" << std::setw(18) << "starting matrix"
              << std::setw(14) << "iterations" << "final f\n";
    const std::pair<const char*, const Vector*> problems[] = {{"plain", &plain}, {"scaled", &scaled}};
    for (const auto& problem : problems) {
        for (bool use_diagonal : {false, true}) {
            const std::vector<double> history = lbfgs(*problem.second, use_diagonal);
            const char* start = use_diagonal ? "diagonal" : "scalar";
            for (std::size_t k = 0; k < history.size(); ++k)
                csv << problem.first << ',' << start << ',' << k << ',' << history[k] << '\n';
            const bool reached = history.back() <= target;
            const std::string count = std::to_string(history.size() - 1) + (reached ? "" : " (cap)");
            std::cout << std::left << std::setw(20) << problem.first << std::setw(18) << start
                      << std::setw(14) << count << history.back() << '\n';
        }
    }
    return csv ? 0 : 1;
}
