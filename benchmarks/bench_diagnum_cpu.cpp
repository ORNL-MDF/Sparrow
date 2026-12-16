// EXPERIMENTAL: CPU comparison of oti::diagnum against its two alternatives.
//
// For one shape <M, N> (compile with -DBENCH_M=.. -DBENCH_N=..), each kernel is
// timed three ways, all producing the pure derivatives of M directions to order N:
//   full     one pass with the full otinum<M, N> (also computes mixed terms)
//   diag     one pass with diagnum<M, N>
//   uni_x_M  M passes with otinum<1, N>, one direction per pass
// `value` is ns per element, where one element = all M directions for one input
// pair. Arrays are kept small (L elements) so the working set stays in L1/L2 and
// the comparison measures arithmetic, not memory bandwidth.
//
// Output follows the tidy CSV schema of bench_common.hpp:
//   backend,coeff_type,M,N,ncoeffs,nproducts,kernel,variant,repetition,metric,value,checksum
// Checksums differ across variants by design (full also carries mixed terms);
// correctness is covered by tests/test_diagnum.cpp, the checksum only keeps the
// work observable.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

// -DBENCH_NO_DIAG builds only the otinum variants, e.g. against older headers
// that predate diagnum (before/after comparisons of otinum itself).
#ifndef BENCH_NO_DIAG
#include "otinum/diagnum.hpp"
#endif
#include "otinum/otinum.hpp"

#ifndef BENCH_M
#define BENCH_M 3
#endif
#ifndef BENCH_N
#define BENCH_N 2
#endif

namespace {

constexpr int M = BENCH_M;
constexpr int N = BENCH_N;
constexpr int L = 64;             // elements per array
constexpr int repetitions = 11;   // timed samples per configuration
constexpr double target_ns = 2e7; // aim for ~20 ms per sample

using Full = oti::otinum<M, N>;
#ifndef BENCH_NO_DIAG
using Diag = oti::diagnum<M, N>;
#endif
using Uni = oti::otinum<1, N>;

template <class T>
inline void escape(T* p)
{
    asm volatile("" : : "r"(p) : "memory");
}

double next(unsigned& s)
{
    s = s * 1664525u + 1013904223u;
    return static_cast<double>(s >> 8) / static_cast<double>(1u << 24) - 0.5;
}

// Dense pseudo-random non-real coefficients around a positive real part (so log,
// pow and division stay in their domains).
template <class T>
std::vector<T> make_inputs(double base, unsigned seed)
{
    std::vector<T> v(L);
    for (int e = 0; e < L; ++e) {
        T x(base + 0.25 * next(seed));
        for (int i = 1; i < T::ncoeffs; ++i) {
            x[i] = 0.1 * next(seed);
        }
        v[static_cast<std::size_t>(e)] = x;
    }
    return v;
}

template <class T>
double checksum_of(std::vector<T> const& v)
{
    double s = 0.0;
    for (auto const& x : v) {
        for (int i = 0; i < T::ncoeffs; ++i) {
            s += x[i];
        }
    }
    return s;
}

// One sample: `inner` sweeps of the kernel over all elements of every pass.
// `passes` is 1 for full/diag and M for uni_x_M.
template <class T, class K>
double run_sample(K const& kernel, std::vector<std::vector<T>> const& xs,
                  std::vector<std::vector<T>> const& ys, std::vector<std::vector<T>>& out,
                  long inner)
{
    auto const t0 = std::chrono::steady_clock::now();
    for (long r = 0; r < inner; ++r) {
        for (std::size_t p = 0; p < xs.size(); ++p) {
            for (int e = 0; e < L; ++e) {
                out[p][static_cast<std::size_t>(e)] =
                    kernel(xs[p][static_cast<std::size_t>(e)], ys[p][static_cast<std::size_t>(e)]);
            }
            escape(out[p].data());
        }
    }
    auto const t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / (double(inner) * L);
}

template <class T, class K>
void bench_variant(char const* kernel_name, char const* variant, int passes, int ncoeffs,
                   int nproducts, K const& kernel)
{
    std::vector<std::vector<T>> xs, ys, out;
    for (int p = 0; p < passes; ++p) {
        xs.push_back(make_inputs<T>(1.2, 17u + 31u * unsigned(p)));
        ys.push_back(make_inputs<T>(0.8, 101u + 37u * unsigned(p)));
        out.emplace_back(L);
    }

    // Warm up and calibrate the inner count to roughly target_ns per sample.
    double const probe = run_sample<T>(kernel, xs, ys, out, 50);
    long inner = static_cast<long>(target_ns / (probe * L));
    inner = std::max(inner, 10L);

    for (int rep = 0; rep < repetitions; ++rep) {
        double const ns = run_sample<T>(kernel, xs, ys, out, inner);
        double sum = 0.0;
        for (auto const& o : out) {
            sum += checksum_of(o);
        }
        std::printf("cpu,double,%d,%d,%d,%d,%s,%s,%d,ns_per_element,%.4f,%.10e\n", M, N,
                    ncoeffs, nproducts, kernel_name, variant, rep, ns, sum);
    }
}

template <class K>
void bench_kernel(char const* name, K const& kernel)
{
    constexpr int tn = (N + 1) * (N + 2) / 2;
    bench_variant<Full>(name, "full", 1, Full::ncoeffs, Full::table_type::nproducts, kernel);
#ifndef BENCH_NO_DIAG
    bench_variant<Diag>(name, "diag", 1, Diag::ncoeffs, 1 + M * (tn - 1), kernel);
#else
    (void)tn;
#endif
    bench_variant<Uni>(name, "uni_x_M", M, M * Uni::ncoeffs, M * Uni::table_type::nproducts,
                       kernel);
}

} // namespace

int main()
{
    // -DBENCH_ONLY_EXP times just exp, which keeps large shapes quick to build.
#ifndef BENCH_ONLY_EXP
    bench_kernel("mul", [](auto const& x, auto const& y) { return x * y; });
    bench_kernel("div", [](auto const& x, auto const& y) { return x / y; });
#endif
    bench_kernel("exp", [](auto const& x, auto const&) { return exp(x); });
#ifndef BENCH_ONLY_EXP
    bench_kernel("composite", [](auto const& x, auto const& y) {
        return exp(x * y) / (1.0 + x * x) + sin(y) * pow(x, 1.5);
    });
#endif
    return 0;
}
