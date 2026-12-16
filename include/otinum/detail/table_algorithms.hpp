#pragma once

// EXPERIMENTAL: table-driven algorithms shared by every OTI-like type whose
// table_type exposes the by-output product structure:
//
//   ncoeffs, nproducts                          sizes
//   order_of[i]                                 total order of coefficient i
//   order_offset[n]                             first flat index of order n
//   product_offset[out], product_terms_by_output terms (lhs, rhs) -> out,
//                                               grouped by output, graded order
//
// detail::tables<M, N> (otinum) and detail::diag_tables<M, N> (diagnum) both do,
// so the two types run *the same* code here and differ only in which terms their
// tables keep. Every table index is read at a compile-time pack position, so it
// folds to a literal offset (straight-line code, device-clean).
//
// Terms are excluded with a constant-condition branch, not `acc += cond ? 0 : x`:
// IEEE rules forbid dropping `acc + 0.0` (signed zeros), so a zero-valued term
// would still cost an add, while a constant false branch is simply dead code.

#include <cmath>
#include <utility>

#include "otinum/detail/kokkos_compat.hpp"
#include "otinum/detail/multi_index.hpp" // product_term

namespace oti::detail {

// Results are built in local arrays in which every slot is written exactly
// once and then handed to T::from_coeffs. Zero-initializing an object and
// overwriting it makes GCC emit `rep stos` for the zero fill, which has a large
// fixed startup cost on current x86 cores and dominated small shapes.

template <class T>
using coeff_array = array<typename T::coeff_type, T::ncoeffs>;

// One product term as compile-time integer constants. The unrolled folds read
// each term's indices from here instead of through std::array::operator[]:
// every operator[] in a fold element is an overloaded call GCC must resolve
// per term (the leading compile cost of the folds), while a static constexpr
// int is a plain constant. Unlike a constexpr pointer into the table, this
// never takes the address of a host-side static, so it stays valid in CUDA
// device code (NVCC rejects such addresses as "undefined in device code").
// Each (table, term) instantiation is shared by every fold that reads it.
template <class Table, int P>
struct term_by_output {
    static constexpr int lhs = Table::product_terms_by_output[P].lhs;
    static constexpr int rhs = Table::product_terms_by_output[P].rhs;
};

template <class Table, int P>
struct term_flat {
    static constexpr int lhs = Table::product_terms[P].lhs;
    static constexpr int rhs = Table::product_terms[P].rhs;
    static constexpr int out = Table::product_terms[P].out;
};

// ---- division: solve b * q = a in one pass ---------------------------------

// Sum of b[lhs] * q[rhs] over the terms of OUT, except (0, OUT), which carries
// the unknown q[OUT].
template <class T, int OUT, std::size_t... Q>
OTI_CONSTEXPR_FUNCTION typename T::coeff_type
table_divide_known(T const& b, coeff_array<T> const& q, std::index_sequence<Q...>) noexcept
{
    // Compile-time term constants, raw coefficient pointers (see table_sum_r1_impl).
    using tb = typename T::table_type;
    constexpr int begin = tb::product_offset[OUT];
    typename T::coeff_type const* pb = b.data().data();
    typename T::coeff_type const* pq = q.data();
    typename T::coeff_type acc(0);
    ((term_by_output<tb, begin + int(Q)>::lhs == 0 && term_by_output<tb, begin + int(Q)>::rhs == OUT
          ? void()
          : void(acc += pb[term_by_output<tb, begin + int(Q)>::lhs] *
                        pq[term_by_output<tb, begin + int(Q)>::rhs])),
     ...);
    return acc;
}

// q[k] = (a[k] - known(k)) * r, r = 1 / b0, for k = 1.. in graded order; the
// comma fold is sequenced left to right, so every q[k] needed by a higher order
// is ready. Multiplying by the shared reciprocal keeps divisions out of the
// dependency chain (one division per coefficient made small shapes slower).
template <class T, std::size_t... K>
OTI_CONSTEXPR_FUNCTION void table_divide_solve(coeff_array<T>& q, T const& a, T const& b,
                                               typename T::coeff_type r,
                                               std::index_sequence<K...>) noexcept
{
    using tb = typename T::table_type;
    ((q[K + 1] =
          (a[int(K) + 1] -
           table_divide_known<T, int(K) + 1>(
               b, q,
               std::make_index_sequence<tb::product_offset[K + 2] - tb::product_offset[K + 1]>{})) *
          r),
     ...);
}

// a / b in one pass (about the cost of one product), instead of inv(b) followed
// by a product. A divisor with a non-finite reciprocal keeps the scalar quotient
// and marks every derivative NaN (the library's singular-point contract).
template <class T>
OTI_FUNCTION T table_divide(T const& a, T const& b) noexcept
{
    using Coeff = typename T::coeff_type;
    coeff_array<T> q; // every slot is written below
    q[0] = a[0] / b[0]; // exact quotient: bit-identical to the double computation
    if constexpr (T::ncoeffs > 1) {
        Coeff const r = Coeff(1) / b[0];
        if (!oti_isfinite(r)) {
            for (int i = 1; i < T::ncoeffs; ++i) {
                q[static_cast<std::size_t>(i)] = static_cast<Coeff>(NAN);
            }
            return T::from_coeffs(q);
        }
        table_divide_solve(q, a, b, r, std::make_index_sequence<T::ncoeffs - 1>{});
    }
    return T::from_coeffs(q);
}

// ---- scalar-function composition (fallback): f(a + h) = sum_k t[k] h^k ---------
//
// Master's single-body power chain, generic over the table: h^k = h^(k-1) * h is
// one fold over every output (a runtime check keeps only outputs of order >= k)
// reused for every k, so compile cost does not grow with N. Functions with an
// ODE recurrence (below) use that instead; this path serves the rest and the
// edge cases where a recurrence would leave its domain.

// One output of hk * h, skipping the term with h's (zero) real part.
template <class T, int OUT, std::size_t... Q>
OTI_CONSTEXPR_FUNCTION typename T::coeff_type
table_nilpotent_output(coeff_array<T> const& hk, T const& value, std::index_sequence<Q...>) noexcept
{
    // Compile-time term constants, raw coefficient pointers (see table_sum_r1_impl).
    using tb = typename T::table_type;
    constexpr int begin = tb::product_offset[OUT];
    typename T::coeff_type const* ph = hk.data();
    typename T::coeff_type const* pv = value.data().data();
    typename T::coeff_type acc(0);
    ((term_by_output<tb, begin + int(Q)>::rhs == 0
          ? void()
          : void(acc += ph[term_by_output<tb, begin + int(Q)>::lhs] *
                        pv[term_by_output<tb, begin + int(Q)>::rhs])),
     ...);
    return acc;
}

template <class T, std::size_t... OUT>
OTI_FUNCTION void table_nilpotent_step(coeff_array<T>& next, coeff_array<T> const& hk,
                                       T const& value, int k, std::index_sequence<OUT...>) noexcept
{
    using tb = typename T::table_type;
    ((next[OUT] = tb::order_of[OUT] >= k
                      ? table_nilpotent_output<T, int(OUT)>(
                            hk, value,
                            std::make_index_sequence<tb::product_offset[OUT + 1] - tb::product_offset[OUT]>{})
                      : typename T::coeff_type(0)),
     ...);
}

// t[k] = f^(k)(a) / k!. Singular-point contract: any non-finite t[k] gives the
// scalar value t[0] with NaN derivatives.
template <class T>
OTI_FUNCTION T table_apply_scalar(array<typename T::coeff_type, T::order + 1> const& t,
                                  T const& value) noexcept
{
    using Coeff = typename T::coeff_type;
    constexpr int N = T::order;

    bool singular = false;
    for (int k = 0; k <= N; ++k) {
        if (!oti_isfinite(t[static_cast<std::size_t>(k)])) {
            singular = true;
        }
    }
    coeff_array<T> out; // every slot is written below
    out[0] = t[0];
    if (singular) {
        for (int i = 1; i < T::ncoeffs; ++i) {
            out[static_cast<std::size_t>(i)] = static_cast<Coeff>(NAN);
        }
        return T::from_coeffs(out);
    }

    if constexpr (N > 0) {
        coeff_array<T> hk; // h^1 = value without its real part
        hk[0] = Coeff(0);
        for (int i = 1; i < T::ncoeffs; ++i) {
            hk[static_cast<std::size_t>(i)] = value[i];
            out[static_cast<std::size_t>(i)] = t[1] * value[i];
        }
        for (int k = 2; k <= N; ++k) {
            coeff_array<T> next;
            table_nilpotent_step<T>(next, hk, value, k, std::make_index_sequence<T::ncoeffs>{});
            Coeff const tk = t[static_cast<std::size_t>(k)];
            if (tk != Coeff(0)) {
                for (int i = 1; i < T::ncoeffs; ++i) {
                    out[static_cast<std::size_t>(i)] += tk * next[static_cast<std::size_t>(i)];
                }
            }
            hk = next;
        }
    }
    return T::from_coeffs(out);
}

// ---- ODE recurrences ------------------------------------------------------------
//
// With the Euler operator E (scale each coefficient by its total order d), a
// function satisfying a simple ODE gets a one-pass solve in graded order. Each
// output sums its known terms in a register over the existing by-output tables
// (the division's shape), so the cost is about one product per pass and the
// compile cost does not grow with N.
//   exp:     E(y) = y E(u)            y[i] = (1/d_i) sum_{r>=1} y[l] w[r]
//   log:     u E(y) = E(u)            y[i] = (u[i] - (1/d_i) sum_{l,r>=1} u[l] z[r]) / u0
//   pow:     u E(y) = p y E(u)        z[i] = (p sum_{r>=1} y[l] w[r] - sum_{l,r>=1} u[l] z[r]) / u0
//   sin/cos: E(s) = c E(u), E(c) = -s E(u)
// with w = E(u), z = E(y), and (l, r) the product terms of output i. Every value
// read on the right has lower order than i, so it is already known.

// w = E(u). Literal indices only (device-clean); w[0] is never read.
template <class T, std::size_t... I>
OTI_FUNCTION void table_euler_into(coeff_array<T>& w, T const& u, std::index_sequence<I...>) noexcept
{
    using tb = typename T::table_type;
    ((w[I] = static_cast<typename T::coeff_type>(tb::order_of[I]) * u[int(I)]), ...);
}

template <class T, int OUT>
OTI_FUNCTION constexpr typename T::coeff_type table_inv_order() noexcept
{
    using Coeff = typename T::coeff_type;
    return Coeff(1) / Coeff(T::table_type::order_of[OUT]);
}

// Every recurrence below is built from ONE sum,
//   sum<OUT>(a, b) = sum over the terms (l, r) -> OUT with r >= 1 of a[l] * b[r],
// so a translation unit that uses several functions instantiates it once per
// output. (Separate helper variants per function made function-heavy TUs
// compile 2-3x slower than master; the cost was front-end constant evaluation
// and overload resolution, not optimization.) Sums of the form
// "l >= 1 and r >= 1" reuse it by zeroing b[OUT] before the output is solved:
// the only extra term, a[0] * b[OUT], then adds exactly zero.
template <class T, int OUT, std::size_t... Q>
OTI_CONSTEXPR_FUNCTION typename T::coeff_type
table_sum_r1_impl(coeff_array<T> const& a, coeff_array<T> const& b, std::index_sequence<Q...>) noexcept
{
    // Term indices as compile-time constants (term_by_output), coefficients
    // through raw pointers: no overloaded operator[] per term.
    using tb = typename T::table_type;
    constexpr int begin = tb::product_offset[OUT];
    typename T::coeff_type const* pa = a.data();
    typename T::coeff_type const* pb = b.data();
    typename T::coeff_type acc(0);
    ((term_by_output<tb, begin + int(Q)>::rhs == 0
          ? void()
          : void(acc += pa[term_by_output<tb, begin + int(Q)>::lhs] *
                        pb[term_by_output<tb, begin + int(Q)>::rhs])),
     ...);
    return acc;
}

template <class T, int OUT>
OTI_FUNCTION constexpr typename T::coeff_type table_order() noexcept
{
    return static_cast<typename T::coeff_type>(T::table_type::order_of[OUT]);
}

// A zeroed sum (the l >= 1, r >= 1 part, see above) is empty for a first-order
// output, so those outputs skip it: its one remaining term, a[0] * 0, would
// still cost a multiply-add (a[0] may be inf or NaN, so the compiler cannot drop
// it), and at order 1 that is the whole sum. A constant condition, so the other
// branch is dead code.
template <class T, int OUT>
OTI_FUNCTION constexpr bool table_first_order() noexcept
{
    return T::table_type::order_of[OUT] == 1;
}

// -- exp: y[i] = sum(y, w) / d_i
template <class T, std::size_t... K>
OTI_FUNCTION void table_exp_solve(coeff_array<T>& y, coeff_array<T> const& w,
                                  std::index_sequence<K...>) noexcept
{
    ((y[K + 1] = table_sum_r1_impl<T, int(K) + 1>(y, w, std::make_index_sequence<T::table_type::product_offset[K + 2] - T::table_type::product_offset[K + 1]>{}) * table_inv_order<T, int(K) + 1>()), ...);
}

// y0 = exp(u0), finite.
template <class T>
OTI_FUNCTION T table_exp_recurrence(T const& value, typename T::coeff_type y0) noexcept
{
    coeff_array<T> y; // every slot is written below
    y[0] = y0;
    if constexpr (T::ncoeffs > 1) {
        coeff_array<T> w;
        table_euler_into<T>(w, value, std::make_index_sequence<T::ncoeffs>{});
        table_exp_solve<T>(y, w, std::make_index_sequence<T::ncoeffs - 1>{});
    }
    return T::from_coeffs(y);
}

// exp(s u) with y0 = exp(s u0) finite: E(s u) = s E(u) (exp2 passes s = ln 2).
template <class T>
OTI_FUNCTION T table_exp_recurrence(T const& value, typename T::coeff_type y0,
                                    typename T::coeff_type s) noexcept
{
    coeff_array<T> y; // every slot is written below
    y[0] = y0;
    if constexpr (T::ncoeffs > 1) {
        coeff_array<T> w;
        table_euler_into<T>(w, value, std::make_index_sequence<T::ncoeffs>{});
        for (int i = 1; i < T::ncoeffs; ++i) {
            w[static_cast<std::size_t>(i)] *= s;
        }
        table_exp_solve<T>(y, w, std::make_index_sequence<T::ncoeffs - 1>{});
    } else {
        (void)s;
    }
    return T::from_coeffs(y);
}

// -- log in base b (s = 1 / ln b; s = 1 for log): u E(y) = s E(u), so
//    y[i] = (s u[i] - sum(u, z) / d_i) / u0, z = E(y) filled alongside.
template <class T, std::size_t... K>
OTI_FUNCTION void table_log_solve(coeff_array<T>& y, coeff_array<T>& z, coeff_array<T> const& u,
                                  typename T::coeff_type r, typename T::coeff_type s,
                                  std::index_sequence<K...>) noexcept
{
    using Coeff = typename T::coeff_type;
    ((z[K + 1] = Coeff(0),
      y[K + 1] = (s * u[K + 1] - (table_first_order<T, int(K) + 1>() ? Coeff(0) : table_sum_r1_impl<T, int(K) + 1>(u, z, std::make_index_sequence<T::table_type::product_offset[K + 2] - T::table_type::product_offset[K + 1]>{})) * table_inv_order<T, int(K) + 1>()) * r,
      z[K + 1] = table_order<T, int(K) + 1>() * y[K + 1]),
     ...);
}

// y0 = log_b(u0), with u0 > 0 finite; s = 1 / ln b (1 for the natural log).
template <class T>
OTI_FUNCTION T table_log_recurrence(T const& value, typename T::coeff_type y0,
                                    typename T::coeff_type s = typename T::coeff_type(1)) noexcept
{
    using Coeff = typename T::coeff_type;
    coeff_array<T> y; // every slot is written below
    y[0] = y0;
    if constexpr (T::ncoeffs > 1) {
        coeff_array<T> z; // z = E(y), filled alongside y
        z[0] = Coeff(0);
        table_log_solve<T>(y, z, value.data(), Coeff(1) / value[0], s,
                           std::make_index_sequence<T::ncoeffs - 1>{});
    } else {
        (void)s;
    }
    return T::from_coeffs(y);
}

// -- pow (scalar exponent; also cbrt with p = 1/3 on the real branch):
//    z[i] = (p sum(y, w) - sum(u, z)) / u0, y[i] = z[i] / d_i
template <class T, std::size_t... K>
OTI_FUNCTION void table_pow_solve(coeff_array<T>& y, coeff_array<T>& z, coeff_array<T> const& u,
                                  coeff_array<T> const& w, [[maybe_unused]] typename T::coeff_type p,
                                  [[maybe_unused]] typename T::coeff_type r,
                                  std::index_sequence<K...>) noexcept
{
    using Coeff = typename T::coeff_type;
    ((z[K + 1] = Coeff(0),
      z[K + 1] = (p * table_sum_r1_impl<T, int(K) + 1>(y, w, std::make_index_sequence<T::table_type::product_offset[K + 2] - T::table_type::product_offset[K + 1]>{}) - (table_first_order<T, int(K) + 1>() ? Coeff(0) : table_sum_r1_impl<T, int(K) + 1>(u, z, std::make_index_sequence<T::table_type::product_offset[K + 2] - T::table_type::product_offset[K + 1]>{}))) * r,
      y[K + 1] = z[K + 1] * table_inv_order<T, int(K) + 1>()),
     ...);
}

// y0 = u0^p on the intended real branch, with u0 != 0 and both finite.
template <class T>
OTI_FUNCTION T table_pow_recurrence(T const& value, typename T::coeff_type p,
                                    typename T::coeff_type y0) noexcept
{
    using Coeff = typename T::coeff_type;
    (void)p; // unused when the order is 0
    coeff_array<T> y; // every slot is written below
    y[0] = y0;
    if constexpr (T::ncoeffs > 1) {
        coeff_array<T> w;
        table_euler_into<T>(w, value, std::make_index_sequence<T::ncoeffs>{});
        coeff_array<T> z; // z = E(y), filled alongside y
        z[0] = Coeff(0);
        table_pow_solve<T>(y, z, value.data(), w, p, Coeff(1) / value[0],
                           std::make_index_sequence<T::ncoeffs - 1>{});
    }
    return T::from_coeffs(y);
}

// -- sin and cos together: s[i] = sum(c, w) / d_i, c[i] = kappa sum(s, w) / d_i,
//    kappa = -1. With kappa = +1 the same pair is sinh and cosh.
template <class T, std::size_t... K>
OTI_FUNCTION void table_sincos_solve(coeff_array<T>& s, coeff_array<T>& c, coeff_array<T> const& w,
                                     typename T::coeff_type kappa,
                                     std::index_sequence<K...>) noexcept
{
    ((s[K + 1] = table_sum_r1_impl<T, int(K) + 1>(c, w, std::make_index_sequence<T::table_type::product_offset[K + 2] - T::table_type::product_offset[K + 1]>{}) * table_inv_order<T, int(K) + 1>(),
      c[K + 1] = kappa * table_sum_r1_impl<T, int(K) + 1>(s, w, std::make_index_sequence<T::table_type::product_offset[K + 2] - T::table_type::product_offset[K + 1]>{}) * table_inv_order<T, int(K) + 1>()),
     ...);
}

// s0 = sin(u0), c0 = cos(u0) (kappa = -1), or s0 = sinh(u0), c0 = cosh(u0)
// (kappa = +1); all finite.
template <class T>
OTI_FUNCTION void table_sincos_recurrence(T const& value, typename T::coeff_type s0,
                                          typename T::coeff_type c0, T& sin_out, T& cos_out,
                                          typename T::coeff_type kappa) noexcept
{
    coeff_array<T> s; // every slot is written below
    coeff_array<T> c;
    s[0] = s0;
    c[0] = c0;
    if constexpr (T::ncoeffs > 1) {
        coeff_array<T> w;
        table_euler_into<T>(w, value, std::make_index_sequence<T::ncoeffs>{});
        table_sincos_solve<T>(s, c, w, kappa, std::make_index_sequence<T::ncoeffs - 1>{});
    } else {
        (void)kappa;
    }
    sin_out = T::from_coeffs(s);
    cos_out = T::from_coeffs(c);
}

// The terms of output OUT, as the index sequence table_sum_r1_impl expands.
template <class T, int OUT>
using table_output_terms =
    std::make_index_sequence<T::table_type::product_offset[OUT + 1] - T::table_type::product_offset[OUT]>;

// An auxiliary series (q, g or e below) is only read at orders below the one
// being solved, so its top-order coefficients are never needed. The top order
// holds the most outputs, so skipping them saves a large share of that sum.
template <class T, int OUT>
OTI_FUNCTION constexpr bool table_below_top() noexcept
{
    return T::table_type::order_of[OUT] < T::order;
}

// -- sqrt: y^2 = u gives 2 y0 y[i] = u[i] - sum_{l,r>=1} y[l] y[r], one sum per
//    output. Zeroing y[i] first turns sum(y, y) into exactly that sum.
template <class T, std::size_t... K>
OTI_FUNCTION void table_sqrt_solve(coeff_array<T>& y, coeff_array<T> const& u,
                                   typename T::coeff_type r, std::index_sequence<K...>) noexcept
{
    using Coeff = typename T::coeff_type;
    ((y[K + 1] = Coeff(0),
      y[K + 1] = (u[K + 1] - (table_first_order<T, int(K) + 1>() ? Coeff(0) : table_sum_r1_impl<T, int(K) + 1>(y, y, table_output_terms<T, int(K) + 1>{}))) * r),
     ...);
}

// y0 = sqrt(u0) > 0, finite.
template <class T>
OTI_FUNCTION T table_sqrt_recurrence(T const& value, typename T::coeff_type y0) noexcept
{
    using Coeff = typename T::coeff_type;
    coeff_array<T> y; // every slot is written below
    y[0] = y0;
    if constexpr (T::ncoeffs > 1) {
        table_sqrt_solve<T>(y, value.data(), Coeff(1) / (Coeff(2) * y0),
                            std::make_index_sequence<T::ncoeffs - 1>{});
    }
    return T::from_coeffs(y);
}

// -- hypot: r^2 = x^2 + y^2 [+ z^2] gives r E(r) = q with q = x E(x) + y E(y)
//    [+ z E(z)]. Solving that instead of taking sqrt of the sum of squares forms
//    no squares of the real parts, so the dynamic range is |x0| times a seed
//    rather than x0^2 and every finite magnitude works without scaling.
//    z[i] = (q[i] - sum(r, z)) / r0 with z[i] zeroed first, r[i] = z[i] / d_i.
template <class T, std::size_t... K>
OTI_FUNCTION void table_hypot_solve(coeff_array<T>& r, coeff_array<T>& z, coeff_array<T> const& q,
                                    typename T::coeff_type inv_r0,
                                    std::index_sequence<K...>) noexcept
{
    using Coeff = typename T::coeff_type;
    ((z[K + 1] = Coeff(0),
      z[K + 1] = (q[K + 1] - (table_first_order<T, int(K) + 1>() ? Coeff(0) : table_sum_r1_impl<T, int(K) + 1>(r, z, table_output_terms<T, int(K) + 1>{}))) * inv_r0,
      r[K + 1] = z[K + 1] * table_inv_order<T, int(K) + 1>()),
     ...);
}

// q = sum of x E(x) over the arguments (its real part is not read), r0 the
// scalar hypot, finite and > 0.
template <class T>
OTI_FUNCTION T table_hypot_recurrence(T const& q, typename T::coeff_type r0) noexcept
{
    using Coeff = typename T::coeff_type;
    coeff_array<T> r; // every slot is written below
    r[0] = r0;
    if constexpr (T::ncoeffs > 1) {
        coeff_array<T> z; // z = E(r)
        z[0] = Coeff(0);
        table_hypot_solve<T>(r, z, q.data(), Coeff(1) / r0,
                             std::make_index_sequence<T::ncoeffs - 1>{});
    } else {
        (void)q;
    }
    return T::from_coeffs(r);
}

// E(x) as a number of the same type (its real part is 0).
template <class T>
OTI_FUNCTION T table_euler(T const& x) noexcept
{
    coeff_array<T> w;
    table_euler_into<T>(w, x, std::make_index_sequence<T::ncoeffs>{});
    w[0] = typename T::coeff_type(0);
    return T::from_coeffs(w);
}

// -- tan and tanh (Riccati): t' = 1 + kappa t^2, kappa = +1 (tan) or -1 (tanh).
//    With q = 1 + kappa t^2, E(t) = q E(u):
//    t[i] = sum(q, w) / d_i,  q[i] = kappa (sum(t, t) + t0 t[i])
//    since (t * t)[i] = sum(t, t) + t[i] t0 (the one term with r = 0).
template <class T, std::size_t... K>
OTI_FUNCTION void table_riccati_solve(coeff_array<T>& t, coeff_array<T>& q, coeff_array<T> const& w,
                                      typename T::coeff_type kappa,
                                      std::index_sequence<K...>) noexcept
{
    ((t[K + 1] = table_sum_r1_impl<T, int(K) + 1>(q, w, table_output_terms<T, int(K) + 1>{}) * table_inv_order<T, int(K) + 1>(),
      table_below_top<T, int(K) + 1>()
          ? void(q[K + 1] = kappa * (table_sum_r1_impl<T, int(K) + 1>(t, t, table_output_terms<T, int(K) + 1>{}) + t[0] * t[K + 1]))
          : void()),
     ...);
}

// t0 = tan(u0) or tanh(u0) and q0 = 1 + kappa t0^2 (for tanh, sech^2(u0)
// computed directly, so nothing cancels for large |u0|); all finite.
template <class T>
OTI_FUNCTION T table_riccati_recurrence(T const& value, typename T::coeff_type t0,
                                        typename T::coeff_type q0,
                                        typename T::coeff_type kappa) noexcept
{
    coeff_array<T> t; // every slot is written below
    t[0] = t0;
    if constexpr (T::ncoeffs > 1) {
        coeff_array<T> w;
        table_euler_into<T>(w, value, std::make_index_sequence<T::ncoeffs>{});
        coeff_array<T> q; // q = 1 + kappa t^2; top order never written or read
        q[0] = q0;
        table_riccati_solve<T>(t, q, w, kappa, std::make_index_sequence<T::ncoeffs - 1>{});
    } else {
        (void)q0;
        (void)kappa;
    }
    return T::from_coeffs(t);
}

// -- atan and atanh: g = 1 + kappa u^2 (kappa = +1 atan, -1 atanh), g E(y) = E(u):
//    z[i] = (w[i] - sum(g, z)) / g0 with z[i] zeroed first, y[i] = z[i] / d_i,
//    g[i] = kappa (sum(u, u) + u0 u[i]),   z = E(y).
template <class T, std::size_t... K>
OTI_FUNCTION void table_atan_solve(coeff_array<T>& y, coeff_array<T>& z, coeff_array<T>& g,
                                   coeff_array<T> const& u, coeff_array<T> const& w,
                                   typename T::coeff_type kappa, typename T::coeff_type r,
                                   std::index_sequence<K...>) noexcept
{
    using Coeff = typename T::coeff_type;
    ((z[K + 1] = Coeff(0),
      z[K + 1] = (w[K + 1] - (table_first_order<T, int(K) + 1>() ? Coeff(0) : table_sum_r1_impl<T, int(K) + 1>(g, z, table_output_terms<T, int(K) + 1>{}))) * r,
      y[K + 1] = z[K + 1] * table_inv_order<T, int(K) + 1>(),
      table_below_top<T, int(K) + 1>()
          ? void(g[K + 1] = kappa * (table_sum_r1_impl<T, int(K) + 1>(u, u, table_output_terms<T, int(K) + 1>{}) + u[0] * u[K + 1]))
          : void()),
     ...);
}

// y0 = atan(u0) or atanh(u0), g0 = 1 + kappa u0^2 > 0; all finite.
template <class T>
OTI_FUNCTION T table_atan_recurrence(T const& value, typename T::coeff_type y0,
                                     typename T::coeff_type g0,
                                     typename T::coeff_type kappa) noexcept
{
    using Coeff = typename T::coeff_type;
    coeff_array<T> y; // every slot is written below
    y[0] = y0;
    if constexpr (T::ncoeffs > 1) {
        coeff_array<T> w;
        table_euler_into<T>(w, value, std::make_index_sequence<T::ncoeffs>{});
        coeff_array<T> z; // z = E(y)
        z[0] = Coeff(0);
        coeff_array<T> g; // top order never written or read
        g[0] = g0;
        table_atan_solve<T>(y, z, g, value.data(), w, kappa, Coeff(1) / g0,
                            std::make_index_sequence<T::ncoeffs - 1>{});
    } else {
        (void)g0;
        (void)kappa;
    }
    return T::from_coeffs(y);
}

// -- asin, acos, asinh, acosh. With g the companion of y (cos y, sin y, cosh y,
//    sinh y), u and g satisfy g E(y) = sigma E(u) and E(g) = kappa u E(y):
//      asin (+1, -1), acos (-1, +1), asinh and acosh (+1, +1).
//    z[i] = (sigma w[i] - sum(g, z)) / g0 with z[i] zeroed first,
//    y[i] = z[i] / d_i,  g[i] = kappa sum(u, z) / d_i,   z = E(y).
//    So g = sqrt(1 -+ u^2) is solved alongside y instead of built first.
template <class T, std::size_t... K>
OTI_FUNCTION void table_arc_solve(coeff_array<T>& y, coeff_array<T>& z, coeff_array<T>& g,
                                  coeff_array<T> const& u, coeff_array<T> const& w,
                                  typename T::coeff_type sigma, typename T::coeff_type kappa,
                                  typename T::coeff_type r, std::index_sequence<K...>) noexcept
{
    using Coeff = typename T::coeff_type;
    ((z[K + 1] = Coeff(0),
      z[K + 1] = (sigma * w[K + 1] - (table_first_order<T, int(K) + 1>() ? Coeff(0) : table_sum_r1_impl<T, int(K) + 1>(g, z, table_output_terms<T, int(K) + 1>{}))) * r,
      y[K + 1] = z[K + 1] * table_inv_order<T, int(K) + 1>(),
      table_below_top<T, int(K) + 1>()
          ? void(g[K + 1] = kappa * table_sum_r1_impl<T, int(K) + 1>(u, z, table_output_terms<T, int(K) + 1>{}) * table_inv_order<T, int(K) + 1>())
          : void()),
     ...);
}

// y0 = f(u0), g0 = the companion at u0 (> 0); all finite.
template <class T>
OTI_FUNCTION T table_arc_recurrence(T const& value, typename T::coeff_type y0,
                                    typename T::coeff_type g0, typename T::coeff_type sigma,
                                    typename T::coeff_type kappa) noexcept
{
    using Coeff = typename T::coeff_type;
    coeff_array<T> y; // every slot is written below
    y[0] = y0;
    if constexpr (T::ncoeffs > 1) {
        coeff_array<T> w;
        table_euler_into<T>(w, value, std::make_index_sequence<T::ncoeffs>{});
        coeff_array<T> z; // z = E(y)
        z[0] = Coeff(0);
        coeff_array<T> g; // top order never written or read
        g[0] = g0;
        table_arc_solve<T>(y, z, g, value.data(), w, sigma, kappa, Coeff(1) / g0,
                           std::make_index_sequence<T::ncoeffs - 1>{});
    } else {
        (void)g0;
        (void)sigma;
        (void)kappa;
    }
    return T::from_coeffs(y);
}

// -- erf and erfc: E(y) = e E(u) with e = a exp(-u^2), a = +-2/sqrt(pi) (the
//    constant folded into the seed, not applied per output). E(e) = -2 u e E(u)
//    = -2 u E(y), so
//    z[i] = sum(e, w), y[i] = z[i] / d_i, e[i] = -2 sum(u, z) / d_i.
template <class T, std::size_t... K>
OTI_FUNCTION void table_erf_solve(coeff_array<T>& y, coeff_array<T>& z, coeff_array<T>& e,
                                  coeff_array<T> const& u, coeff_array<T> const& w,
                                  std::index_sequence<K...>) noexcept
{
    using Coeff = typename T::coeff_type;
    ((z[K + 1] = table_sum_r1_impl<T, int(K) + 1>(e, w, table_output_terms<T, int(K) + 1>{}),
      y[K + 1] = z[K + 1] * table_inv_order<T, int(K) + 1>(),
      table_below_top<T, int(K) + 1>()
          ? void(e[K + 1] = Coeff(-2) * table_sum_r1_impl<T, int(K) + 1>(u, z, table_output_terms<T, int(K) + 1>{}) * table_inv_order<T, int(K) + 1>())
          : void()),
     ...);
}

// y0 = erf(u0) or erfc(u0), e0 = +-(2/sqrt(pi)) exp(-u0^2); all finite.
template <class T>
OTI_FUNCTION T table_erf_recurrence(T const& value, typename T::coeff_type y0,
                                    typename T::coeff_type e0) noexcept
{
    using Coeff = typename T::coeff_type;
    coeff_array<T> y; // every slot is written below
    y[0] = y0;
    if constexpr (T::ncoeffs > 1) {
        coeff_array<T> w;
        table_euler_into<T>(w, value, std::make_index_sequence<T::ncoeffs>{});
        coeff_array<T> z; // z = E(y)
        z[0] = Coeff(0);
        coeff_array<T> e; // top order never written or read
        e[0] = e0;
        table_erf_solve<T>(y, z, e, value.data(), w, std::make_index_sequence<T::ncoeffs - 1>{});
    } else {
        (void)e0;
    }
    return T::from_coeffs(y);
}

} // namespace oti::detail
