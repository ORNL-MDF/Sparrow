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

// The by-output tables flattened once into built-in arrays. The folds below
// read several table entries per product term; through std::array::operator[]
// every read is an overloaded call that GCC must resolve and constant-evaluate,
// which made compile-time evaluation dominate (measured 6.3 s of constant
// evaluation and 4.4 s of overload resolution against 0.7 s for master on a
// <4,4> translation unit). Built-in subscripts need neither and fold to the
// same literal offsets.
template <class Table, class Products, class Coeffs, class Offsets>
struct raw_tables_impl;

template <class Table, std::size_t... P, std::size_t... C, std::size_t... O>
struct raw_tables_impl<Table, std::index_sequence<P...>, std::index_sequence<C...>,
                       std::index_sequence<O...>> {
    static constexpr int lhs[sizeof...(P)] = {Table::product_terms_by_output[P].lhs...};
    static constexpr int rhs[sizeof...(P)] = {Table::product_terms_by_output[P].rhs...};
    static constexpr int order[sizeof...(C)] = {Table::order_of[C]...};
    static constexpr int offset[sizeof...(O)] = {Table::product_offset[O]...};
};

template <class Table>
using raw_tables =
    raw_tables_impl<Table, std::make_index_sequence<Table::nproducts>,
                    std::make_index_sequence<Table::ncoeffs>,
                    std::make_index_sequence<Table::ncoeffs + 1>>;

// ---- division: solve b * q = a in one pass ---------------------------------

// Sum of b[lhs] * q[rhs] over the terms of OUT, except (0, OUT), which carries
// the unknown q[OUT].
template <class T, int OUT, std::size_t... Q>
OTI_CONSTEXPR_FUNCTION typename T::coeff_type
table_divide_known(T const& b, coeff_array<T> const& q, std::index_sequence<Q...>) noexcept
{
    using tb = typename T::table_type;
    using rt = raw_tables<tb>;
    constexpr int begin = rt::offset[OUT];
    typename T::coeff_type acc(0);
    ((rt::lhs[begin + Q] == 0 &&
              rt::rhs[begin + Q] == OUT
          ? void()
          : void(acc += b[rt::lhs[begin + Q]] *
                        q[static_cast<std::size_t>(rt::rhs[begin + Q])])),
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
    using rt = raw_tables<tb>;
    ((q[K + 1] =
          (a[int(K) + 1] -
           table_divide_known<T, int(K) + 1>(
               b, q,
               std::make_index_sequence<rt::offset[K + 2] - rt::offset[K + 1]>{})) *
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
    using tb = typename T::table_type;
    using rt = raw_tables<tb>;
    constexpr int begin = rt::offset[OUT];
    typename T::coeff_type acc(0);
    ((rt::rhs[begin + Q] == 0
          ? void()
          : void(acc += hk[static_cast<std::size_t>(rt::lhs[begin + Q])] *
                        value[rt::rhs[begin + Q]])),
     ...);
    return acc;
}

template <class T, std::size_t... OUT>
OTI_FUNCTION void table_nilpotent_step(coeff_array<T>& next, coeff_array<T> const& hk,
                                       T const& value, int k, std::index_sequence<OUT...>) noexcept
{
    using tb = typename T::table_type;
    using rt = raw_tables<tb>;
    ((next[OUT] = rt::order[OUT] >= k
                      ? table_nilpotent_output<T, int(OUT)>(
                            hk, value,
                            std::make_index_sequence<rt::offset[OUT + 1] - rt::offset[OUT]>{})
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
    using rt = raw_tables<tb>;
    ((w[I] = static_cast<typename T::coeff_type>(rt::order[I]) * u[int(I)]), ...);
}

template <class T, int OUT>
OTI_FUNCTION constexpr typename T::coeff_type table_inv_order() noexcept
{
    using Coeff = typename T::coeff_type;
    return Coeff(1) / Coeff(raw_tables<typename T::table_type>::order[OUT]);
}

// -- exp
template <class T, int OUT, std::size_t... Q>
OTI_CONSTEXPR_FUNCTION typename T::coeff_type
table_exp_known(coeff_array<T> const& y, coeff_array<T> const& w, std::index_sequence<Q...>) noexcept
{
    using tb = typename T::table_type;
    using rt = raw_tables<tb>;
    constexpr int begin = rt::offset[OUT];
    typename T::coeff_type acc(0);
    ((rt::rhs[begin + Q] == 0
          ? void()
          : void(acc += y[static_cast<std::size_t>(rt::lhs[begin + Q])] *
                        w[static_cast<std::size_t>(rt::rhs[begin + Q])])),
     ...);
    return acc;
}

template <class T, std::size_t... K>
OTI_CONSTEXPR_FUNCTION void table_exp_solve(coeff_array<T>& y, coeff_array<T> const& w,
                                            std::index_sequence<K...>) noexcept
{
    using tb = typename T::table_type;
    using rt = raw_tables<tb>;
    ((y[K + 1] = table_exp_known<T, int(K) + 1>(
                     y, w,
                     std::make_index_sequence<rt::offset[K + 2] - rt::offset[K + 1]>{}) *
                 table_inv_order<T, int(K) + 1>()),
     ...);
}

// y0 = exp(u0), finite. Returns the full exp.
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

// -- log
template <class T, int OUT, std::size_t... Q>
OTI_CONSTEXPR_FUNCTION typename T::coeff_type
table_log_known(T const& u, coeff_array<T> const& z, std::index_sequence<Q...>) noexcept
{
    using tb = typename T::table_type;
    using rt = raw_tables<tb>;
    constexpr int begin = rt::offset[OUT];
    typename T::coeff_type acc(0);
    ((rt::lhs[begin + Q] == 0 ||
              rt::rhs[begin + Q] == 0
          ? void()
          : void(acc += u[rt::lhs[begin + Q]] *
                        z[static_cast<std::size_t>(rt::rhs[begin + Q])])),
     ...);
    return acc;
}

template <class T, int OUT>
OTI_FUNCTION void table_log_step(coeff_array<T>& y, coeff_array<T>& z, T const& u,
                                 typename T::coeff_type r) noexcept
{
    using tb = typename T::table_type;
    using rt = raw_tables<tb>;
    using Coeff = typename T::coeff_type;
    Coeff const known = table_log_known<T, OUT>(
        u, z, std::make_index_sequence<rt::offset[OUT + 1] - rt::offset[OUT]>{});
    Coeff const yi = (u[OUT] - known * table_inv_order<T, OUT>()) * r;
    y[OUT] = yi;
    z[OUT] = static_cast<Coeff>(rt::order[OUT]) * yi;
}

template <class T, std::size_t... K>
OTI_FUNCTION void table_log_solve(coeff_array<T>& y, coeff_array<T>& z, T const& u,
                                  typename T::coeff_type r, std::index_sequence<K...>) noexcept
{
    (table_log_step<T, int(K) + 1>(y, z, u, r), ...);
}

// y0 = log(u0), with u0 > 0 finite. Returns the full log.
template <class T>
OTI_FUNCTION T table_log_recurrence(T const& value, typename T::coeff_type y0) noexcept
{
    using Coeff = typename T::coeff_type;
    coeff_array<T> y; // every slot is written below
    y[0] = y0;
    if constexpr (T::ncoeffs > 1) {
        coeff_array<T> z; // z = E(y), filled alongside y
        z[0] = Coeff(0);
        table_log_solve<T>(y, z, value, Coeff(1) / value[0],
                           std::make_index_sequence<T::ncoeffs - 1>{});
    }
    return T::from_coeffs(y);
}

// -- pow (scalar exponent; also cbrt with p = 1/3 on the real branch)
// pow reuses the exp and log sums (same template instances, so a TU using
// several functions instantiates them once): sum_{r>=1} y[l] w[r] is exp's,
// sum_{l,r>=1} u[l] z[r] is log's.
template <class T, int OUT>
OTI_FUNCTION void table_pow_step(coeff_array<T>& y, coeff_array<T>& z, T const& u,
                                 coeff_array<T> const& w, typename T::coeff_type p,
                                 typename T::coeff_type r) noexcept
{
    using tb = typename T::table_type;
    using rt = raw_tables<tb>;
    using Coeff = typename T::coeff_type;
    using terms = std::make_index_sequence<rt::offset[OUT + 1] - rt::offset[OUT]>;
    Coeff const a = table_exp_known<T, OUT>(y, w, terms{});
    Coeff const b = table_log_known<T, OUT>(u, z, terms{});
    Coeff const zi = (p * a - b) * r;
    z[OUT] = zi;
    y[OUT] = zi * table_inv_order<T, OUT>();
}

template <class T, std::size_t... K>
OTI_FUNCTION void table_pow_solve(coeff_array<T>& y, coeff_array<T>& z, T const& u,
                                  coeff_array<T> const& w, [[maybe_unused]] typename T::coeff_type p,
                                  [[maybe_unused]] typename T::coeff_type r,
                                  std::index_sequence<K...>) noexcept
{
    (table_pow_step<T, int(K) + 1>(y, z, u, w, p, r), ...);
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
        table_pow_solve<T>(y, z, value, w, p, Coeff(1) / value[0],
                           std::make_index_sequence<T::ncoeffs - 1>{});
    }
    return T::from_coeffs(y);
}

// -- sin and cos together
// sin/cos reuse exp's sum: E(s) = c E(u) and E(c) = -s E(u).
template <class T, int OUT>
OTI_FUNCTION void table_sincos_step(coeff_array<T>& s, coeff_array<T>& c,
                                    coeff_array<T> const& w) noexcept
{
    using tb = typename T::table_type;
    using rt = raw_tables<tb>;
    using Coeff = typename T::coeff_type;
    using terms = std::make_index_sequence<rt::offset[OUT + 1] - rt::offset[OUT]>;
    Coeff const a = table_exp_known<T, OUT>(c, w, terms{});
    Coeff const b = table_exp_known<T, OUT>(s, w, terms{});
    s[OUT] = a * table_inv_order<T, OUT>();
    c[OUT] = -b * table_inv_order<T, OUT>();
}

template <class T, std::size_t... K>
OTI_FUNCTION void table_sincos_solve(coeff_array<T>& s, coeff_array<T>& c, coeff_array<T> const& w,
                                     std::index_sequence<K...>) noexcept
{
    (table_sincos_step<T, int(K) + 1>(s, c, w), ...);
}

// s0 = sin(u0), c0 = cos(u0), both finite.
template <class T>
OTI_FUNCTION void table_sincos_recurrence(T const& value, typename T::coeff_type s0,
                                          typename T::coeff_type c0, T& sin_out,
                                          T& cos_out) noexcept
{
    coeff_array<T> s; // every slot is written below
    coeff_array<T> c;
    s[0] = s0;
    c[0] = c0;
    if constexpr (T::ncoeffs > 1) {
        coeff_array<T> w;
        table_euler_into<T>(w, value, std::make_index_sequence<T::ncoeffs>{});
        table_sincos_solve<T>(s, c, w, std::make_index_sequence<T::ncoeffs - 1>{});
    }
    sin_out = T::from_coeffs(s);
    cos_out = T::from_coeffs(c);
}

} // namespace oti::detail
