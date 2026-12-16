Core Type
=========

This page is generated from ``include/otinum/core.hpp`` and focuses on the
primary OTI scalar type and arithmetic operators.

Typical Use
-----------

Most user code starts by choosing a fixed OTI type:

.. code-block:: cpp

   using T = oti::otinum<2, 3>;        // 2 variables, order 3, double coeffs
   using Tf = oti::otinum<2, 3, float>; // same algebra with float coeffs

Construct independent variables with ``T::variable(index, value)``. The index
selects the derivative direction and the value becomes the real coefficient:

.. code-block:: cpp

   T x = T::variable(0, 1.5);
   T y = T::variable(1, 0.3);

   T f = x * x + 3.0 * x * y + y;

   double value = f.real();
   double dfdx = f.partial({1, 0});
   double dfdy = f.partial({0, 1});
   double d2fdxdy = f.partial({1, 1});

Constants and zero values use ordinary construction:

.. code-block:: cpp

   T zero;          // all coefficients are zero
   T constant(3.0); // real coefficient is 3.0, derivative coefficients are zero

``T::seed(value, {c_0, ..., c_{M-1}})`` seeds an input along several
directions at once: ``value`` becomes the real coefficient and ``c_k`` the
first-order coefficient of direction ``k``. ``T::variable(k, value)`` is the
special case of a unit vector.

.. code-block:: cpp

   T x = T::seed(1.5, {2.0, 1.0});   // 1.5, moving by 2 along direction 0 and by 1 along direction 1

Arithmetic works with other OTI values and with arithmetic scalar values:

.. code-block:: cpp

   T sum = x + y;
   T product = x * y;
   T quotient = x / (y + 2.0);
   T affine = 3.0 * x - 1.0;

Comparisons And Control Flow
----------------------------

The operators ``==``, ``!=``, ``<``, ``<=``, ``>``, and ``>=`` compare only
the real coefficient. They support OTI/OTI operands and mixed OTI/scalar
operands in either order:

.. code-block:: cpp

   T x = T::variable(0, 1.5);

   if (x >= 0.0) {
       // The selected branch continues to propagate x's derivatives.
   }

   bool same_value = x == T::variable(1, 1.5); // true

``same_value`` is true even though the two operands carry different derivative
coefficients. Comparison is intended for branch selection based on the current
function value, not for testing complete coefficient-array equality.

At a branch boundary, the mathematical function may be discontinuous or
nondifferentiable. The comparison still chooses a deterministic branch, and the
result carries the derivatives computed by that branch. The library does not
differentiate the boolean decision itself.

For ``oti::otinum<M, N, Coeff>``, valid variable indices are ``0`` through
``M - 1``. For example, ``oti::otinum<2, 3>`` has two derivative directions, so
``T::variable(0, value)`` and ``T::variable(1, value)`` are valid, while
``T::variable(2, value)`` is out of range. The implementation asserts
``index >= 0 && index < M``; callers should treat that range as a hard API
requirement even when assertions are disabled in optimized builds.

Compile-Time Type Properties
----------------------------

Each ``otinum`` instantiation exposes compile-time properties through static
members and type aliases. These belong to the type ``T`` itself, not to a
particular runtime value:

.. code-block:: cpp

   using T = oti::otinum<2, 3, float>;

   static_assert(T::nvars == 2);
   static_assert(T::order == 3);
   static_assert(T::ncoeffs == 10);
   static_assert(std::is_same<T::coeff_type, float>::value);

The main properties are:

``T::nvars``
   Number of independent derivative directions. This is the template parameter
   ``M``. Valid variable indices for ``T::variable(index, value)`` are
   ``0`` through ``T::nvars - 1``.

``T::order``
   Maximum stored total derivative order. This is the template parameter ``N``.
   Requests above this total order return zero from ``coeff`` and ``partial``.
   For ``N == 0``, only the real coefficient is stored. ``T::variable`` still
   constructs the requested real value, but there is no derivative coefficient
   available to seed.

``T::ncoeffs``
   Number of coefficients stored in each value. This is
   ``binomial(T::nvars + T::order, T::order)``. It is useful for loops over
   ``data()`` or ``operator[]`` and for sizing arrays passed to
   ``T::from_coeffs``.

``T::coeff_type``
   Floating-point storage type for each coefficient. This is the template
   parameter ``Coeff`` and defaults to ``double``.

``T::alpha_type``
   Multi-index type used by ``coeff`` and ``partial``. For ``otinum<M, N>`` this
   behaves like a fixed-size array of ``M`` integers.

``T::table_type``
   Compile-time layout and multiplication metadata type. Most user code does
   not need this directly, but it is useful for tests, diagnostics, and
   understanding the coefficient layout.

For example, ``oti::otinum<2, 2>`` has ``T::ncoeffs == 6`` because it stores:

.. code-block:: text

   {0,0}, {1,0}, {0,1}, {2,0}, {1,1}, {0,2}

Size And Alignment
------------------

An ``otinum`` stores exactly its coefficient array:
``sizeof(T) == T::ncoeffs * sizeof(Coeff)``, with no padding for any shape.
Arrays and contiguous containers of OTI values therefore pack coefficients
back to back, and the raw bytes of a value are exactly the flat coefficient
layout described above.

Alignment is shape-dependent. When a shape's byte size is a multiple of 32,
the type is aligned to 32 bytes; when it is a multiple of 16, to 16 bytes;
when it is a multiple of 8 (and the coefficient type's natural alignment is
smaller), to 8 bytes; otherwise it keeps ``alignof(Coeff)``. The promotion
lets GPU and SIMD compilers use 256-, 128-, or 64-bit vector loads and stores
on the coefficient block — the 32-byte rung exists for the single-instruction
256-bit loads of NVIDIA Blackwell (CUDA 13+); earlier GPUs simply use their
widest load, so it costs them nothing. Because the promotion is conditional
on the size, it never introduces padding:

.. code-block:: cpp

   // 4 double coefficients, 32 bytes: 32-byte aligned.
   static_assert(alignof(oti::otinum<3, 1>) == 32);
   static_assert(sizeof(oti::otinum<3, 1>) == 4 * sizeof(double));

   // 3 double coefficients, 24 bytes: stays at alignof(double).
   static_assert(alignof(oti::otinum<2, 1>) == alignof(double));

   // 6 float coefficients, 24 bytes: promoted to 8.
   static_assert(alignof(oti::otinum<5, 1, float>) == 8);

Most code can ignore this. It matters when embedding OTI values in manually
laid-out structs, when allocating storage with a custom allocator (which must
honor ``alignof(T)``), or when comparing object layouts across shapes —
``alignof`` varies from shape to shape even though ``sizeof`` is always the
bare coefficient array.

Access Patterns
---------------

For ``oti::otinum<2, N>``, derivative requests use a two-entry multi-index
``{x_order, y_order}``. Each entry says how many derivatives to take in that
variable direction:

.. code-block:: cpp

   double value = f.real();          // f(x, y), no derivative
   double dfdx = f.partial({1, 0});  // first derivative with respect to x
   double dfdy = f.partial({0, 1});  // first derivative with respect to y
   double d2fdx2 = f.partial({2, 0}); // second derivative with respect to x
   double d2fdxdy = f.partial({1, 1}); // mixed derivative d^2 f / dx dy
   double d2fdy2 = f.partial({0, 2}); // second derivative with respect to y

The same pattern extends to more variables. For ``oti::otinum<3, N>``, the
multi-index has three entries ``{x_order, y_order, z_order}``:

.. code-block:: cpp

   using T3 = oti::otinum<3, 2>;

   T3 f = /* ... */;
   double dfdz = f.partial({0, 0, 1});
   double d2fdxdz = f.partial({1, 0, 1});

The sum of the multi-index entries is the total derivative order. If that total
order is greater than ``N``, the requested derivative is outside the stored
truncation order and ``partial`` returns zero.

For high-dimensional types, writing every zero entry in the dense multi-index
can be tedious. Use ``oti::sparse`` to name only the nonzero derivative
directions:

.. code-block:: cpp

   using T100 = oti::otinum<100, 2>;

   T100 f = /* ... */;

   double df_dv21 = f.partial(oti::sparse({{21, 1}}));
   double d2f_dv21_dv32 = f.partial(oti::sparse({{21, 1}, {32, 1}}));

The sparse entries are ``{variable_index, derivative_order}`` pairs. Variable
indices are zero-based, matching ``T::variable(index, value)``. Repeated sparse
entries for the same variable are added, so ``oti::sparse({{21, 1}, {21, 1}})``
requests the same derivative as a dense multi-index with order ``2`` in
variable ``21``.

The explicit ``oti::sparse(...)`` wrapper is intentional. In C++, a call such
as ``f.partial({{21, 1}})`` can be interpreted as a dense ``std::array``
initializer with the remaining entries filled by zero, which is not the same
request for large ``M``.

Sparse multi-indices work with ``partial``, ``coeff``, ``set_partial``, and
``set_coeff`` alike, but they are host-only: ``sparse_alpha`` is backed by
``std::vector``, so inside GPU kernels use the dense array form.

Use ``partial(alpha)`` for ordinary derivatives and ``coeff(alpha)`` for the
stored normalized Taylor coefficient:

.. code-block:: cpp

   T x = T::variable(0, 2.0);
   T f = x * x;

   double normalized = f.coeff({2, 0}); // f_xx / 2! = 1
   double derivative = f.partial({2, 0}); // f_xx = 2

``operator[]`` exposes the flat coefficient storage directly. The flat index is
the position in the internal coefficient array, not a derivative direction. For
``oti::otinum<2, 2>``, the flat layout is:

.. code-block:: text

   flat index 0 -> alpha {0, 0} -> real value
   flat index 1 -> alpha {1, 0} -> normalized df/dx coefficient
   flat index 2 -> alpha {0, 1} -> normalized df/dy coefficient
   flat index 3 -> alpha {2, 0} -> normalized d2f/dx2 coefficient
   flat index 4 -> alpha {1, 1} -> normalized d2f/dxdy coefficient
   flat index 5 -> alpha {0, 2} -> normalized d2f/dy2 coefficient

This ordering is graded by total derivative order. All order-0 coefficients
come first, then all order-1 coefficients, then all order-2 coefficients, and so
on.

Use ``operator[]`` when you need low-level access, such as printing every stored
coefficient, serializing the raw coefficient array, or writing layout tests:

.. code-block:: cpp

   for (int i = 0; i < T::ncoeffs; ++i) {
       std::cout << "flat coefficient " << i << " = " << f[i] << '\n';
   }

``operator[]`` does not perform bounds checking. The caller is responsible for
using only flat indices in the range ``0 <= i < T::ncoeffs``.

Prefer ``coeff`` or ``partial`` in ordinary mathematical code. They accept
multi-indices, make the derivative request clear at the call site, and return
zero when the requested multi-index is outside the configured truncation order:

.. code-block:: cpp

   double stored = f.coeff({1, 1});      // normalized mixed coefficient
   double derivative = f.partial({1, 1}); // ordinary mixed derivative
   double zero = f.partial({3, 0});       // zero for T = otinum<2, 2>
   double sparse = f.partial(oti::sparse({{0, 1}, {1, 1}}));

The matching setters follow the same distinction:

.. code-block:: cpp

   T f;

   f.set_coeff({1, 0}, 3.5);  // stores normalized df/dx coefficient
   f.set_partial({2, 0}, 8.0); // stores 8.0 / 2! for d2f/dx2
   f.set_partial(oti::sparse({{0, 1}, {1, 1}}), 1.25);

   double dfdx = f.partial({1, 0}); // 3.5
   double fxx = f.partial({2, 0});  // 8.0
   double fxy = f.partial({1, 1});  // 1.25

Use ``set_coeff`` when you already have normalized Taylor coefficients. Use
``set_partial`` when you have ordinary derivative values and want the library to
divide by ``alpha!`` before storing. Like ``coeff`` and ``partial``,
out-of-order multi-indices are ignored by the setters. Sparse setters follow
the same normalization rules as dense setters.

The ``data()`` accessor returns the full coefficient array by const reference:

.. code-block:: cpp

   auto const& raw = f.data();

   for (double coefficient : raw) {
       std::cout << coefficient << '\n';
   }

Use ``data()`` when integrating with serialization, diagnostics, or code that
needs to inspect every stored normalized coefficient without copying the array.

Direct Coefficient Construction
-------------------------------

``from_coeffs`` is useful for tests, serialization, or reconstructing a complete
OTI value from stored coefficients. It expects coefficients in the same flat
layout used by ``data()`` and ``operator[]``. The values you provide are
normalized Taylor coefficients, not ordinary derivative values.

.. code-block:: cpp

   using T = oti::otinum<2, 2>;

   std::array<double, T::ncoeffs> coeffs{};
   coeffs[0] = 4.0; // alpha {0, 0}: real part
   coeffs[1] = 1.5; // alpha {1, 0}: df/dx
   coeffs[2] = 2.0; // alpha {0, 1}: df/dy
   coeffs[3] = 3.0; // alpha {2, 0}: normalized d2f/dx2, i.e. f_xx / 2!
   coeffs[4] = 0.5; // alpha {1, 1}: normalized d2f/dxdy
   coeffs[5] = 7.0; // alpha {0, 2}: normalized d2f/dy2, i.e. f_yy / 2!

   T value = T::from_coeffs(coeffs);

   double real = value.real();          // 4.0
   double dfdx = value.partial({1, 0}); // 1.5
   double dfdy = value.partial({0, 1}); // 2.0
   double fxx = value.partial({2, 0});  // 6.0, because 2! * 3.0
   double fxy = value.partial({1, 1});  // 0.5
   double fyy = value.partial({0, 2});  // 14.0, because 2! * 7.0

This constructor does not reinterpret ordinary derivative values for you. If
you have ordinary second derivatives and want to build an OTI value manually,
divide by ``alpha!`` before storing them in the coefficient array:

.. code-block:: cpp

   double ordinary_fxx = 6.0;
   coeffs[3] = ordinary_fxx / 2.0; // alpha {2, 0}

For layout-independent code, prefer ``T::table_type`` or ``oti::detail::rank``
to compute flat indices instead of hard-coding numbers:

.. code-block:: cpp

   int fxy_index = oti::detail::rank<2, 2>({1, 1});
   coeffs[static_cast<std::size_t>(fxy_index)] = 0.5;

If you are setting only a few coefficients manually, ``set_coeff`` and
``set_partial`` are usually clearer than constructing the full flat array:

.. code-block:: cpp

   T value;
   value.set_partial({1, 0}, 1.5); // df/dx
   value.set_partial({2, 0}, 6.0); // d2f/dx2, stored internally as 3.0

Truncated Operations
--------------------

``trunc_add`` and ``trunc_mul`` keep only terms through a requested total order:

.. code-block:: cpp

   T full = x * y;
   T first_order_only = oti::trunc_mul(x, y, 1);

This is mainly useful when experimenting with order-limited approximations or
when implementing algorithms that intentionally discard higher-order terms.

Fused Accumulation Helpers
--------------------------

The core API provides three helpers for common expression patterns:

.. code-block:: cpp

   T x = T::variable(0, 1.5);
   T y = T::variable(1, 0.25);
   T accumulator(2.0);

   oti::axpy(accumulator, 0.5, x);       // accumulator += 0.5 * x
   T combined = oti::scale_add(y, 2.0, x); // y + 2.0 * x
   oti::fma_into(accumulator, x, y);     // accumulator += x * y

``axpy`` and ``scale_add`` perform the same per-coefficient operations as their
equivalent operator expressions. ``fma_into`` accumulates product terms directly
into its destination and avoids materializing ``x * y`` as a separate OTI value.
Because that changes floating-point accumulation order, it may differ from
``accumulator = accumulator + x * y`` in the last few bits.

Do not rely on any fused helper matching its operator chain bit-for-bit.
Even for ``axpy`` and ``scale_add``, a compiler that contracts ``a * b + c``
into a hardware fused multiply-add (Clang does at ``-O2`` by default) rounds
the helper once per coefficient but the operator chain twice, so the results
can differ in the last ulp.

These helpers exist for throughput, and their benefit depends on the shape.
The win comes from OTI-number-times-OTI-number accumulation at order ``N >= 2``, where
``fma_into`` has measured around twice the throughput of the equivalent
operator chain in bandwidth-bound GPU kernels. At first order the operator
chains already compile to the same code, so there is no need to rewrite
existing first-order expressions. The helpers are never slower than the
chains they replace.

The OTI operands are taken by value deliberately: copying a whole (aligned)
OTI value into the function compiles to wide vector loads and lets the
compiler treat the coefficients as alias-free locals, which is faster in GPU
kernels than reading coefficients one at a time through a reference. Pass
values directly, including elements of device views.

Plain arithmetic overloads are also provided. Generic kernels can use one
spelling for a baseline scalar type and an OTI type:

.. code-block:: cpp

   template <class Scalar>
   void update(Scalar& y, Scalar a, Scalar b)
   {
       using oti::fma_into;
       fma_into(y, a, b);
   }

Division And Inverses
---------------------

Division by another OTI value is implemented by expanding an inverse around the
denominator's real coefficient:

.. code-block:: cpp

   T x = T::variable(0, 1.5);
   T denominator = x + 2.0;
   T reciprocal = 1.0 / denominator;
   T quotient = x / denominator;

For a valid real-valued inverse, ``denominator.real()`` must be nonzero. If the
real coefficient is zero, the inverse has a singular scalar part: the value
follows ordinary floating-point division and every derivative coefficient is
``nan``.

Generated Reference
-------------------

.. doxygenclass:: oti::otinum
   :members:
   :undoc-members:

Free Operators And Helpers
--------------------------

.. doxygenfile:: core.hpp
   :sections: func typedef
