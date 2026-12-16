Diagonal OTI Numbers
====================

Many uses of higher-order derivatives never read a mixed derivative such as
``d2f/dxdy``. A Laplacian is the sum of the second derivatives
``d2f/dx_i^2``, and the diagonal of a Hessian is that same set of numbers. A
Taylor series along a line through the input space has a single variable.
``oti::diagnum<M, N>`` is the OTI number for these cases: it keeps the value
and, for each of ``M`` directions, the derivatives up to order ``N`` along
that direction, and it drops every mixed term.

The type has its own header, ``otinum/diagnum.hpp``, which the umbrella header
``otinum/otinum.hpp`` does not include.

What Is Kept
------------

A full ``otinum<M, N>`` stores every partial derivative up to total order
``N``: ``binomial(M + N, N)`` coefficients. A ``diagnum<M, N>`` stores the
value and ``N`` coefficients per direction: ``1 + M N``.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Shape
     - ``diagnum`` coefficients
     - ``otinum`` coefficients
   * - ``<3, 2>``
     - 7
     - 10
   * - ``<6, 2>``
     - 13
     - 28
   * - ``<16, 2>``
     - 33
     - 153
   * - ``<6, 4>``
     - 25
     - 210
   * - ``<8, 6>``
     - 49
     - 3,003

The derivatives that are kept are not approximations. Dropping the mixed
terms does not change the others, so each derivative a ``diagnum`` returns
matches the one the full OTI number computes, to roundoff.

Seeding And Reading
-------------------

``variable(k, value)`` seeds an input along direction ``k``, as it does for
``otinum``. Derivatives are read by direction and order: ``deriv(k, n)`` is
the ``n``-th derivative along direction ``k``, and ``coeff(k, n)`` is the
matching Taylor coefficient, ``deriv(k, n) / n!``.

.. code-block:: cpp

   #include "otinum/diagnum.hpp"

   using D = oti::diagnum<3, 2>;   // 3 directions, order 2

   D x = D::variable(0, x0);
   D y = D::variable(1, y0);
   D z = D::variable(2, z0);

   D f = oti::exp(x) * oti::sin(y) + x * z * z;

   f.real();        // f(x0, y0, z0)

   f.deriv(0, 1);   // df/dx
   f.deriv(1, 1);   // df/dy
   f.deriv(2, 1);   // df/dz

   f.deriv(0, 2);   // d2f/dx2
   f.deriv(1, 2);   // d2f/dy2
   f.deriv(2, 2);   // d2f/dz2

   f.coeff(0, 2);   // the Taylor coefficient d2f/dx2 / 2!

With one direction per input, the first-order terms are the gradient and the
second-order terms are the diagonal of the Hessian. The sum of the
second-order terms is the Laplacian:

.. code-block:: cpp

   double laplacian = f.deriv(0, 2) + f.deriv(1, 2) + f.deriv(2, 2);

There is no multi-index accessor such as ``otinum``'s ``partial({1, 1, 0})``,
because the type has no mixed derivative to return.

Directions That Are Not Axes
----------------------------

The ``M`` directions do not have to be the coordinate axes.
``seed(value, {c_0, ..., c_{M-1}})`` gives an input its component ``c_k`` along
each direction ``k``. For two directions ``v`` and ``w`` through a point
``(x0, y0)``, each input is seeded with its components of ``v`` and ``w``:

.. code-block:: cpp

   using D = oti::diagnum<2, 2>;   // 2 directions, order 2

   D x = D::seed(x0, {vx, wx});    // x0, with the x components of v and w
   D y = D::seed(y0, {vy, wy});    // y0, with the y components of v and w

   D f = oti::sin(x * y) + oti::exp(x);

   f.deriv(0, 1);   // grad f . v
   f.deriv(0, 2);   // v^T H v
   f.deriv(1, 1);   // grad f . w
   f.deriv(1, 2);   // w^T H w

The full OTI number is seeded the same way, with ``T::seed`` (see
:doc:`directional_derivatives`). It then also returns the cross term
``v^T H w``, which a ``diagnum`` does not keep. In both cases the direction
vectors are used as given, not normalized.

Printing
--------

``operator<<`` writes the value only, so text output is the same as for a
``double``. ``print_coeffs`` adds the stored Taylor coefficients: every
direction at order 1, then every direction at order 2, and so on.

.. code-block:: cpp

   D h = x * x * y;                   // x = 3 along direction 0, y = 5 along direction 1

   std::cout << h;                    // 45
   oti::print_coeffs(std::cout, h);   // 45 | [30, 9, 5, 0]

Here 30 and 9 are ``dh/dx`` and ``dh/dy``, and 5 and 0 are ``d2h/dx2 / 2!``
and ``d2h/dy2 / 2!``.

Complete Example
----------------

The program below runs each of these cases and checks the derivatives against
analytic values. The same source is available in the repository as
``examples/diagnum_basics.cpp``.

.. literalinclude:: ../../examples/diagnum_basics.cpp
   :language: cpp

Compile And Run
---------------

From the repository root:

.. code-block:: console

   c++ -std=c++17 -I include examples/diagnum_basics.cpp -o /tmp/diagnum_basics
   /tmp/diagnum_basics

Output
------

Expected output should have differences near floating-point roundoff:

.. code-block:: text

   one direction per input
                    df/dx analytic=     1.95467 ad=     1.95467 abs_diff=0
                    df/dy analytic=     0.91343 ad=     0.91343 abs_diff=0
                    df/dz analytic=       -0.56 ad=       -0.56 abs_diff=0
                  d2f/dx2 analytic=     1.79467 ad=     1.79467 abs_diff=0
                  d2f/dy2 analytic=    -1.79467 ad=    -1.79467 abs_diff=0
                  d2f/dz2 analytic=         1.4 ad=         1.4 abs_diff=0
                Laplacian analytic=         1.4 ad=         1.4 abs_diff=0

   two directions through one point
              along v, d1 analytic=     8.15298 ad=     8.15298 abs_diff=0
              along v, d2 analytic=     13.9726 ad=     13.9726 abs_diff=0
              along w, d1 analytic=     6.10249 ad=     6.10249 abs_diff=0
              along w, d2 analytic=     4.87329 ad=     4.87329 abs_diff=0

   g = x y at (3, 5)
     diagnum<2, 2>: d2g/dx2=0 d2g/dy2=0  (5 coefficients, no mixed term)
     otinum<2, 2>:  d2g/dx2=0 d2g/dy2=0 d2g/dxdy=1  (6 coefficients)

   h = x^2 y at (3, 5)
     operator<<:   45
     print_coeffs: 45 | [30, 9, 5, 0]

What Is Not Kept
----------------

The ``g = x y`` block of the output shows the limit of the type. The only
nonzero second derivative of ``g`` is the mixed one. The full ``otinum<2, 2>``
returns it; the ``diagnum<2, 2>`` has no coefficient for it, and the two second
derivatives it does keep are correctly zero. A diagonal OTI number sees such a
function as having no curvature at all, so when the interactions between inputs
matter, use the full type.

What Is Supported
-----------------

``diagnum`` supports arithmetic, comparisons, ``inv``, the elementary functions
of ``otinum/functions.hpp`` and the standard-library extras of
``otinum/interop.hpp`` (printing, ``numeric_limits``, and functions such as
``expm1``, ``log1p`` and ``hypot``), on the host and inside Kokkos kernels. The
library's MPI, structure-of-arrays, Python and validity features do not cover
it.

When To Use It
--------------

Use ``diagnum`` when every derivative you read is along one direction at a
time: gradients, Hessian diagonals, Laplacians, and Taylor series along a
set of lines. The saving over ``otinum`` grows with the number of directions
and with the order, as the table under "What Is Kept" shows. Use ``otinum``
when you need a mixed derivative, such as an off-diagonal Hessian entry.

:doc:`../numerical_examples/optimization` uses the Hessian diagonal from
``diagnum<16, 2>`` inside an optimizer.
