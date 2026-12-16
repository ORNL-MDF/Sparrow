Checking An Integration
=======================

After you swap a code's scalar type from ``double`` to ``otinum``, two kinds of
mistake are possible: the swap can change the ordinary calculation, or the
derivatives can fail to flow through it. This tutorial gives one check for
each. The **value check** compares the OTI run's real parts with the ``double``
run, bit for bit, with no tolerance. The **derivative check** compares the OTI
derivatives with finite differences, within a tolerance. Each catches mistakes
the other cannot see, so run both.

Why The Value Check Can Be Exact
--------------------------------

Sparrow computes each real part with the same scalar operation the ``double``
code uses. The real part of ``a + b``, ``a * b`` or ``a / b`` is the ``double``
sum, product or quotient of the real parts, and the real part of every
elementary function is the matching ``<cmath>`` call on the real part
(``oti::exp(x).real()`` is ``std::exp(x.real())``). The derivatives come from
separate recurrences and never feed back into the real part. So an OTI run
reproduces the ``double`` run exactly, provided the compiler treats both the
same way, which the build recipe below makes sure of.

``sin`` and ``cos`` are the one exception. ``oti::sin`` and ``oti::cos`` each
need both ``sin`` and ``cos`` of the real part, one for the value and one for
the derivatives, and the compiler may compute the pair with a single ``sincos``
call, the same merge it applies to ``double`` code that computes both.
``sincos`` can differ from a lone ``sin`` or ``cos`` in the last bit (about
0.06% of inputs with glibc 2.31) and is equally accurate: both stay within
about half an ulp of the true value in our tests. The build recipe turns the
merging off in both builds.

The Workflow
------------

.. code-block:: text

   kernel written against a Scalar type (template parameter or typedef)
                                 |
        build a double version and an OTI version (recipe below)
                                 |
              +------------------+------------------+
              v                                     v
   value check                           derivative check
   1. run the double build twice;        compare each OTI derivative
      it must match itself               with central finite
      bit for bit                        differences of the double
   2. compare the OTI real parts         build, or with a case whose
      with the double results            answer you know
      (memcmp, no tolerance)             (with a tolerance)
              |                                     |
              +------------------+------------------+
                                 v
              both pass: values and derivatives check out
              either fails: see "When A Check Fails"

The Value Check
---------------

Build both versions, the ``double`` one and the OTI one, with the same flags:

* host compiler (GCC or Clang): ``-ffp-contract=off -fno-builtin``
* NVCC device code: add ``--fmad=false``

For a CMake project:

.. code-block:: console

   cmake -S . -B build-check -DCMAKE_CXX_FLAGS="-ffp-contract=off -fno-builtin"

With Kokkos and CUDA, put all three flags in ``CMAKE_CXX_FLAGS`` next to your
usual Kokkos options; ``nvcc_wrapper`` passes the host flags on to the host
compiler:

.. code-block:: console

   cmake -S . -B build-check -DCMAKE_CXX_FLAGS="--fmad=false -ffp-contract=off -fno-builtin"

The flags turn off two compiler behaviors that change results without any
change to the source:

* **Fused multiply-add.** The compiler may compute ``a * b + c`` with one
  rounding instead of two. It chooses where to fuse separately for the
  ``double`` and the OTI code, so the two builds can round differently. With
  GCC and ``-march=native``, or with NVCC's defaults, 20-40% of the results of
  short expressions such as ``a * b + c * d`` differed in the last bit in our
  tests. ``-ffp-contract=off`` and ``--fmad=false`` turn fusing off.
* **Merged library calls.** ``sin`` and ``cos`` of the same value become one
  ``sincos`` call (see above). ``-fno-builtin`` keeps every math call as written.

The flags can make the program slower, so use them for the checking build only.
Then:

1. **Make the run deterministic.** Parallel reductions, atomic updates and MPI
   reductions can combine values in a different order on each run, or between
   the ``double`` and OTI builds when their launch configurations differ. Run
   the check on one thread (or Kokkos' Serial backend) and one MPI rank, and
   run the ``double`` build twice: if it does not match itself, the value check
   cannot work.
2. **Compare the OTI real parts with the double results** bit for bit, with
   ``memcmp`` on every output. Not ``==``, which treats ``0.0`` and ``-0.0`` as
   equal and a NaN as unequal to itself, and not a tolerance, which would hide
   exactly the small differences this check exists to find.

A match shows that the swap did not change the ordinary calculation. It says
nothing about the derivatives.

The Derivative Check
--------------------

Values can match exactly while derivatives are lost. ``.real()`` keeps an OTI
number's value and drops its derivatives, so if a value passes through a plain
``double`` anywhere (for example a ``.real()`` added so a ``double``-only helper
would compile), every derivative through that path is lost while the value
stays the same. Likewise, the derivatives with respect to an input that was
never seeded with ``variable()`` are all zero. In both cases the value check
passes.

So compare each OTI derivative with a central finite difference of the
``double`` build, :math:`(f(p + h) - f(p - h)) / 2h`, with :math:`h` about
:math:`10^{-6}` times the parameter (or its typical size, if the parameter is
near zero). A finite difference carries its own truncation and roundoff error,
so this check needs a tolerance. Measure the difference relative to the largest
derivative over all outputs, not output by output, since outputs whose
derivative is near zero would inflate a per-output error. A tolerance of
:math:`10^{-6}` leaves plenty of margin; the example agrees to between
:math:`4 \times 10^{-10}` and :math:`5 \times 10^{-9}`. For second derivatives,
difference the OTI first derivatives the same way; differencing the values
twice loses more accuracy. A case with a known answer (a linear problem, or an
analytic solution) works too, and :doc:`basic_usage` shows that pattern. One
or two parameter points are usually enough: lost derivatives show up as large
errors, not in the last digits. Choose generic values, not zero or other
special points, where a lost term can vanish by coincidence: the derivative of
``cos`` is ``-sin(0) = 0`` at zero, so losing it there goes unnoticed at first
order.

Example
-------

``examples/check_against_double.cpp`` runs both checks on a small explicit heat
solve with temperature-dependent conductivity. The kernel is written once
against ``Scalar``; its inputs are the conductivity scale ``k`` and the source
strength ``q``. The program checks three integrations of it: the correct one,
one with a stray ``.real()`` on ``q``, and one where ``q`` is never seeded. To
keep everything in one file, the ``double`` and OTI versions are two
instantiations of the same template in one program, compiled with one set of
flags; in an application they are usually two builds. The solve is serial, so
it is deterministic (step 1 above).

.. literalinclude:: ../../examples/check_against_double.cpp
   :language: cpp

Compile with the recipe and run, from the repository root:

.. code-block:: console

   c++ -std=c++17 -O2 -march=native -ffp-contract=off -fno-builtin \
       -I include examples/check_against_double.cpp -o /tmp/check_against_double
   /tmp/check_against_double

.. code-block:: text

   integration           value check                 derivative check
   correct               41 of 41 identical (pass)   d/dk 3.8e-10  d/dq 5.4e-09 (pass)
   stray .real() on q    41 of 41 identical (pass)   d/dk 3.8e-10  d/dq 1.0e+00 (FAIL)
   q never seeded        41 of 41 identical (pass)   d/dk 3.8e-10  d/dq 1.0e+00 (FAIL)

All three integrations pass the value check. Only the derivative check sees
that two of them lost the derivatives with respect to ``q``: an error of 1.0
means the OTI derivative is zero. The ``d/dk`` column still passes, so the
check also tells you which input to look at. Without ``-ffp-contract=off``, GCC
with ``-march=native`` fuses differently in the two versions, and even the
correct integration fails the value check (17 of 41 outputs identical on our
machine).

When A Check Fails
------------------

**The value check fails:**

* The recipe is missing from one of the builds (compare the two compile
  commands).
* The run is not deterministic: a parallel reduction, atomic update or MPI
  reduction combines values in a different order (see step 1). This can happen
  even when the ``double`` build matches itself.
* In a ``float`` build, a ``double`` literal or variable in the arithmetic:
  ``0.3 * u`` is computed in ``double`` and then rounded for a plain ``float``,
  but in ``float`` for an OTI number (about half of the results differed in our
  test). Use ``float`` constants: ``0.3f * u``.
* A code path or overload that differs between the two builds: a
  specialization or ``if constexpr`` on the scalar type, or an unqualified call
  that resolves differently. With only ``<cstdlib>`` included, ``abs(x)`` on a
  ``double`` is the integer ``abs`` (``abs(-1.7)`` is 1), while an OTI number
  finds ``oti::abs``. Here the value check has found a bug in the original
  code.

**The derivative check fails:**

* A value passes through a plain ``double``. Sparrow never converts an OTI
  number to ``double`` implicitly (the compiler rejects ``double t = x;``), so
  every such loss is visible in the source: search the kernel for ``.real()``,
  ``[0]``, and casts such as ``static_cast<double>`` or ``double(x)``.
* An input was never seeded with ``variable()``, or two inputs were seeded with
  the same index. An unseeded input's derivatives are exactly zero; a shared
  index adds both inputs' derivatives into one.
* The check point sits next to a branch (``if (x > 0)``, ``max``, ``min``): the
  finite difference straddles the switch while the OTI derivative follows one
  side. Move the point away from the switch.
* The finite-difference step is too large or too small for the parameter.
  Try a few values of :math:`h`; a real loss of derivatives does not depend
  on :math:`h`.
