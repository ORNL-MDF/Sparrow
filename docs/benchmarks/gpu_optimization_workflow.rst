GPU Optimization Benchmark Workflow
===================================

This benchmark suite isolates five GPU optimization questions in the
library:

* arithmetic path: naive coefficient convolution, runtime lookup tables, and
  compile-time unrolled product folds;
* division and function algorithms: the library's one-pass division and
  function recurrences versus multiplying by an inverse and composing a Taylor
  polynomial;
* coefficient alignment: natural coefficient alignment versus the library's
  conditional 8-, 16-, or 32-byte alignment, measured on the real-``otinum`` kernels
  of an explicit finite-element PDE step (source/load eval, operator apply,
  nodal update, and mass solve);
* memory layout: array-of-structs ``Kokkos::View<otinum*>`` versus
  coefficient-major ``oti::soa_span``;
* fused operations: operator chains versus ``axpy`` and ``fma_into`` helpers.

The benchmarks live in ``benchmarks/`` and all write the same tidy CSV schema:

.. code-block:: text

   backend,coeff_type,M,N,ncoeffs,nproducts,kernel,variant,repetition,metric,value,checksum

The shared schema keeps collection and plotting simple. ``checksum`` records a
coefficient sum so that variants expected to compute the same result can be
checked before interpreting timings.

Benchmark Programs
------------------

``bench_arithmetic``
   Question: if all data is already register-resident, how much work is saved
   by replacing runtime multi-index reconstruction with product tables and
   compile-time unrolling?

   It measures multiplication, division, and elementary-function composition. It
   is built as three binaries because the arithmetic implementation is selected
   by ``OTI_BENCHMARK_ARITHMETIC_PATH``: ``naive``, ``lookup``, and
   ``unrolled``. All three divide and compose functions with the same
   algorithms, so they differ only in how the product terms are found.

   A fourth binary, ``library``, is the library as it ships: the unrolled path
   with its own division and function algorithms. Set against ``unrolled``, it
   answers a second question: how much do those algorithms save once the
   tables are already unrolled?

``bench_alignment_source_update_gather``
   Question: does the library's conditional ``otinum`` alignment -- which
   promotes an object to an 8-, 16-, or 32-byte boundary when that does not
   change its ``sizeof`` (the full rule is detailed below) -- make the real kernels of an
   explicit finite-element PDE step faster?

   It compiles real ``oti::otinum`` kernels twice -- once with natural alignment
   and once with the library alignment rule -- and runs them on a representative
   ``68,921``-node working set (the 41x41x41 grid of the companion heat
   problem). It separates the load-vector source expression, the matrix-free
   operator apply (a stencil gather), the nodal update, and the consistent-mass
   solve, so the alignment effect can be read per kernel. The signal is
   in by-value OTI parameters, temporaries, and the generated-code/coalescing
   behavior of scattered OTI number loads.

``bench_layout``
   Question: for the same arithmetic and access pattern, should a kernel store
   OTI values as array-of-structs or coefficient-major structure-of-arrays?

   It compares AoS and SoA storage for both streaming and gather access
   patterns. Alignment is not the variant axis here. The gather case is
   important because scattered stencil-like reads can favor one contiguous OTI number
   load per neighbor over coefficient-major access.

``bench_fused``
   Question: if arithmetic tables, alignment, and layout are fixed, how much
   temporary ``otinum`` traffic is removed by using explicit fused helpers?

   It compares expression-template-style operator chains with explicit fused
   helpers for ``axpy`` and multiply-accumulate patterns.

Build And Run On CUDA
---------------------

Configure the library with Kokkos and the benchmark targets enabled, as shown in
:ref:`benchmarks-before-you-start`. Then collect the benchmark CSVs:

.. code-block:: console

   python3 benchmarks/run_benchmarks.py \
     --build \
     --build-dir build-cuda \
     --output benchmarks/results

The runner expects CUDA output by default and records the GPU, driver, git
revision, and output filenames in ``benchmarks/results/metadata.json``.

Plot The Results
----------------

The generic plotter renders any one CSV or a directory of ``bench_*.csv`` files:

.. code-block:: console

   python3 benchmarks/plot_benchmark.py benchmarks/results

The results shown below were collected on an NVIDIA GeForce GTX 1650 with five
launches of each binary and 11 repetitions per launch, which is what
``--runs 5`` does. That gives 55 pooled samples per configuration, of which the
plotter takes the median, so that run-to-run variance (cold start, GPU clock
state) is smoothed out, not just back-to-back jitter.

Arithmetic
----------

``bench_arithmetic`` compares the naive implementation against lookup-table and
compile-time-unrolled paths for multiplication, division, and scalar-function
composition. The three paths use the same division and function algorithms, so
each panel compares one computation done three ways.

.. image:: ../_static/benchmarks/bench_arithmetic.png
   :alt: Arithmetic benchmark plot
   :width: 100%

The algebra operation behind multiplication is a truncated convolution over
multi-indices:

.. code-block:: text

   out[alpha + beta] += lhs[alpha] * rhs[beta], when |alpha + beta| <= N

For example, ``otinum<2,2>`` stores six coefficients:

.. code-block:: text

   c00, c10, c01, c20, c11, c02

corresponding to
``1, e0, e1, e0^2, e0 e1, e1^2``. Multiplication has 15 valid product
contributions, even though the dense coefficient pair space has ``6 * 6 = 36``
pairs:

.. code-block:: text

   out00 = a00*b00
   out10 = a10*b00 + a00*b10
   out01 = a01*b00 + a00*b01
   out20 = a20*b00 + a10*b10 + a00*b20
   out11 = a11*b00 + a10*b01 + a01*b10 + a00*b11
   out02 = a02*b00 + a01*b01 + a00*b02

The product tables are generated for each fixed algebra shape
``otinum<M,N>`` at compile time. They store only valid flat-index triples
``(lhs, rhs, out)`` for the truncated algebra. For ``otinum<2,2>``, that means
the table has exactly 15 entries. The benchmark is therefore not measuring the
cost of building this table inside the GPU kernel; it is measuring whether the
kernel reconstructs the same information repeatedly, walks a precomputed table
at runtime, or expands that table into compile-time coefficient accesses.

The three arithmetic variants differ only in how they find and execute those
contributions:

``naive``
   Loops over coefficient pairs, reconstructs the dense multi-indices
   ``alpha`` and ``beta``, checks whether the output order is still within the
   truncation limit, forms ``gamma = alpha + beta``, and calls ``rank(gamma)``
   to recover the flat output coefficient index. This is the direct
   implementation one would usually write first, but it spends much of the
   kernel doing integer index reconstruction rather than floating-point work.

   Continuing the ``otinum<2,2>`` example, the naive multiply visits all 36
   input pairs. For each flat coefficient index it first rebuilds the
   two-variable exponent vector:

   .. code-block:: text

      index 0 -> alpha = (0,0)  coefficient c00
      index 1 -> alpha = (1,0)  coefficient c10
      index 2 -> alpha = (0,1)  coefficient c01
      index 3 -> alpha = (2,0)  coefficient c20
      index 4 -> alpha = (1,1)  coefficient c11
      index 5 -> alpha = (0,2)  coefficient c02

   A useful product such as ``a10 * b01`` is discovered at runtime:

   .. code-block:: text

      alpha = (1,0), beta = (0,1)
      gamma = alpha + beta = (1,1)
      rank(gamma) = 4
      out[4] += a[1] * b[2]      # out11 += a10 * b01

   A discarded pair still pays most of the same integer-index cost before it
   can be rejected:

   .. code-block:: text

      alpha = (2,0), beta = (1,0)
      gamma = (3,0), |gamma| = 3 > N
      discard this contribution

   So for ``otinum<2,2>`` the naive path performs 36 pair visits to keep 15
   products. Larger algebras make this gap more expensive because each kept
   term still requires rebuilding ``gamma`` and ranking it back into the flat
   coefficient layout.

``lookup``
   Replaces that reconstruction with the precomputed product table. For
   ``otinum<2,2>``, the runtime loop walks the existing 15 ``(lhs, rhs, out)``
   entries directly. Division and inverse use the same idea with a table grouped
   by output coefficient, so each solved coefficient sees only the product terms
   that can contribute to it.

   In the same ``otinum<2,2>`` layout, the multiplication table can be read as
   precomputed flat-index triples:

   .. code-block:: text

      # coefficient indices:
      # 0=c00, 1=c10, 2=c01, 3=c20, 4=c11, 5=c02

      (0,0 -> 0)                         # out00 += a00*b00

      (1,0 -> 1), (0,1 -> 1)             # out10 += a10*b00 + a00*b10
      (2,0 -> 2), (0,2 -> 2)             # out01 += a01*b00 + a00*b01

      (3,0 -> 3), (1,1 -> 3), (0,3 -> 3)
      (4,0 -> 4), (1,2 -> 4), (2,1 -> 4), (0,4 -> 4)
      (5,0 -> 5), (2,2 -> 5), (0,5 -> 5)

   The runtime loop is then just:

   .. code-block:: text

      for (lhs, rhs, out) in product_table:
          c[out] += a[lhs] * b[rhs]

   The table has no invalid entries, so the discarded ``(3,1)`` example from
   the naive path never appears. The kernel still has a runtime loop and runtime
   table loads, but it no longer rebuilds exponent vectors or calls
   ``rank(gamma)`` for every product.

``unrolled``
   Uses the same product tables, but as compile-time indices in a parameter
   pack. The compiler sees literal coefficient offsets and can emit a
   straight-line sequence of loads and fused multiply-adds instead of a runtime
   loop over table entries. For small algebras the compiler unrolls the lookup
   loop on its own, and the two paths then cost the same. For larger ones it
   does not, and the unrolled path is faster by orders of magnitude; the
   results below show where that happens. The unrolled path also increases
   generated code size.

   Mechanically, this is selected by the benchmark compile definition
   ``OTI_BENCHMARK_ARITHMETIC_PATH=2``. That is not a compiler optimization flag
   like ``-O3``; it chooses a different implementation branch in the library
   headers. The benchmark CMake builds the three path binaries from the same
   source file:

   .. code-block:: text

      OTI_BENCHMARK_ARITHMETIC_PATH=0  -> naive
      OTI_BENCHMARK_ARITHMETIC_PATH=1  -> lookup
      OTI_BENCHMARK_ARITHMETIC_PATH=2  -> unrolled

   In the unrolled branch, ``std::make_index_sequence<nproducts>`` creates the
   compile-time indices ``P...`` and the multiplication loop becomes a fold
   expression over ``product_terms[P]``. Normal library builds use this path by
   default, and their multiplication is exactly the ``unrolled`` one measured
   here. Their division and functions use different algorithms, which
   :ref:`the next section <benchmarks-algorithms>` measures.

   The difference from ``lookup`` is that the table position is no longer a
   runtime variable. Conceptually, the lookup path is:

   .. code-block:: text

      for p in 0..14:
          term = product_table[p]
          c[term.out] += a[term.lhs] * b[term.rhs]

   The unrolled path instead instantiates the product positions at compile
   time:

   .. code-block:: text

      c[product_table[0].out]  += a[product_table[0].lhs]  * b[product_table[0].rhs]
      c[product_table[1].out]  += a[product_table[1].lhs]  * b[product_table[1].rhs]
      ...
      c[product_table[14].out] += a[product_table[14].lhs] * b[product_table[14].rhs]

   For ``otinum<2,2>``, those table entries are compile-time constants, so the
   compiler can reduce that to ordinary coefficient accesses such as:

   .. code-block:: text

      c[0] += a[0] * b[0]
      c[1] += a[1] * b[0]
      c[1] += a[0] * b[1]
      ...
      c[5] += a[0] * b[5]

   That is why this path is called "unrolled": the library still uses the same
   product table, but the loop over table entries has been moved into template
   instantiation time.

Division uses the same table structure, but the most important part is the
inverse solve. All three paths evaluate ``a / b`` as ``a * inv(b)``. To compute
``y = inv(b)``, they solve ``b * y = 1`` one coefficient at a time. For
``otinum<2,2>``, the real coefficient is:

.. code-block:: text

   y00 = 1 / b00

Every non-real output coefficient of ``b * y`` must be zero. Because the
coefficient layout is ordered by total degree, lower-order coefficients of
``y`` are already known when a higher-order coefficient is solved:

.. code-block:: text

   b00*y10 + b10*y00 = 0
   y10 = -(b10*y00) / b00

   b00*y01 + b01*y00 = 0
   y01 = -(b01*y00) / b00

   b00*y20 + b10*y10 + b20*y00 = 0
   y20 = -(b10*y10 + b20*y00) / b00

   b00*y11 + b10*y01 + b01*y10 + b11*y00 = 0
   y11 = -(b10*y01 + b01*y10 + b11*y00) / b00

   b00*y02 + b01*y01 + b02*y00 = 0
   y02 = -(b01*y01 + b02*y00) / b00

The naive inverse path rediscovers those contributing terms by scanning
coefficient pairs and ranking ``alpha + beta`` for every solved coefficient.
The lookup path uses a second precomputed table grouped by output coefficient.
For the ``y11`` solve, that grouped table contains exactly the product terms
that contribute to coefficient ``c11``:

.. code-block:: text

   (4,0 -> 4)   # b11*y00
   (1,2 -> 4)   # b10*y01
   (2,1 -> 4)   # b01*y10
   (0,4 -> 4)   # b00*y11, the unknown term

The inverse solver skips the unknown ``b00*y11`` term, accumulates the three
known terms, and divides by ``b00``. The unrolled division path applies the same
idea with compile-time positions in that grouped table.

Function composition is also the same computation on all three paths. Write the
argument as ``a + h``, where ``a`` is the real coefficient and ``h`` is the
rest. A function is then its Taylor polynomial in ``h``:

.. code-block:: text

   f(a + h) = f(a) + f'(a) h + f''(a)/2! h^2 + ... + f^(N)(a)/N! h^N

The series stops at ``N`` because ``h^(N+1)`` is truncated away. Each power of
``h`` costs one more truncated product, found by the path's own method. The
benchmark's function kernel is ``exp(a) + sin(a) + log(b)``.

On the GTX 1650 run shown above, ``otinum<2,2,double>`` multiplication drops
from about ``7.98 ns/op`` on the naive path to ``0.84 ns/op`` on both table
paths. Division drops from ``35.2 ns/op`` to ``2.29`` (lookup) and ``2.28``
(unrolled). The function kernel drops from ``19.3 ns/op`` to ``5.18`` on the
unrolled path, while the lookup path is slower than the naive one there
(``32.3 ns/op``).

The naive timings are the least repeatable ones on this page. Within one
session they usually repeat to a few tenths of a percent from launch to launch.
Between sessions they shifted by up to 5%, and between two builds whose kernels
have identical machine code by up to 9%. The lookup, unrolled and library
timings repeated within 2%. So read a difference of a few percent on the naive
line as noise.

The lookup and unrolled lines coincide at the small shapes and then separate
abruptly: at ``<4,4>`` for multiplication (``18.8`` microseconds against
``17.4 ns`` in double), at ``<3,3>`` for division, and from order 2 on for the
function kernel. Where they coincide, the compiler has unrolled the lookup loop
on its own, which it can do because the loop length and the table contents are
compile-time constants. The kernel then works in registers:
``cuobjdump --dump-resource-usage`` reports at most 160 bytes of stack for it.
Where they separate, the lookup kernel works out of per-thread stack memory
instead, with a stack frame of up to 10 kB, about three times the unrolled
kernel's or more. The naive kernels use stack memory at every shape. The
unrolled path writes the straight-line form out explicitly, so it does not
depend on what the compiler chooses to unroll.

.. _benchmarks-algorithms:

Division And Function Algorithms
--------------------------------

The three paths above share one set of algorithms so that only the table path
varies. On its default path the library itself uses different ones:

* **One-pass division.** ``a / b`` solves ``b * q = a`` for the quotient
  directly, one coefficient at a time, in the same graded order as the inverse
  solve above. That is one solve, where ``a * inv(b)`` is a solve followed by a
  product.
* **Function recurrences.** Each elementary function satisfies a simple
  differential equation (for ``y = exp(u)``, ``y' = y u'``), which fixes every
  coefficient of the result from the lower-order ones. Solving it in graded
  order takes a fixed number of passes (one for ``exp``), each about the cost
  of a product, where the Taylor polynomial needs one more product per order.

``bench_arithmetic_library`` is the library as it ships. The runner writes its
rows next to the ``unrolled`` rows of the previous section, relabeled
``reference``, into ``bench_arithmetic_algorithms.csv``. Both builds use the
unrolled tables, so the gap between the two lines is the algorithms alone.

.. image:: ../_static/benchmarks/bench_arithmetic_algorithms.png
   :alt: Division and function algorithm benchmark plot
   :width: 100%

Multiplication is the control: both builds run the same multiplication, and
their lines coincide. Division is faster in the library at every shape, and the
function kernel at every shape above first order:

.. code-block:: text

   reference / library time (above 1 means the library is faster):
                 division           functions
              double   float     double   float
     <3,1>     1.56     1.45      1.03     1.04
     <2,2>     1.79     1.70      1.26     1.32
     <3,2>     1.98     1.87      1.21     1.27
     <3,3>     2.14     2.13      1.55     1.70
     <4,3>     2.19     2.35      1.53     1.71
     <4,4>     2.08     3.01      2.85     4.10

At first order the function kernel is nearly level, because there is no
higher-order work to save. The gain then grows with the order, since the
recurrence replaces one product per order with a fixed number of passes.

These numbers come from a kernel that reads and writes no arrays inside its
loop, so its time is all arithmetic. A kernel that streams OTI numbers through memory
sees the same algorithms through its own bottleneck. To measure that, the FE
kernels of the next section were also built with
``-DOTI_BENCHMARK_REFERENCE_ALGORITHMS=1`` and compared with the default build,
over five launches of each:

.. code-block:: text

   reference / library time (above 1 means the library is faster):
                       mass_solve      source_expression
                     double   float     double   float
     <3,1>           2.32    1.00      1.03    0.99
     <4,1>           2.29    0.98      1.00    1.00
     <8,1>           2.23    0.81      1.00    1.01
     <16,1>          1.83    1.07      1.00    1.00
     <3,2>           1.84    0.80      1.04    1.00
     <3,3>           1.25    1.97      1.21    1.01

``mass_solve`` does one division per node, and ``source_expression`` one
``exp``. The other two kernels neither divide nor call a function, and they come
out within 2% of ``1.00``, as controls should.

In double the mass solve keeps the gain, ``1.25x`` to ``2.32x``. The source
expression is level at first order and gains at ``<3,2>`` (``1.04x``) and
``<3,3>`` (``1.21x``); its one ``exp`` shares the kernel with two products and a
store. Its ``<3,1>`` entry is good to a few percent only: that kernel is the
first one of every launch, and it runs while the GPU clock is still settling.

In float the result is mixed. The source expression is level at every shape. The
mass solve is level at ``<3,1>`` and ``<4,1>`` and faster at ``<16,1>``
(``1.07x``) and ``<3,3>`` (``1.97x``), but it is slower at ``<3,2>`` (``0.80x``)
and ``<8,1>`` (``0.81x``), although the same division is ``1.87x`` faster at
``<3,2>`` in the table above. The alignment results below point to a reason for
the split by precision: on this GPU the float kernels spend their time on
memory, not on arithmetic.

So the numbers in this section say what an operation costs once its operands are
in registers. They carry over to a streaming kernel where arithmetic is the
bottleneck, and they do not predict the float division kernels at ``<3,2>`` and
``<8,1>``. For a kernel that matters, measure the kernel.

Alignment
---------

The alignment question is best asked in applied form: does the library's
conditional ``otinum`` alignment make a real PDE solve faster?
``bench_alignment_source_update_gather`` answers it directly. Instead of a
synthetic memory stream, it runs the kernels that dominate an explicit
finite-element PDE step, on a representative working set of ``68,921`` nodes
(the ``41x41x41`` grid of the companion heat problem), using the real
``oti::otinum`` type so that by-value parameters and temporaries exercise the
generated CUDA register pressure. The metric is ``ns_per_node``, so lower is
better.

The benchmarked operations are the natural FE kernels of an explicit PDE time
step in which every nodal value carries an OTI number. Each kernel is a Kokkos
``parallel_for`` over the nodes, shown below as a ``KOKKOS_LAMBDA`` (the
benchmark itself uses equivalent functors). Throughout, ``i`` is the node
index, ``T`` is ``oti::otinum<M, N, Coeff>``, the fields ``u``, ``f``, ``Ku``
are ``Kokkos::View<T*>``, and ``mass`` is the scalar lumped mass
``Kokkos::View<Coeff*>``.

``source_expression``
   Load-vector / source-term evaluation: a pointwise closed-form source with OTI
   ``amplitude`` and ``sigma``, evaluated at the node coordinates.

   .. code-block:: cpp

      Kokkos::parallel_for("source", n_nodes, KOKKOS_LAMBDA(int i) {
          Real r2 = x * x + y * y + z * z;             // node coordinates
          T exponent = T(-r2) * inv_two_sigma2;        // inv_two_sigma2 = 1/(2*sigma^2)
          f(i) = amplitude * oti::exp(exponent) * mass(i);
      });

``stencil_gather``
   Matrix-free operator application ``y = K u`` over an 8x8 element stencil.
   Each thread reads many scattered neighbor OTI numbers and scales them by scalar
   stiffness weights, so this is the gather-bound kernel where aligned wide loads
   matter most.

   .. code-block:: cpp

      Kokkos::parallel_for("operator_apply", n_nodes, KOKKOS_LAMBDA(int i) {
          T sum = T(0);
          for (int elem = 0; elem < 8; ++elem)
              for (int col = 0; col < 8; ++col)
                  sum += K(elem * 8 + col) * u(neighbor(i, elem, col));  // scalar * OTI number
          Ku(i) = sum;
      });

``operator_chain_update``
   The nodal time update ``u_new = u + dt * M^-1 * (f - alpha * Ku)``, written as
   a plain operator-chain expression (the form the heat application uses). How
   much the fused ``fma_into`` / ``scale_add`` helpers change this update is a
   separate optimization, measured under the fixed-alignment ``bench_fused``
   below; here the only axis is alignment.

   .. code-block:: cpp

      Kokkos::parallel_for("update", n_nodes, KOKKOS_LAMBDA(int i) {
          u_new(i) = u(i) + T(dt) * (Real(1) / mass(i)) * (f(i) - alpha * Ku(i));
      });

``mass_solve``
   Consistent-mass solve ``u_new = M^-1 f`` where the nodal mass ``m`` is itself
   an ``otinum`` (it carries sensitivity), so the per-node cost is dominated by
   ``otinum`` division (inverse plus multiply). This is where any alignment
   effect on the divide path would surface.

   .. code-block:: cpp

      Kokkos::parallel_for("mass_solve", n_nodes, KOKKOS_LAMBDA(int i) {
          u_new(i) = f(i) / m(i);                      // m is Kokkos::View<T*>
      });

.. image:: ../_static/benchmarks/bench_alignment_source_update_gather.png
   :alt: FE-kernel alignment benchmark plot
   :width: 100%

The benchmark is built as two binaries because the real ``otinum`` alignment is
selected in the library headers:

.. code-block:: text

   bench_alignment_source_update_gather_natural  -> OTI_BENCHMARK_NATURAL_ALIGNMENT
   bench_alignment_source_update_gather_aligned  -> default library alignment

Both variants compute the same result -- the per-kernel checksums match across
natural and aligned -- so any timing difference is purely the alignment rule and
not a change in the math.

An ``otinum<M,N,Coeff>`` stores its coefficients contiguously in the object.
Alignment controls the address boundary where each object starts in memory. The
ordinary C++ layout for a coefficient array is naturally aligned to
``alignof(Coeff)``: typically 4 bytes for ``float`` and 8 bytes for ``double``.
The optimized library layout conditionally promotes the object alignment to 8,
16, or 32 bytes when that can be done without changing ``sizeof(otinum)``.

Mechanically, this is done on the ``otinum`` type itself:

.. code-block:: cpp

   template <int M, int N, class Coeff>
   class alignas(detail::otinum_alignment<
       Coeff, detail::tables<M, N>::ncoeffs>()) otinum {
       Coeff c_[detail::tables<M, N>::ncoeffs];
   };

The helper sees only the coefficient type and coefficient count, and applies a
deliberately conservative rule:

.. code-block:: text

   bytes = ncoeffs * sizeof(Coeff)

   if bytes is a multiple of 32: align to 32 bytes
   else if bytes is a multiple of 16: align to 16 bytes
   else if bytes is a multiple of 8: align to at least 8 bytes
   else: keep natural coefficient alignment

The 32-byte rung targets the single-instruction 256-bit loads of NVIDIA
Blackwell (CUDA 13+). On pre-Blackwell GPUs -- including the GTX 1650 these
measurements use -- 32-byte alignment compiles to code identical to 16-byte
alignment, so the results on this page are unaffected by which of the two a
shape lands on.

The ``bytes`` test is what keeps the object size unchanged. C++ object sizes
must be multiples of their alignment. If a 32-byte object is promoted from
8-byte to 32-byte alignment, ``sizeof`` is already valid because ``32 % 32 ==
0``. If a 24-byte float object is promoted from 4-byte to 8-byte alignment,
``24 % 8 == 0``. But a 20-byte float object cannot be promoted to 8, 16, or 32
without adding tail padding, so it keeps natural alignment. In an array, this
also means every element remains correctly aligned: the first object starts on
the requested boundary, and each next object is exactly ``sizeof(otinum)`` bytes
later, still on that boundary.

The reason to do this is that the compiler and GPU memory path can treat the
coefficient block as starting on a natural vector-load boundary. A four-float
``otinum<3,1,float>`` is 16 bytes; when the type is 16-byte aligned, loading or
storing that object can map cleanly to 128-bit operations instead of a sequence
of smaller or potentially misaligned accesses. The same idea applies at 8 bytes
for shapes that cannot reach a 16-byte boundary without padding.

The benchmark covers both ways a kernel touches OTI numbers. In the *scattered*
gather, each thread issues its own independently addressed OTI number loads, and
promotion lets each of them go out as a few wide instructions instead of many
narrow ones. The three pointwise kernels are the contiguous case: adjacent
threads read and write neighbouring OTI numbers in order. Promotion changes their
generated code too, because each thread stores its result (and, in the nodal
update, loads its operands) with fewer, wider instructions. For
``otinum<3,3,float>``, ``source_expression`` stores its result with five 128-bit
instructions in the aligned build and twenty 32-bit instructions in the natural
build, and those stores are the only memory instructions that differ between the
two. Whether fewer memory instructions make a kernel faster depends on how much
of its time goes to memory, and the results below differ by precision for that
reason.

There is no padding step in this rule. Near-miss sizes are not rounded up to the
next alignment boundary. That matters for arrays of structs: padding every OTI
number can improve individual loads in some cases, but it also increases memory
traffic and can reduce useful bandwidth.

For the shapes this benchmark sweeps:

.. code-block:: text

   otinum<3,1,double>:  ncoeffs=4,  bytes=32   natural=8, aligned=32  (promoted)
   otinum<3,1,float>:   ncoeffs=4,  bytes=16   natural=4, aligned=16  (promoted)

   otinum<4,1,double>:  ncoeffs=5,  bytes=40   natural=8, aligned=8   (unchanged)
   otinum<4,1,float>:   ncoeffs=5,  bytes=20   natural=4, aligned=4   (unchanged)

   otinum<8,1,double>:  ncoeffs=9,  bytes=72   natural=8, aligned=8   (unchanged)
   otinum<8,1,float>:   ncoeffs=9,  bytes=36   natural=4, aligned=4   (unchanged)

   otinum<16,1,double>: ncoeffs=17, bytes=136  natural=8, aligned=8   (unchanged)
   otinum<16,1,float>:  ncoeffs=17, bytes=68   natural=4, aligned=4   (unchanged)

   otinum<3,2,double>:  ncoeffs=10, bytes=80   natural=8, aligned=16  (promoted)
   otinum<3,2,float>:   ncoeffs=10, bytes=40   natural=4, aligned=8   (promoted)

   otinum<3,3,double>:  ncoeffs=20, bytes=160  natural=8, aligned=32  (promoted)
   otinum<3,3,float>:   ncoeffs=20, bytes=80   natural=4, aligned=16  (promoted)

The ``(unchanged)`` shapes are the rule's own control group: for ``<4,1>``,
``<8,1>``, and ``<16,1>`` the byte count is not a multiple the rule can promote,
so the natural and aligned binaries compile to identical layout. Any timing
difference on those shapes is run-to-run noise, not alignment -- a useful sanity
check when reading the plot. The plot shades the promoted ``ncoeffs`` columns
(those whose byte count reaches an 8-byte or wider boundary, i.e. even
``ncoeffs``) so the control shapes stand out as the unshaded columns where the
natural and aligned lines should coincide.

Alignment is a memory-layout optimization, not an arithmetic one: it does not
change the number of product terms, the number of coefficients, or the
mathematical result. It only changes how friendly the array element address is
to the backend, so its effect depends entirely on how a kernel touches memory.

The GTX 1650 results bear that out kernel by kernel. The clear, repeatable
signal is in the gather-bound operator apply, largest for the big OTI numbers and for
the shapes promoted to a full 16-byte boundary (the ``float`` ``<3,1>`` and
``<3,3>`` OTI numbers, which are exact 16-byte multiples):

.. code-block:: text

   stencil_gather, natural -> aligned ns_per_node (lower is better):
     <3,1> double   6.46 ->  5.44  (1.19x)    float   3.26 ->  1.14  (2.85x)
     <3,2> double  14.90 -> 13.45  (1.11x)    float   7.00 ->  4.15  (1.69x)
     <3,3> double  88.89 -> 35.50  (2.50x)    float  25.84 ->  8.46  (3.06x)

This is exactly where alignment should help: each thread issues many scattered
neighbor OTI-number loads, so promoting the OTI number to a 16-byte boundary lets the backend
issue them as wide 128-bit loads.

The pointwise kernels move far less memory per node, and their result depends on
the precision:

.. code-block:: text

   pointwise kernels, natural / aligned time (above 1 means aligned is faster):
                                <3,1>            <3,2>            <3,3>
                            double  float    double  float    double  float
     source_expression       1.01   0.96      1.01   2.10      1.01   3.90
     operator_chain_update   0.99   1.01      1.19   1.07      1.62   1.79
     mass_solve              1.06   1.01      1.08   1.23      1.08   1.65

At ``<3,1>`` all three stay within about 6% of neutral. At orders 2 and 3 the float
kernels gain from the wider stores, up to ``3.90x`` for ``source_expression`` at
``<3,3>``. In double, ``source_expression`` and ``mass_solve`` stay within about 8%
of neutral, and only the nodal update, which also loads three OTI numbers per node,
gains more (``1.19x`` and ``1.62x``). That split is consistent with what bounds
each kernel on this GPU: its double-precision arithmetic is far slower than its
single-precision arithmetic (the multiplication in the arithmetic benchmark above
takes 35 to 37 times longer in double), so the double kernels spend their time
on arithmetic and the float kernels on memory. As predicted by the shape table,
the ``<4,1>``, ``<8,1>``, and ``<16,1>`` control shapes stay within 2% of
``1.00x`` in every kernel, because natural and aligned compile to identical
layout there.

Read each kernel on its own rather than collapsing the plot into a single
number. This benchmark is the generated-code and coalescing diagnostic for the
conditional alignment rule: it isolates *where* per-object alignment changes the
issued memory transactions, not what any particular end-to-end solve will gain.
The scattered stencil gather is the memory-bound part of an explicit FE step, so
a first-order application built from these kernels picks up the alignment
benefit in proportion to how much of its runtime is that gather -- which is why
the float ``<3,1>`` gather at ``2.85x`` matters far more than the pointwise
kernels, which are near neutral at that shape. It is not a replacement for
measuring the full solve.

To inspect the register-pressure side directly, build the CUDA targets and run:

.. code-block:: console

   cuobjdump --dump-resource-usage \
     build-cuda/benchmarks/bench_alignment_source_update_gather_aligned | c++filt

Compare that with ``bench_alignment_source_update_gather_natural`` and look for
the ``source_expression_kernel``, ``operator_chain_update_kernel``,
``stencil_gather_kernel``, and ``mass_solve_kernel`` functors.

Layout
------

``bench_layout`` asks, for the same arithmetic, whether OTI values should be
stored as an array-of-structs (``Kokkos::View<otinum*>``, each OTI number contiguous)
or coefficient-major as ``oti::soa_span`` (all coefficient-0 values, then all
coefficient-1 values, and so on). One templated kernel drives both layouts
through a common ``load``/``store`` surface, so only the storage changes. The
metric is useful GB/s (useful coefficient bytes moved divided by time), higher
is better, and both layouts compute the same result. It measures two access
patterns:

``stream``
   A contiguous ``y = a*x + y`` over the OTI numbers -- the pure-coalescing question.

   .. code-block:: cpp

      Kokkos::parallel_for("stream", n, KOKKOS_LAMBDA(int i) {
          T xi = x.load(i);                            // load = AoS or SoA
          T yi = y.load(i);
          for (int k = 0; k < T::ncoeffs; ++k)
              yi[k] = a * xi[k] + yi[k];
          y.store(i, yi);
      });

``gather``
   Each element sums 8 neighbor OTI numbers at scattered offsets, like a stencil
   matvec. AoS reads each neighbor as one contiguous (possibly wide) OTI number; SoA
   reads it as ``ncoeffs`` coalesced loads.

   .. code-block:: cpp

      Kokkos::parallel_for("gather", n, KOKKOS_LAMBDA(int i) {
          T acc{};
          for (int j = 0; j < 8; ++j) {
              T nb = x.load((i + neighbor_offset(j)) % n);
              for (int k = 0; k < T::ncoeffs; ++k)
                  acc[k] += nb[k];
          }
          y.store(i, acc);
      });

.. image:: ../_static/benchmarks/bench_layout.png
   :alt: Layout benchmark plot
   :width: 100%

This is access-pattern guidance, not a universal rule. For small OTI numbers the two
layouts are within noise in both patterns (``<3,1>`` and ``<2,2>`` sit at about
``1.00x``). The decisive case is the large OTI number, where AoS coalescing collapses
but SoA stays coalesced: streaming ``<4,3,float>`` is about ``4.2x`` faster as
SoA (``38 -> 158`` useful GB/s) and ``<4,3,double>`` about ``2.6x``; the gather
shows the same at large OTI numbers (``<4,3,float>`` about ``4.1x``). But small and
medium gathers favor AoS, because each neighbor is a single contiguous OTI number load:
``<3,1,float>`` gather is about ``1.2x`` faster as AoS. So a gather-bound kernel
over small OTI numbers is the one case where the contiguous AoS OTI number wins, even though
the streaming advice for large OTI numbers points the other way at SoA.

Fused Operations
----------------

``bench_fused`` isolates the fused accumulation helpers against the equivalent
operator chains, on a compute-bound, register-resident kernel (arithmetic,
alignment, and layout all held fixed). Both forms compute the same value; the
fused form avoids the intermediate ``otinum`` temporaries the operator chain
materializes. The metric is ``ns_per_op``, lower is better, and the variant
axis is ``chain`` vs ``fused`` over two patterns:

``axpy``
   ``t = a*x + t``  versus  ``oti::axpy(t, a, x)`` (``a`` a scalar).

``fma``
   ``t = t + x*y``  versus  ``oti::fma_into(t, x, y)`` (``x``, ``y`` both OTI numbers).

.. image:: ../_static/benchmarks/bench_fused.png
   :alt: Fused operation benchmark plot
   :width: 100%

``axpy`` is essentially neutral everywhere (about ``1.00x``): a scalar-times-OTI-number
plus an OTI number leaves little temporary traffic to remove. The library's third helper,
``scale_add`` (which returns ``a + s*b`` instead of accumulating in place), is the
same scalar-scaled add and is not given its own variant for that reason -- it
lands in the same neutral bucket as ``axpy``, which represents it here. The
multiply-accumulate
``fma`` is where fusing pays, because ``fma_into`` eliminates the ``x*y`` product
temporary: on the GTX 1650 it is about ``1.40x`` faster at ``<3,1,double>``,
``1.36x`` at ``<2,2>`` and ``<3,2>``, easing to about ``1.2x`` for the larger
OTI numbers and toward neutral by ``<4,4>``, where the per-op arithmetic dwarfs the one
saved temporary. ``float`` follows the same curve. So reach for ``fma_into`` in
repeated multiply-accumulate kernels; ``axpy`` is a readability helper, not a
speedup.

Reading The Plots Together
--------------------------

The arithmetic plot is the main naive-versus-optimized story: lookup tables
remove repeated multi-index reconstruction, and unrolled folds keep the kernel
in registers at the shapes where the compiler no longer unrolls the table loop
on its own.

The algorithm plot holds the tables fixed and changes the algorithm. In
registers, one-pass division and the function recurrences save up to a further
``3x`` and ``4x``. Streaming kernels keep that gain where arithmetic is the
bottleneck and not where memory is.

The alignment plot is read kernel by kernel, not as one number: the conditional
alignment rule pays off most consistently where a kernel issues scattered OTI
number loads -- the matrix-free operator apply, largest for big OTI numbers and
shapes promoted to a full 16-byte boundary. The pointwise source, update, and
mass-solve kernels stay near neutral at first order and in double, and gain in
float at orders 2 and 3, where their wider stores matter.

The layout plot explains why SoA is not automatically faster. Coefficient-major
storage can improve coalescing for streaming larger coefficient arrays, while
small scattered gathers may still prefer AoS because each neighbor is loaded as
one contiguous OTI number.

The fused-operation plot measures expression shape rather than algebra table
construction. ``fma_into`` is most relevant to repeated multiply-accumulate
kernels, while ``axpy`` measures essentially neutral.

Read together, the plots split by kernel regime rather than competing. OTI-number
size and access pattern decide which lever even applies. For large, memory-bound
OTI numbers the gains come from the memory optimizations -- alignment, most of all
on scattered gathers, and the AoS/SoA layout choice on streaming -- with arithmetic unrolling
amortizing the larger product table. For small, compute-bound OTI numbers the memory
path is already efficient (small OTI numbers are aligned and coalesce well), so the
remaining lever is removing arithmetic temporaries with ``fma_into`` -- which is
exactly why it pays at ``<3,1>`` and ``<2,2>`` and fades to neutral by ``<4,4>``.
A kernel's shape therefore tells you which plot to read first.

Each of these is one optimization measured in isolation. To see them stacked in
a real, end-to-end solve, see :doc:`heat_equation`.

Running Your Own Investigations
-------------------------------

Every benchmark is a standalone binary you can run with your own inputs and plot
on its own. The workflow is always the same: choose the algebra shapes and
problem size, save the binary's CSV, then point the plotter at that CSV.

Custom inputs
~~~~~~~~~~~~~

Three flags work on every benchmark:

* ``--shapes M,N ...`` runs only these algebra shapes. Each binary precompiles a
  fixed set -- the shapes in ``benchmarks/bench_shapes.def`` (the first-order
  sweep ``<1,1>``..``<20,1>`` plus the mixed-order figure shapes ``<2,2>``,
  ``<3,2>``, ``<3,3>``, ``<4,3>``, ``<4,4>``) -- so the flag selects a subset
  with no rebuild. To probe a shape *outside* that set, add an
  ``OTI_BENCH_SHAPE(M, N)`` line and rebuild; compile time grows with the shape
  count and, far more steeply, with the order ``N``. The alignment benchmark
  needs ``M >= 3`` (its kernels seed three spatial variables) and skips
  lower-``M`` shapes.
* ``--nodes <count>`` sets the problem size (element/node count).
* ``--repetitions <count>`` sets the pooled sample count (default 11).

The older positional form still works -- problem size, then repetition count,
then a benchmark-specific ``target_ms`` -- and flags may follow it; a binary run
with no arguments uses built-in defaults.

Run, save, and plot one benchmark
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A binary prints its CSV to standard output and does **not** save a file on its
own, so redirect to keep the run and then plot that file. The plotter writes the
figure next to its input CSV as ``<name>.png`` and ``<name>.pdf`` -- so
``/tmp/align.csv`` produces ``/tmp/align.png`` and ``/tmp/align.pdf`` -- unless
you pass ``--output-dir DIR``. Use ``--x M`` when the run sweeps the variable
count; the plotter otherwise defaults to ``--x ncoeffs`` and also accepts
``--x nproducts``, re-reading an existing CSV against a different axis without
re-running it.

``layout`` and ``fused`` are a single binary each:

.. code-block:: console

   ./build-cuda/benchmarks/bench_layout --nodes 1000000 --shapes 1,1 5,1 10,1 20,1 > /tmp/layout.csv
   python3 benchmarks/plot_benchmark.py /tmp/layout.csv --x M

.. code-block:: console

   ./build-cuda/benchmarks/bench_fused --nodes 16384 --shapes 1,1 5,1 10,1 20,1 > /tmp/fused.csv
   python3 benchmarks/plot_benchmark.py /tmp/fused.csv --x M

``arithmetic`` (three paths and the library) and ``alignment`` (two alignment
rules) are several binaries, one per variant. Append them into one CSV with ``>>`` -- the plotter
skips the repeated header lines -- then plot it the same way:

.. code-block:: console

   ./build-cuda/benchmarks/bench_arithmetic_naive    --nodes 16384 --shapes 1,1 5,1 10,1 20,1 >  /tmp/arith.csv
   ./build-cuda/benchmarks/bench_arithmetic_lookup   --nodes 16384 --shapes 1,1 5,1 10,1 20,1 >> /tmp/arith.csv
   ./build-cuda/benchmarks/bench_arithmetic_unrolled --nodes 16384 --shapes 1,1 5,1 10,1 20,1 >> /tmp/arith.csv
   python3 benchmarks/plot_benchmark.py /tmp/arith.csv --x M

Append the output of ``bench_arithmetic_library`` as well to draw the library as
a fourth line.

.. code-block:: console

   ./build-cuda/benchmarks/bench_alignment_source_update_gather_natural --nodes 68921 --shapes 3,1 8,1 16,1 20,1 >  /tmp/align.csv
   ./build-cuda/benchmarks/bench_alignment_source_update_gather_aligned --nodes 68921 --shapes 3,1 8,1 16,1 20,1 >> /tmp/align.csv
   python3 benchmarks/plot_benchmark.py /tmp/align.csv --x M

Run the whole suite at once
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``run_benchmarks.py`` forwards the same ``--shapes``, ``--nodes``, and
``--repetitions`` flags to every binary, writes one ``bench_<name>.csv`` per
benchmark into ``benchmarks/results/`` (two for arithmetic:
``bench_arithmetic.csv`` with the three paths, and
``bench_arithmetic_algorithms.csv`` with ``reference`` and ``library``), and
handles the multi-binary concatenation for you:

.. code-block:: console

   python3 benchmarks/run_benchmarks.py --nodes 16384 \
     --shapes 1,1 2,1 3,1 4,1 5,1 6,1 7,1 8,1 9,1 10,1 \
              11,1 12,1 13,1 14,1 15,1 16,1 17,1 18,1 19,1 20,1
   python3 benchmarks/plot_benchmark.py benchmarks/results/bench_arithmetic.csv --x M

Add ``--runs N`` to relaunch each binary ``N`` times and pool the rows -- the
plotter takes the median over all ``N * repetitions`` samples, which captures
cold-start and clock-state variance that back-to-back repetitions do not. Add
``--allow-non-cuda`` to collect numbers from a Serial/OpenMP (CPU) build.

Running with no ``--shapes`` sweeps every precompiled shape. The figures earlier
on this page came from a smaller subset: ``--shapes 3,1 2,2 3,2 3,3 4,3 4,4`` for
arithmetic, fused, and layout, and ``--shapes 3,1 4,1 8,1 16,1 3,2 3,3`` for
alignment.
