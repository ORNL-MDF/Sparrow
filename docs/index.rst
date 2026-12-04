Sparrow Documentation
=====================

Sparrow is a header-only C++ library for static OTI numbers stored as truncated
multivariate Taylor polynomials. The primary type is
``oti::otinum<M, N, Coeff = double>``, where ``M`` is the number of variables,
``N`` is the maximum total derivative order, and ``Coeff`` selects the
floating-point coefficient type.

The source code is hosted on GitHub at
`ORNL-MDF/Sparrow <https://github.com/ORNL-MDF/Sparrow>`_.
:ref:`installation:Getting The Code` shows how to clone the repository and what
tools each workflow needs.

Automatic differentiation is a useful tool for computing sensitivities, but
introducing derivative calculations into existing C++ simulation codes can
require substantial source-code modification. Sparrow provides a compact
header-only implementation of order-truncated imaginary (OTI) numbers for
hypercomplex automatic differentiation.

An OTI algebra ``OTI_m^n`` propagates derivative information with respect to
``m`` independent variables through total order ``n``. One overloaded model
evaluation can return the function value and the corresponding sensitivities.
The library provides overloaded arithmetic and elementary functions so many
numerical kernels can be differentiated by changing selected scalar types
rather than rewriting the kernel logic.

The implementation includes focused C++ unit tests, Python examples for
visualization and experimentation, single- and double-precision coefficient
storage, and an optional Kokkos-enabled path for CPU and GPU backends. A
built-in validity layer treats any OTI number as a local surrogate model and reports
the region over which its predictions stay within a tolerance
(:doc:`tutorials/validity`). Together, these pieces provide a practical
workflow for obtaining sensitivities from C++ simulation codes.

Suggested Reading Path
----------------------

If you are new to the project:

* Start with :doc:`installation`: clone the repository, compile and run the
  smallest complete C++ example, and set up the optional workflows you need
  (local tests, Python bindings, Kokkos builds, documentation builds).
* Work through :doc:`tutorials/basic_usage` for a fuller derivative check.
* Use :doc:`api/index` when you need coefficient semantics, layout details, or
  generated C++ API reference pages.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/index
   tutorials/basic_usage
   tutorials/float_coefficients
   tutorials/directional_derivatives
   tutorials/validity
   tutorials/cmake_package
   tutorials/python_bindings
   tutorials/kokkos_cpu
   tutorials/kokkos_gpu
   tutorials/soa_layout
   tutorials/mpi/index
   tutorials/integration
   tutorials/checking_an_integration

.. toctree::
   :maxdepth: 2
   :caption: Numerical Examples

   numerical_examples/index

.. toctree::
   :maxdepth: 2
   :caption: Benchmarks

   benchmarks/index

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index

.. toctree::
   :maxdepth: 2
   :caption: Reports

   coverage

Status
------

The C++ scalar library is header-only. Python bindings and Kokkos support are
optional build paths layered on top of the same headers.

Reports
-------

When documentation deployment is enabled, the CI documentation build publishes
the coverage report with the hosted site. Local documentation builds can use
the same path after generating coverage:

.. raw:: html

   <p><a href="generated/coverage/index.html">Open the coverage report</a></p>
