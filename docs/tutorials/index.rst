Tutorials
=========

These tutorials focus on practical workflows:

* :doc:`basic_usage` verifies first- and second-order derivatives against
  analytic values.
* :doc:`float_coefficients` shows how to use ``float`` storage instead of the
  default ``double`` storage.
* :doc:`directional_derivatives` shows how to seed a line through a larger
  physical input space and compute derivatives along that direction.
* :doc:`diagonal_oti` introduces ``diagnum``, the OTI number that keeps only
  the derivatives along each direction: gradients, Hessian diagonals and
  Laplacians without the mixed terms.
* :doc:`validity` uses an OTI number as a local surrogate model and asks how far it
  can be trusted: prediction, error estimate, a tolerance-budget trust check,
  per-variable reach, and error attribution.
* :doc:`cmake_package` builds a separate CMake project against an installed
  copy of the library through ``find_package(otinum)``.
* :doc:`python_bindings` uses the optional Python module: bound types,
  multi-index access, adding new instantiations, and plotting with
  Matplotlib.
* :doc:`kokkos_cpu` and :doc:`kokkos_gpu` build the Kokkos smoke test on CPU
  and CUDA backends.
* :doc:`soa_layout` stores arrays of OTI numbers coefficient-major for
  coalesced GPU access, introduces the library's conditional object alignment,
  and explains when each helps and when it hurts.
* :doc:`mpi/index` distributes OTI numbers across MPI ranks: a committed
  ``MPI_Datatype`` for one OTI number, an embarrassingly-parallel gather, a datatype
  confidence test, and the same gather for GPU-resident OTI numbers.
* :doc:`integration` is the culmination: bringing Sparrow into a real
  application that stacks **MPI** for distribution and **Kokkos** for on-node /
  GPU parallelism -- the dependency model, the device transport pattern, the
  CMake recipe, and the toolchain pitfalls.
* :doc:`checking_an_integration` checks a ``double`` to ``otinum`` swap two
  ways: the real parts against the ``double`` build, bit for bit, and the
  derivatives against finite differences.

The first four tutorials are ordinary C++ programs and include their expected
terminal output. The Kokkos tutorials focus on backend configuration and test
execution.

.. toctree::
   :maxdepth: 1

   basic_usage
   float_coefficients
   directional_derivatives
   diagonal_oti
   validity
   cmake_package
   python_bindings
   kokkos_cpu
   kokkos_gpu
   soa_layout
   mpi/index
   integration
   checking_an_integration
