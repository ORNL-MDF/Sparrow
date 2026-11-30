# Sparrow

**Performance-portable higher-order automatic differentiation in C++.**

Sparrow is a header-only C++17 library for **order-truncated imaginary (OTI)
numbers** — truncated multivariate Taylor polynomials for forward-mode automatic
differentiation. A single overloaded model evaluation returns the function value
together with its derivatives, so many numerical kernels can be differentiated
by changing selected scalar types instead of rewriting the kernel logic.

For the original OTI library, see
[`mauriaristi/otilib`](https://github.com/mauriaristi/otilib).

The project name is Sparrow, and its Python distribution is named `sparrow-ad`.
To preserve compatibility, the established C++ namespace and headers, CMake
package and target, and Python import module continue to use `oti` and `otinum`.

The core type is `oti::otinum<M, N, Coeff = double>`: `M` independent variables,
total derivative order `N`, and coefficient type `Coeff` (`double` or `float`).
Shapes are fixed at compile time and coefficients are stored inline — `std::array`
in normal builds, `Kokkos::Array` in Kokkos builds.

## At a glance

```cpp
#include "otinum/otinum.hpp"

using T = oti::otinum<2, 2>;        // 2 variables, derivatives through order 2

T x = T::variable(0, 1.5);
T y = T::variable(1, 0.3);
T f = oti::sin(x * y) + oti::exp(x);

f.real();           // function value
f.partial({1, 0});  // df/dx
f.partial({1, 1});  // d2f/dxdy
```

There is no build step: add `include/` to your compiler search path (`-I include`)
and include the umbrella header `otinum/otinum.hpp`.

## Documentation

**The full documentation is published at
[ornl-mdf.github.io/Sparrow](https://ornl-mdf.github.io/Sparrow/).**
It is built from [`docs/`](docs/) with Sphinx and redeployed automatically on every
push to `master`.

- **Getting started** —
  [installation and a first example](https://ornl-mdf.github.io/Sparrow/installation.html),
  then the
  [basic usage tutorial](https://ornl-mdf.github.io/Sparrow/tutorials/basic_usage.html).
- **Tutorials** —
  [float coefficients](https://ornl-mdf.github.io/Sparrow/tutorials/float_coefficients.html),
  [directional derivatives](https://ornl-mdf.github.io/Sparrow/tutorials/directional_derivatives.html),
  [CMake packaging](https://ornl-mdf.github.io/Sparrow/tutorials/cmake_package.html),
  [Python bindings](https://ornl-mdf.github.io/Sparrow/tutorials/python_bindings.html),
  [Kokkos on CPU](https://ornl-mdf.github.io/Sparrow/tutorials/kokkos_cpu.html) and
  [GPU](https://ornl-mdf.github.io/Sparrow/tutorials/kokkos_gpu.html), and
  [coefficient-major (SoA) storage](https://ornl-mdf.github.io/Sparrow/tutorials/soa_layout.html).
- **API reference** —
  [core API and coefficient semantics](https://ornl-mdf.github.io/Sparrow/api/index.html),
  and [choosing M and N](https://ornl-mdf.github.io/Sparrow/api/choosing_m_and_n.html)
  (the compile-time cost of each shape).
- **Benchmarks** — the
  [GPU optimization workflow](https://ornl-mdf.github.io/Sparrow/benchmarks/gpu_optimization_workflow.html)
  (arithmetic, alignment, layout, and fused-operation isolation studies) and the
  [end-to-end heat-equation study](https://ornl-mdf.github.io/Sparrow/benchmarks/heat_equation.html).

## Features

- Forward-mode AD through operator overloading, plus the full `<cmath>` surface and
  a `std::numeric_limits` specialization, so generic code can substitute
  `oti::otinum` for `double` without edits.
- Single- or double-precision coefficient storage (`oti::otinum<M, N, float>`).
- Optional **Kokkos** path for CPU and GPU backends.
- Optional **Python bindings** for a fixed grid of `(M, N)` instantiations.
- Fused accumulation helpers (`oti::axpy`, `oti::scale_add`, `oti::fma_into`) for
  hot loops.

## Building the tests and benchmarks

The headers need no build. To compile the focused unit tests, the optional Kokkos
paths, or the benchmark suite, see [installation](docs/installation.rst). In brief:

```sh
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

To build this documentation site locally (Doxygen + Sphinx), see
[Building These Docs](docs/installation.rst) in the installation guide.

## License

Sparrow is distributed under the
[Apache License 2.0 with LLVM Exceptions](LICENSE).
Questions may be directed to Samuel Roberts (samuel.roberts@utsa.edu),
Bruno Turcksin (turcksinbr@ornl.gov), or Benjamin C. Stump
(stumpbc@ornl.gov).
