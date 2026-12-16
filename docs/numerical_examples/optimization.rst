Optimization With The Hessian Diagonal
======================================

Quasi-Newton methods such as L-BFGS learn curvature from gradients alone,
which makes them sensitive to how the variables are scaled. The diagonal of
the Hessian measures that scaling directly, and one evaluation with
``oti::diagnum<n, 2>`` returns it together with the value and the gradient.
This example hands the diagonal to L-BFGS as its starting matrix and
minimizes the Rosenbrock function twice: in plain variables, and in variables
whose scales differ by four orders of magnitude. It is a proof of concept for
the diagonal OTI number of :doc:`../tutorials/diagonal_oti`.

The Problem
-----------

The chained Rosenbrock function of ``n = 16`` variables,

.. code-block:: text

   f(x) = sum_{i=1}^{n-1}  100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2

has its global minimum ``f = 0`` at ``x = (1, ..., 1)``. The optimizer works in
variables ``u`` with ``x_i = s_i u_i``:

* **plain variables:** ``s_i = 1``;
* **scaled variables:** ``s_i`` spaced logarithmically from ``0.01`` to
  ``100``, the same function with each variable expressed in a different
  unit.

Every run starts at ``u = 0`` and stops when ``f`` falls below ``1e-12`` or
after 2,000 iterations. The function also has a local minimum, with ``f`` near
3.99; starting at zero avoids it.

One Evaluation: Value, Gradient And Diagonal
--------------------------------------------

The objective is written once, as a template over its number type. Evaluated
with one direction per variable, the first-order terms of the result are the
gradient and the second-order terms are the Hessian diagonal:

.. literalinclude:: ../../examples/diagnum/rosenbrock_lbfgs.cpp
   :language: cpp
   :start-at: // Value, gradient and Hessian diagonal
   :end-before: double dot(

The program checks this diagonal against its closed form at a test point; the
two agree to roundoff.

Using The Diagonal
------------------

L-BFGS builds each step from a starting matrix, an estimate of the inverse
Hessian before any curvature has been learned, and corrects it with the steps
and gradient changes it has stored. The usual starting matrix is a multiple of
the identity: one scalar for every variable. Here it is the inverse of the
Hessian diagonal, one entry per variable:

.. literalinclude:: ../../examples/diagnum/rosenbrock_lbfgs.cpp
   :language: cpp
   :start-at: if (use_diagonal) {
   :end-before: for (std::size_t k = 0; k < pairs.size(); ++k) {
   :dedent: 8

The absolute value and the floor are safeguards. Away from the minimum a
second derivative of this function can be negative, and a negative entry would
turn the step uphill in that variable; an entry near zero would make the step
enormous.

Results
-------

.. image:: ../_static/numerical_examples/diagnum_rosenbrock.png
   :alt: Objective against iteration for L-BFGS with a scalar starting matrix and with the Hessian diagonal, in plain and scaled variables
   :width: 95%
   :align: center

.. list-table:: Iterations to reach ``f <= 1e-12``
   :header-rows: 1
   :widths: 30 35 35

   * - Variables
     - Scalar starting matrix
     - Hessian diagonal
   * - Plain
     - 90
     - 78
   * - Scaled
     - not reached (``f = 14.9`` after 2,000)
     - 83

In plain variables the diagonal changes little: 78 iterations against 90. In
scaled variables the scalar start makes no progress within 2,000 iterations,
while the diagonal start converges in 83, about as many as on the well-scaled
problem. The diagonal has absorbed the scaling. The stall is not a weakness of
this example's simple L-BFGS: SciPy's ``L-BFGS-B``, a library implementation
with a stronger line search, does not converge on the scaled problem either.
After 2,000 iterations it is at the same value, ``f = 14.9``.

What The Diagonal Does Not Do
-----------------------------

A diagonal OTI number carries no mixed derivatives, so the diagonal corrects
the scale of each variable and nothing else. The difficulty of the Rosenbrock
function itself is a curved valley that couples neighbouring variables, and
that is still left to the quasi-Newton updates. It is why the two counts for
plain variables are close.

This is a proof of concept: one test function, sixteen variables, a simple
backtracking line search. Sparrow differentiates in forward mode, so the cost
of each evaluation grows with the number of variables.

Running It
----------

The sources are in ``examples/diagnum/``. The program prints the iteration
counts and writes the convergence histories; the script draws the figure.

.. code-block:: console

   cd examples/diagnum
   mkdir -p data
   c++ -std=c++17 -O2 -I ../../include rosenbrock_lbfgs.cpp -o rosenbrock_lbfgs
   ./rosenbrock_lbfgs
   python plot_rosenbrock.py

.. code-block:: text

   Hessian diagonal, largest difference from the closed form: 0

   Rosenbrock function, 16 variables, start at zero
   variables           starting matrix   iterations    final f
   plain               scalar            90            7.14614e-13
   plain               diagonal          78            3.58795e-13
   scaled              scalar            2000 (cap)    14.8547
   scaled              diagonal          83            8.24274e-13
