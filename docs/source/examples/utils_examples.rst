Utility Integral Examples
=========================

These utility examples are lightweight numerical checks for line and contour
integrals in the complex plane. They live under ``examples/utils/``.

Complex Line Integral
---------------------

``examples/utils/complex_line_integral_demo.py``

Checks path-independence for an entire integrand, verifies
``\oint (1/z) dz = 2\pi i`` around the origin, and confirms zero integral when
the pole lies outside the contour.

Run::

   python examples/utils/complex_line_integral_demo.py

Cauchy Integral Formula
-----------------------

``examples/utils/cauchy_integral_formula_demo.py``

Verifies Cauchy's formula numerically:
``\oint f(z)/(z-z0) dz = 2\pi i f(z0)`` for analytic test functions.

Run::

   python examples/utils/cauchy_integral_formula_demo.py

Cauchy Derivative Formulas
--------------------------

``examples/utils/cauchy_integral_derivative_demo.py``

Verifies derivative forms:

* ``\oint f(z)/(z-z0)^2 dz = 2\pi i f'(z0)``
* ``\oint f(z)/(z-z0)^3 dz = (2\pi i/2!) f''(z0)``

Run::

   python examples/utils/cauchy_integral_derivative_demo.py

Winding Number
--------------

``examples/utils/winding_number_demo.py``

Shows ``\oint dz/(z-a) = 2\pi i n`` for different winding numbers
(``n = 0, 1, 2, -1``).

Run::

   python examples/utils/winding_number_demo.py

Multiple Residues
-----------------

``examples/utils/multi_residue_demo.py``

Integrates a rational function with several poles and compares the numerical
result to ``2\pi i`` times the sum of residues inside each contour.

Run::

   python examples/utils/multi_residue_demo.py

Contour Deformation
-------------------

``examples/utils/contour_deformation_demo.py``

Shows that same-side deformations preserve an open-path integral and that
crossing/enclosing a pole changes the value by the expected residue term.

Run::

   python examples/utils/contour_deformation_demo.py

Area from Contour Integrals
---------------------------

``examples/utils/greens_theorem_area_demo.py``

Computes area using ``A = (1/(2i)) \oint \bar{z} dz`` and validates against
exact circle/ellipse areas.

Run::

   python examples/utils/greens_theorem_area_demo.py
