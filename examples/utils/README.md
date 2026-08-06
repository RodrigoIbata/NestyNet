# Utils Examples

This directory contains small utility-focused validation scripts.

## Verified Example

### `examples/utils/integration_demo.py`
- Validates `G_Model` integration helpers against high-order Gauss-Legendre quadrature.
- Checks:
  - `integrate_dim(...)`
  - `integrate_mapped_axis(...)` with a rotation map
- Exits with non-zero status if the maximum absolute error exceeds the configured tolerance.

### `examples/utils/complex_line_integral_demo.py`
- Validates numerical complex line integrals with contour parameterizations in the complex plane.
- Checks:
  - Path-independence on an entire integrand: `\int 2z\,dz` between fixed endpoints on two different paths
  - Residue theorem on a closed contour: `\oint (1/z)\,dz = 2\pi i`
  - Pole outside contour: `\oint (1/(z-z_outside))\,dz = 0`
- Uses composite Simpson quadrature and exits with non-zero status if the maximum absolute error exceeds the configured tolerance.

### `examples/utils/cauchy_integral_formula_demo.py`
- Verifies Cauchy's integral formula numerically:
  - `\oint f(z)/(z-z0)\,dz = 2\pi i\,f(z0)`
- Includes checks for an exponential and a polynomial analytic function.

### `examples/utils/cauchy_integral_derivative_demo.py`
- Verifies derivative forms of Cauchy's formula:
  - `\oint f(z)/(z-z0)^2\,dz = 2\pi i\,f'(z0)`
  - `\oint f(z)/(z-z0)^3\,dz = (2\pi i/2!)\,f''(z0)`

### `examples/utils/winding_number_demo.py`
- Demonstrates winding-number dependence for `\oint dz/(z-a)`.
- Checks `n=0,1,2,-1` and matches `2\pi i n`.

### `examples/utils/multi_residue_demo.py`
- Integrates a rational function with multiple poles and fixed residues.
- Compares numerical contour integrals to `2\pi i` times the residue sum inside each contour radius.

### `examples/utils/contour_deformation_demo.py`
- Shows contour deformation behavior with a single pole:
  - Same homotopy class (no singularity crossed): integral unchanged.
  - Upper-minus-lower path enclosing a pole once clockwise: shift by `-2\pi i`.

### `examples/utils/greens_theorem_area_demo.py`
- Computes enclosed area from contour integrals using:
  - `Area = (1/(2i)) \oint \bar{z}\,dz`
- Validates against exact circle and ellipse areas.

## Running

```bash
python examples/utils/integration_demo.py
python examples/utils/complex_line_integral_demo.py
python examples/utils/cauchy_integral_formula_demo.py
python examples/utils/cauchy_integral_derivative_demo.py
python examples/utils/winding_number_demo.py
python examples/utils/multi_residue_demo.py
python examples/utils/contour_deformation_demo.py
python examples/utils/greens_theorem_area_demo.py
```

Useful knobs:
- `INTEGRATION_DEMO_Q`
- `INTEGRATION_DEMO_TOL`
- `INTEGRATION_DEMO_BATCH`
- `INTEGRATION_DEMO_THETA`
- `INTEGRATION_DEMO_AXIS_LO`
- `INTEGRATION_DEMO_AXIS_HI`
- `INTEGRATION_DEMO_MAP_LO`
- `INTEGRATION_DEMO_MAP_HI`
- `COMPLEX_LINE_DEMO_N` (must be even)
- `COMPLEX_LINE_DEMO_TOL`
- `COMPLEX_LINE_DEMO_RADIUS`
- `COMPLEX_LINE_DEMO_BEND`
- `CAUCHY_FORMULA_DEMO_N`
- `CAUCHY_FORMULA_DEMO_TOL`
- `CAUCHY_FORMULA_DEMO_RADIUS`
- `CAUCHY_DERIVATIVE_DEMO_N`
- `CAUCHY_DERIVATIVE_DEMO_TOL`
- `CAUCHY_DERIVATIVE_DEMO_RADIUS`
- `WINDING_DEMO_N`
- `WINDING_DEMO_TOL`
- `WINDING_DEMO_RADIUS`
- `MULTI_RESIDUE_DEMO_N`
- `MULTI_RESIDUE_DEMO_TOL`
- `MULTI_RESIDUE_DEMO_SMALL_RADIUS`
- `MULTI_RESIDUE_DEMO_LARGE_RADIUS`
- `CONTOUR_DEFORM_DEMO_N`
- `CONTOUR_DEFORM_DEMO_TOL`
- `GREENS_AREA_DEMO_N`
- `GREENS_AREA_DEMO_TOL`
- `GREENS_AREA_DEMO_RADIUS`
- `GREENS_AREA_DEMO_A`
- `GREENS_AREA_DEMO_B`

## Limitations

- This is a numerical consistency check, not a physics example.
- It tests one random model realization per run.
