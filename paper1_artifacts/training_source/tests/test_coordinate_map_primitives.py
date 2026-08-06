import pytest
import torch

from nestynet.coords import (
    ChainMap,
    LinearAffineMap,
    LogMonomialMap,
    QuadraticFormMap,
    check_coordinate_map_derivatives,
)


def test_linear_affine_map_rectangular_forward_and_derivatives():
    x = torch.tensor(
        [[1.0, 2.0, -1.0], [0.5, -0.25, 3.0]],
        dtype=torch.float64,
    )
    matrix = torch.tensor(
        [[1.0, -2.0, 0.5], [0.0, 3.0, 1.0]],
        dtype=torch.float64,
    )
    center = torch.tensor([0.25, -0.5, 1.0], dtype=torch.float64)
    offset = torch.tensor([1.5, -2.0], dtype=torch.float64)
    coord_map = LinearAffineMap(matrix, center=center, offset=offset)

    expected = (x - center) @ matrix.T + offset
    assert torch.allclose(coord_map.forward(x), expected)

    J = coord_map.jacobian(x)
    assert J.shape == (2, 2, 3)
    assert torch.allclose(J, matrix.unsqueeze(0).expand_as(J))

    w = torch.tensor([[0.3, -1.1], [2.0, 0.5]], dtype=torch.float64)
    H = coord_map.weighted_hessian(x, w)
    assert H.shape == (2, 3, 3)
    assert torch.allclose(H, torch.zeros_like(H))

    errors = check_coordinate_map_derivatives(coord_map, x, w=w, atol=1.0e-10, rtol=1.0e-10)
    assert errors["jacobian_max_abs"] < 1.0e-12
    assert errors["weighted_hessian_max_abs"] < 1.0e-12


def test_quadratic_form_map_multiple_forms_derivatives_and_weighted_hessian():
    x = torch.tensor(
        [[1.0, -0.5, 2.0], [0.25, 0.75, -1.0]],
        dtype=torch.float64,
    )
    forms = torch.tensor(
        [
            [[2.0, 0.5, 0.0], [0.5, -1.0, 0.25], [0.0, 0.25, 0.75]],
            [[0.0, 1.0, -0.25], [0.0, 0.5, 0.0], [0.75, 0.0, 1.5]],
        ],
        dtype=torch.float64,
    )
    center = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)
    coord_map = QuadraticFormMap(forms, center=center)
    Q = 0.5 * (forms + forms.transpose(-1, -2))
    v = x - center

    expected = torch.einsum("bi,kij,bj->bk", v, Q, v)
    assert torch.allclose(coord_map.forward(x), expected)

    w = torch.tensor(
        [
            [[0.3, -1.0], [0.25, 0.5]],
            [[1.5, 0.2], [-0.75, 2.0]],
        ],
        dtype=torch.float64,
    )
    expected_H = 2.0 * torch.einsum("bok,kij->boij", w, Q)
    assert torch.allclose(coord_map.weighted_hessian(x, w), expected_H)

    errors = check_coordinate_map_derivatives(coord_map, x, w=w, atol=1.0e-10, rtol=1.0e-10)
    assert errors["jacobian_max_abs"] < 1.0e-12
    assert errors["weighted_hessian_max_abs"] < 1.0e-12


def test_log_monomial_map_signed_domain_forward_and_derivatives():
    x = torch.tensor(
        [[2.0, -3.0, 1.5], [0.75, -1.25, 4.0]],
        dtype=torch.float64,
    )
    powers = torch.tensor(
        [[1.0, -2.0, 0.5], [0.0, 1.0, -1.0]],
        dtype=torch.float64,
    )
    signs = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64)
    coord_map = LogMonomialMap(powers, signs=signs, eps=1.0e-12)

    expected = torch.log(x * signs) @ powers.T
    assert torch.allclose(coord_map.forward(x), expected)

    expected_J = powers.unsqueeze(0) / x.unsqueeze(1)
    assert torch.allclose(coord_map.jacobian(x), expected_J)

    w = torch.tensor([[0.3, -1.0], [0.25, 0.5]], dtype=torch.float64)
    errors = check_coordinate_map_derivatives(coord_map, x, w=w, atol=1.0e-10, rtol=1.0e-10)
    assert errors["jacobian_max_abs"] < 1.0e-12
    assert errors["weighted_hessian_max_abs"] < 1.0e-12


def test_log_monomial_map_abs_domain_and_domain_errors():
    x = torch.tensor([[2.0, -3.0], [-0.75, 1.25]], dtype=torch.float64)
    powers = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    coord_map = LogMonomialMap(powers, domain="abs", eps=1.0e-12)

    assert torch.allclose(coord_map.forward(x), torch.log(x.abs()) @ powers.T)
    check_coordinate_map_derivatives(coord_map, x, w=torch.ones(2, 1, dtype=torch.float64))

    signed = LogMonomialMap(powers, signs=torch.ones(2, dtype=torch.float64), eps=1.0e-12)
    with pytest.raises(ValueError, match="violates domain"):
        signed.forward(x)


def test_chain_map_composes_new_primitives_with_weighted_hessian():
    x = torch.tensor(
        [[1.2, 0.8, -0.5], [0.7, 1.5, 2.0]],
        dtype=torch.float64,
    )
    linear = LinearAffineMap(
        torch.tensor([[1.0, 0.5, -0.25], [0.0, 1.0, 0.5]], dtype=torch.float64),
        center=torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64),
    )
    quadratic = QuadraticFormMap(
        torch.tensor(
            [
                [[1.0, 0.25], [0.25, 0.5]],
                [[-0.5, 0.1], [0.1, 2.0]],
            ],
            dtype=torch.float64,
        )
    )
    coord_map = ChainMap(linear, quadratic)
    w = torch.tensor([[0.5, -1.0], [1.25, 0.75]], dtype=torch.float64)

    errors = check_coordinate_map_derivatives(coord_map, x, w=w, atol=1.0e-10, rtol=1.0e-10)
    assert errors["jacobian_max_abs"] < 1.0e-12
    assert errors["weighted_hessian_max_abs"] < 1.0e-12


def test_coordinate_map_exports_are_available_from_adaptors_namespace():
    from nestynet import adaptors

    assert adaptors.LinearAffineMap is LinearAffineMap
    assert adaptors.QuadraticFormMap is QuadraticFormMap
    assert adaptors.LogMonomialMap is LogMonomialMap
