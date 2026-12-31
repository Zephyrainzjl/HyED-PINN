"""Differentiation of independent, batched field responses."""

from typing import Callable, NamedTuple, Optional

import torch
from torch import Tensor
from torch.autograd import grad


def derivative(field: Tensor, coordinate: Tensor) -> Tensor:
    """Keep a differentiable zero for coordinates absent from the graph."""
    if field.requires_grad:
        (value,) = grad(
            field.sum(), coordinate, create_graph=True, allow_unused=True
        )
        if value is not None:
            return value
    return coordinate * 0.0


def _check_coordinates(coordinates: Tensor) -> None:
    if coordinates.ndim != 2:
        raise ValueError("Expected a coordinate matrix")
    if not coordinates.requires_grad:
        raise ValueError(
            "Coordinates must participate in the computation graph"
        )
    if coordinates.size(1) == 0:
        raise ValueError("Expected at least one coordinate")


def _check_outputs(outputs: Tensor, coordinates: Tensor) -> None:
    _check_coordinates(coordinates)
    if outputs.ndim != 2 or outputs.size(0) != coordinates.size(0):
        raise ValueError("Each coordinate row needs one output row")
    if outputs.size(1) == 0:
        raise ValueError("Expected at least one output channel")


def jacobian(outputs: Tensor, coordinates: Tensor) -> Tensor:
    """Return independently evaluated sample Jacobians.

    Summing a channel before differentiating assumes that different rows
    have no cross-sample dependencies. This holds for the field experts.
    """
    _check_outputs(outputs, coordinates)
    columns = outputs.split(1, dim=1)
    return torch.stack(
        [derivative(column, coordinates) for column in columns],
        dim=1,
    )


def partial(field: Tensor, coordinates: Tensor, axis: int) -> Tensor:
    """Differentiate with respect to a parent tensor before slicing the axis."""
    _check_outputs(field, coordinates)
    if field.size(1) != 1:
        raise ValueError("Partial derivatives require a scalar field")
    if not 0 <= axis < coordinates.size(1):
        raise IndexError("Coordinate index out of range")
    return derivative(field, coordinates)[:, axis : axis + 1]


def mixed_partial(
    field: Tensor,
    coordinates: Tensor,
    first: int,
    second: int,
) -> Tensor:
    initial = partial(field, coordinates, first)
    return partial(initial, coordinates, second)


def hessian(field: Tensor, coordinates: Tensor) -> Tensor:
    _check_outputs(field, coordinates)
    if field.size(1) != 1:
        raise ValueError("Hessian requires one output channel")
    gradient = derivative(field, coordinates)
    return jacobian(gradient, coordinates)


def diagonal_curvature(field: Tensor, coordinates: Tensor) -> Tensor:
    """Extract second partials without assembling a full Hessian."""
    _check_outputs(field, coordinates)
    if field.size(1) != 1:
        raise ValueError("Curvature requires one output channel")
    gradient = derivative(field, coordinates)
    return torch.cat(
        [
            partial(gradient[:, i : i + 1], coordinates, i)
            for i in range(coordinates.size(1))
        ],
        dim=1,
    )


def laplacian(field: Tensor, coordinates: Tensor) -> Tensor:
    return diagonal_curvature(field, coordinates).sum(dim=1, keepdim=True)


def divergence(vector: Tensor, coordinates: Tensor) -> Tensor:
    _check_outputs(vector, coordinates)
    if vector.shape != coordinates.shape:
        raise ValueError("Vector and coordinate dimensions must coincide")
    terms = [
        partial(vector[:, i : i + 1], coordinates, i)
        for i in range(coordinates.size(1))
    ]
    return torch.stack(terms, dim=0).sum(dim=0)


def _direction(vector: Tensor, coordinates: Tensor) -> Tensor:
    if vector.shape == coordinates.shape[1:]:
        return vector.expand_as(coordinates)
    if vector.shape != coordinates.shape:
        raise ValueError("Direction does not match the coordinates")
    return vector


def directional_derivative(
    outputs: Tensor,
    coordinates: Tensor,
    direction: Tensor,
) -> Tensor:
    tangent = _direction(direction, coordinates)
    matrix = jacobian(outputs, coordinates)
    return (matrix @ tangent.unsqueeze(-1)).squeeze(-1)


def hessian_vector_product(
    field: Tensor,
    coordinates: Tensor,
    direction: Tensor,
) -> Tensor:
    _check_outputs(field, coordinates)
    if field.size(1) != 1:
        raise ValueError("Select one field for a Hessian-vector product")
    tangent = _direction(direction, coordinates).detach()
    gradient = derivative(field, coordinates)
    return derivative(gradient * tangent, coordinates)


def connected_gradient(
    output: Tensor,
    parent: Tensor,
) -> Optional[Tensor]:
    """Distinguish a missing graph edge from an actual zero derivative."""
    if not output.requires_grad or not parent.requires_grad:
        return None
    return grad(
        output.sum(),
        parent,
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]


class DerivativeCheck(NamedTuple):
    analytic: Tensor
    numerical: Tensor

    def error(self) -> Tensor:
        return (self.analytic - self.numerical).abs()

    def relative_error(self) -> Tensor:
        scale = torch.maximum(self.analytic.abs(), self.numerical.abs())
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        return self.error() / safe

    def finite(self) -> Tensor:
        return self.analytic.isfinite() & self.numerical.isfinite()

    def consistent(self, *, atol: float, rtol: float) -> Tensor:
        return (
            torch.isclose(
                self.analytic,
                self.numerical,
                atol=atol,
                rtol=rtol,
            )
            & self.finite()
        )

    def assert_close(self, *, atol: float, rtol: float) -> None:
        if not self.finite().all():
            raise FloatingPointError("Non-finite directional derivative")
        torch.testing.assert_close(
            self.analytic,
            self.numerical,
            rtol=rtol,
            atol=atol,
        )


def check_direction(
    function: Callable[[Tensor], Tensor],
    coordinates: Tensor,
    direction: Tensor,
    *,
    step: float,
) -> DerivativeCheck:
    """Compare autodiff against a centered perturbation of independent rows.

    The function must be deterministic. Steps crossing ReLU boundaries can
    measure different slopes on the two sides of the evaluation point.
    """
    if step <= 0:
        raise ValueError("The perturbation must be positive")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("This check needs automatic differentiation")
    point = coordinates.detach().clone().requires_grad_(True)
    tangent = _direction(direction, point).detach()
    with torch.enable_grad():
        values = function(point)
        analytic = directional_derivative(values, point, tangent)
    with torch.no_grad():
        plus = function(point + step * tangent)
        minus = function(point - step * tangent)
        numerical = (plus - minus) / (2 * step)
    if analytic.shape != numerical.shape:
        raise ValueError("Output shape changed under perturbation")
    return DerivativeCheck(analytic.detach(), numerical)
