"""One-dimensional stress equilibrium."""

from typing import NamedTuple

import torch
from torch import Tensor

from .derivatives import derivative, jacobian, partial
from .fields import FieldPair, Fields


def mechanical_residual(fields: Fields, position: Tensor) -> Tensor:
    return derivative(fields.stress, position) + fields.force


class MechanicalTerms(NamedTuple):
    """One-dimensional force balance before reduction to a scalar loss."""

    stress_gradient: Tensor
    body_force: Tensor

    @property
    def residual(self) -> Tensor:
        return self.stress_gradient + self.body_force

    @property
    def loss(self) -> Tensor:
        return self.residual.square()

    def balanced_force(self) -> Tensor:
        return -self.stress_gradient

    def force_gradient(self) -> Tensor:
        return 2 * self.residual

    def with_force(self, force: Tensor) -> "MechanicalTerms":
        if force.shape != self.stress_gradient.shape:
            raise ValueError("Expected one force per stress derivative")
        return MechanicalTerms(self.stress_gradient, force)

    def relative_imbalance(self) -> Tensor:
        magnitude = self.stress_gradient.abs() + self.body_force.abs()
        safe = torch.where(
            magnitude > 0, magnitude, torch.ones_like(magnitude)
        )
        return self.residual.abs() / safe

    def as_matrix(self) -> Tensor:
        return torch.cat((self.stress_gradient, self.body_force), dim=1)

    def finite(self) -> Tensor:
        return self.as_matrix().isfinite().all(dim=1)

    def detach(self) -> "MechanicalTerms":
        return MechanicalTerms(
            self.stress_gradient.detach(), self.body_force.detach()
        )

    @classmethod
    def from_parent(
        cls,
        fields: Fields,
        features: Tensor,
        *,
        axis: int,
    ) -> "MechanicalTerms":
        fields.validate()
        gradient = partial(fields.stress, features, axis)
        return cls(gradient, fields.force)


class MechanicalSensitivity(NamedTuple):
    stress: Tensor
    force: Tensor

    @classmethod
    def from_fields(
        cls,
        fields: Fields,
        features: Tensor,
    ) -> "MechanicalSensitivity":
        derivatives = jacobian(fields.mechanical.as_matrix(), features)
        return cls(derivatives[:, 0], derivatives[:, 1])

    def along(self, direction: Tensor) -> FieldPair:
        if direction.ndim == 1:
            direction = direction.expand_as(self.stress)
        if direction.shape != self.stress.shape:
            raise ValueError("Direction width must match the feature width")
        return FieldPair(
            (self.stress * direction).sum(dim=1, keepdim=True),
            (self.force * direction).sum(dim=1, keepdim=True),
        )

    def alignment(self) -> Tensor:
        denominator = self.stress.norm(dim=1) * self.force.norm(dim=1)
        safe = torch.where(
            denominator > 0, denominator, torch.ones_like(denominator)
        )
        return (self.stress * self.force).sum(dim=1) / safe

    def gram(self) -> Tensor:
        stacked = torch.stack((self.stress, self.force), dim=1)
        return stacked @ stacked.transpose(1, 2)

    def dominant_axis(self) -> Tensor:
        magnitude = self.stress.square() + self.force.square()
        return magnitude.argmax(dim=1)

    def component(self, axis: int) -> FieldPair:
        if not 0 <= axis < self.stress.size(1):
            raise IndexError("Axis outside the mechanical feature domain")
        return FieldPair(
            self.stress[:, axis : axis + 1],
            self.force[:, axis : axis + 1],
        )


class StressProfile(NamedTuple):
    """Ordered stress and force samples along one supplied coordinate.

    Integral checks assume a unit cross section and a common spatial
    coordinate for all values. The caller controls the ordering.
    """

    position: Tensor
    stress: Tensor
    force: Tensor

    @classmethod
    def from_fields(
        cls, position: Tensor, fields: Fields
    ) -> "StressProfile":
        fields.validate(require_finite=True)
        profile = cls(position, fields.stress, fields.force)
        profile.validate()
        return profile

    def validate(self) -> None:
        if self.position.ndim != 2 or self.position.size(1) != 1:
            raise ValueError("Position must be a column")
        if len(self.position) < 2:
            raise ValueError("A profile needs at least two positions")
        for value in self:
            if value.shape != self.position.shape:
                raise ValueError("Profile columns must be aligned")
            if not torch.isfinite(value).all():
                raise ValueError("Profile values must be finite")
        if not (self.spacing() > 0).all():
            raise ValueError("Positions must increase strictly")

    def spacing(self) -> Tensor:
        return self.position[1:] - self.position[:-1]

    def midpoints(self) -> Tensor:
        return (self.position[1:] + self.position[:-1]) / 2

    def stress_difference(self) -> Tensor:
        return self.stress[1:] - self.stress[:-1]

    def interval_force(self) -> Tensor:
        mean_force = (self.force[1:] + self.force[:-1]) / 2
        return mean_force * self.spacing()

    def interval_imbalance(self) -> Tensor:
        return self.stress_difference() + self.interval_force()

    def total_imbalance(self) -> Tensor:
        return (
            self.stress[-1]
            - self.stress[0]
            + self.interval_force().sum(dim=0)
        )

    def equilibrium_profile(self) -> Tensor:
        """Integrate the force from the prescribed left boundary stress."""
        accumulated = self.interval_force().cumsum(dim=0)
        left = self.stress[:1]
        return torch.cat((left, left - accumulated), dim=0)

    def integrated_error(self) -> Tensor:
        return self.stress - self.equilibrium_profile()

    def interval_terms(self) -> MechanicalTerms:
        spans = self.spacing()
        return MechanicalTerms(
            self.stress_difference() / spans,
            self.interval_force() / spans,
        )

    def mean_squared_imbalance(self) -> Tensor:
        terms = self.interval_terms()
        weighted = terms.loss * self.spacing()
        return weighted.sum(dim=0) / self.spacing().sum(dim=0)

    def traction_errors(
        self,
        left: Tensor,
        right: Tensor,
    ) -> FieldPair:
        """Compare outward tractions using opposite end normals."""
        if left.numel() != 1 or right.numel() != 1:
            raise ValueError("Expected one traction for each endpoint")
        return FieldPair(
            -self.stress[:1] - left,
            self.stress[-1:] - right,
        )
