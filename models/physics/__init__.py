"""Field-wise balances, physical penalties and reduction over observations."""

from typing import NamedTuple

import torch
from torch import Tensor

from .derivatives import derivative
from .electrochemical import electrochemical_loss
from .fields import FieldPair, Fields
from .mechanical import mechanical_residual
from .thermal import thermal_residual

__all__ = [
    "Fields",
    "FieldPair",
    "Coordinates",
    "PhysicsLoss",
    "thermal_residual",
    "electrochemical_loss",
    "mechanical_residual",
    "evaluate_constraints",
    "BalanceTerms",
    "balance_terms",
]


class Coordinates(NamedTuple):
    time: Tensor
    features: Tensor

    @classmethod
    def from_encoded(cls, encoded: Tensor) -> "Coordinates":
        return cls(encoded[:, :1], encoded[:, 1:])

    def expert_input(self) -> Tensor:
        """Retain both coordinate views as parents of the expert input."""
        return torch.cat((self.time, self.features), dim=1)

    @property
    def position(self) -> Tensor:
        return self.features[:, :1]


class PhysicsLoss(NamedTuple):
    electrochemical: Tensor
    thermal: Tensor
    mechanical: Tensor

    @property
    def total(self) -> Tensor:
        return self.electrochemical + self.thermal + self.mechanical

    def as_matrix(self) -> Tensor:
        return torch.cat(self, dim=1)

    def detach(self) -> "PhysicsLoss":
        return PhysicsLoss(*(part.detach() for part in self))

    def mean(self) -> "PhysicsLoss":
        if self.thermal.shape[0] == 0:
            raise ValueError("Cannot average an empty batch")
        return PhysicsLoss(
            *(part.mean(dim=0, keepdim=True) for part in self)
        )

    def by_sample(self, indices: Tensor) -> "PhysicsLoss":
        return PhysicsLoss(
            *(part.index_select(0, indices) for part in self)
        )

    def finite_mask(self) -> Tensor:
        return self.as_matrix().isfinite().all(dim=1)

    def fractions(self) -> Tensor:
        """Return zero contributions for samples with no penalty."""
        total = self.total
        safe = torch.where(total > 0, total, torch.ones_like(total))
        return self.as_matrix() / safe

    def validate(self) -> None:
        for key, value in zip(self._fields, self):
            if value.shape != self.thermal.shape:
                raise ValueError(f"Invalid shape for {key}")
            if not value.isfinite().all():
                raise FloatingPointError(f"Non-finite penalty for {key}")
            if (value < 0).any():
                raise ValueError(f"Negative squared residual for {key}")


class BalanceTerms(NamedTuple):
    """Signed components of the constraints before squaring."""

    temperature_rate: Tensor
    heat_transport: Tensor
    heat_source: Tensor
    concentration_rate: Tensor
    diffusion: Tensor
    concentration_source: Tensor
    potential_curvature: Tensor
    stress_gradient: Tensor
    force: Tensor

    @property
    def thermal(self) -> Tensor:
        return (
            self.temperature_rate - self.heat_transport + self.heat_source
        )

    @property
    def concentration(self) -> Tensor:
        return (
            self.concentration_rate
            - self.diffusion
            - self.concentration_source
        )

    @property
    def mechanical(self) -> Tensor:
        return self.stress_gradient + self.force

    def penalties(self) -> PhysicsLoss:
        concentration = self.concentration.square().mean(
            dim=1, keepdim=True
        )
        potential = self.potential_curvature.square().mean(
            dim=1, keepdim=True
        )
        return PhysicsLoss(
            concentration + potential,
            self.thermal.square(),
            self.mechanical.square(),
        )

    def detach(self) -> "BalanceTerms":
        return BalanceTerms(*(item.detach() for item in self))


def balance_terms(
    fields: Fields,
    coordinates: Coordinates,
    conductivity: Tensor,
    diffusivity: Tensor,
    source: Tensor,
) -> BalanceTerms:
    """Expose each signed term using the original coordinate convention."""
    time, features = coordinates
    position = coordinates.position
    temperature_t = derivative(fields.temperature, time)
    temperature_x = derivative(fields.temperature, position)
    temperature_xx = derivative(temperature_x, position)
    concentration_t = derivative(fields.concentration, time)
    concentration_x = derivative(fields.concentration, features)
    concentration_xx = derivative(concentration_x, features)
    potential_x = derivative(fields.potential, features)
    potential_xx = derivative(potential_x, features)
    stress_x = derivative(fields.stress, position)
    return BalanceTerms(
        temperature_t,
        conductivity * temperature_xx,
        fields.heat_source,
        concentration_t,
        diffusivity * concentration_xx,
        source.expand_as(concentration_t),
        potential_xx,
        stress_x,
        fields.force,
    )


def evaluate_constraints(
    fields: Fields,
    coordinates: Coordinates,
    conductivity: Tensor,
    diffusivity: Tensor,
    source: Tensor,
) -> PhysicsLoss:
    t, x = coordinates
    position = coordinates.position
    thermal = thermal_residual(fields, t, position, conductivity)
    electrical = electrochemical_loss(fields, t, x, diffusivity, source)
    mechanical = mechanical_residual(fields, position)
    return PhysicsLoss(electrical, thermal.square(), mechanical.square())


def spatial_components(
    fields: Fields, coordinates: Coordinates, axis: int
) -> FieldPair:
    """Inspect derivatives through the full parent feature tensor.

    A view created after the expert pass is not an ancestor of the fields.
    This diagnostic takes derivatives on the parent before selecting the
    requested channel. It leaves the original forward loss unchanged.
    """
    from .derivatives import mixed_partial, partial

    features = coordinates.features
    curvature = mixed_partial(fields.temperature, features, axis, axis)
    stress_gradient = partial(fields.stress, features, axis)
    return FieldPair(curvature, stress_gradient)


class CoordinateConnectivity(NamedTuple):
    temperature_time: bool
    temperature_position: bool
    potential_features: bool
    concentration_time: bool
    concentration_features: bool
    stress_position: bool

    def disconnected(self) -> tuple[str, ...]:
        return tuple(
            name for name, present in zip(self._fields, self) if not present
        )


def check_connectivity(
    fields: Fields, coordinates: Coordinates
) -> CoordinateConnectivity:
    """Audit graph dependencies without interpreting missing edges as zeros."""
    from .derivatives import connected_gradient

    position = coordinates.position
    pairs = (
        (fields.temperature, coordinates.time),
        (fields.temperature, position),
        (fields.potential, coordinates.features),
        (fields.concentration, coordinates.time),
        (fields.concentration, coordinates.features),
        (fields.stress, position),
    )
    return CoordinateConnectivity(
        *(
            connected_gradient(field, parent) is not None
            for field, parent in pairs
        )
    )
