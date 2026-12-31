"""Thermal energy balance with a learned conductivity."""

from typing import NamedTuple

import torch
from torch import Tensor

from .derivatives import derivative, jacobian, partial
from .fields import FieldPair, Fields


def thermal_residual(
    fields: Fields, t: Tensor, position: Tensor, conductivity: Tensor
) -> Tensor:
    temperature_t = derivative(fields.temperature, t)
    temperature_x = derivative(fields.temperature, position)
    temperature_xx = derivative(temperature_x, position)
    return (
        temperature_t - conductivity * temperature_xx + fields.heat_source
    )


class ThermalTerms(NamedTuple):
    """Signed temperature balance at a selected feature coordinate."""

    rate: Tensor
    curvature: Tensor
    source: Tensor
    conductivity: Tensor

    @property
    def conduction(self) -> Tensor:
        return self.conductivity * self.curvature

    @property
    def residual(self) -> Tensor:
        return self.rate - self.conduction + self.source

    @property
    def loss(self) -> Tensor:
        return self.residual.square()

    def matrix(self) -> Tensor:
        return torch.cat(
            (self.rate, -self.conduction, self.source),
            dim=1,
        )

    def term_scale(self) -> Tensor:
        return self.matrix().abs().sum(dim=1, keepdim=True)

    def relative_imbalance(self) -> Tensor:
        scale = self.term_scale()
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        return self.residual.abs() / safe

    def conductivity_gradient(self) -> Tensor:
        """Partial derivative of squared imbalance with frozen field responses."""
        return -2 * self.residual * self.curvature

    def conductivity_curvature(self) -> Tensor:
        return 2 * self.curvature.square()

    def source_gradient(self) -> Tensor:
        return 2 * self.residual

    def balanced_source(self) -> Tensor:
        return self.conduction - self.rate

    def with_conductivity(self, conductivity: Tensor) -> "ThermalTerms":
        if (
            conductivity.numel() != 1
            and conductivity.shape != self.rate.shape
        ):
            raise ValueError("Expected a scalar or a conductivity column")
        return self._replace(conductivity=conductivity)

    def detach(self) -> "ThermalTerms":
        return ThermalTerms(*(value.detach() for value in self))

    def finite(self) -> Tensor:
        return torch.isfinite(self.matrix()).all(dim=1)


class TemperatureDerivatives(NamedTuple):
    rate: Tensor
    spatial: Tensor
    curvature: Tensor
    source: Tensor

    @classmethod
    def from_parent(
        cls,
        fields: Fields,
        time: Tensor,
        features: Tensor,
        *,
        axis: int,
    ) -> "TemperatureDerivatives":
        """Take both spatial derivatives on the common parent feature tensor."""
        fields.validate()
        gradient = partial(fields.temperature, features, axis)
        return cls(
            derivative(fields.temperature, time),
            gradient,
            partial(gradient, features, axis),
            fields.heat_source,
        )

    def balance(self, conductivity: Tensor) -> ThermalTerms:
        return ThermalTerms(
            self.rate,
            self.curvature,
            self.source,
            conductivity,
        ).with_conductivity(conductivity)

    def conductive_flux(self, conductivity: Tensor) -> Tensor:
        return -self.spatial * self.balance(conductivity).conductivity

    def rescale(
        self,
        *,
        temperature_scale: float,
        length_scale: float,
        time_scale: float,
    ) -> "TemperatureDerivatives":
        """Transform model derivatives assuming a source in temperature per time."""
        if min(temperature_scale, length_scale, time_scale) <= 0:
            raise ValueError("Coordinate scales must be positive")
        return TemperatureDerivatives(
            self.rate * temperature_scale / time_scale,
            self.spatial * temperature_scale / length_scale,
            self.curvature * temperature_scale / length_scale**2,
            self.source * temperature_scale / time_scale,
        )

    def select(self, indices: Tensor) -> "TemperatureDerivatives":
        return TemperatureDerivatives(
            *(value.index_select(0, indices) for value in self)
        )


class ThermalFlux(NamedTuple):
    """Normal fluxes computed from a caller-selected set of feature axes."""

    gradient: Tensor
    flux: Tensor

    @classmethod
    def from_gradient(
        cls,
        gradient: Tensor,
        conductivity: Tensor,
    ) -> "ThermalFlux":
        if gradient.ndim != 2:
            raise ValueError("Expected a batch of gradient vectors")
        if conductivity.ndim == 0:
            flux = -conductivity * gradient
        elif conductivity.shape == gradient.shape:
            flux = -conductivity * gradient
        elif conductivity.shape == (gradient.shape[0], 1):
            flux = -conductivity * gradient
        else:
            raise ValueError(
                "Conductivity shape does not match the gradient"
            )
        return cls(gradient, flux)

    def normal_component(self, normal: Tensor) -> Tensor:
        if normal.ndim == 1:
            normal = normal.expand_as(self.flux)
        if normal.shape != self.flux.shape:
            raise ValueError(
                "Normal must have the same number of coordinates"
            )
        lengths = normal.norm(dim=1, keepdim=True)
        if (lengths == 0).any():
            raise ValueError("A boundary normal cannot vanish")
        return (self.flux * normal / lengths).sum(dim=1, keepdim=True)

    def dissipation(self) -> Tensor:
        return -(self.flux * self.gradient).sum(dim=1, keepdim=True)

    def magnitude(self) -> Tensor:
        return self.flux.norm(dim=1, keepdim=True)

    def boundary_mismatch(
        self, normal: Tensor, prescribed: Tensor
    ) -> Tensor:
        component = self.normal_component(normal)
        if prescribed.numel() != 1 and component.shape != prescribed.shape:
            raise ValueError(
                "Prescribed flux must be scalar or column-shaped"
            )
        return component - prescribed


def thermal_sensitivity(fields: Fields, features: Tensor) -> FieldPair:
    """Return the two thermal response gradients on the original graph."""
    derivatives = jacobian(fields.thermal.as_matrix(), features)
    return FieldPair(
        derivatives[:, 0],
        derivatives[:, 1],
    )


def thermal_energy_rate(
    derivatives: TemperatureDerivatives,
    volumetric_capacity: Tensor,
) -> Tensor:
    if (
        volumetric_capacity.numel() != 1
        and volumetric_capacity.shape != derivatives.rate.shape
    ):
        raise ValueError("Expected one capacity per sample or a scalar")
    return derivatives.rate * volumetric_capacity


def temperature_contrast(
    first: TemperatureDerivatives,
    second: TemperatureDerivatives,
) -> TemperatureDerivatives:
    if first.rate.shape != second.rate.shape:
        raise ValueError(
            "The two derivative batches must have equal lengths"
        )
    return TemperatureDerivatives(*(a - b for a, b in zip(first, second)))
