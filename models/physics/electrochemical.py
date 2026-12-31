"""Coupled concentration and potential constraints."""

from typing import NamedTuple

import torch
from torch import Tensor

from .derivatives import derivative, jacobian, partial
from .fields import FieldPair, Fields


def electrochemical_loss(
    fields: Fields,
    t: Tensor,
    x: Tensor,
    diffusivity: Tensor,
    source: Tensor,
) -> Tensor:
    potential_x = derivative(fields.potential, x)
    concentration_x = derivative(fields.concentration, x)
    concentration_t = derivative(fields.concentration, t)
    potential_xx = derivative(potential_x, x)
    concentration_xx = derivative(concentration_x, x)
    transport = concentration_t - diffusivity * concentration_xx - source
    return transport.square().mean(
        dim=1, keepdim=True
    ) + potential_xx.square().mean(dim=1, keepdim=True)


class TransportTerms(NamedTuple):
    """Components of the concentration and potential equations."""

    rate: Tensor
    curvature: Tensor
    potential_curvature: Tensor
    diffusivity: Tensor
    source: Tensor

    @property
    def diffusion(self) -> Tensor:
        return self.diffusivity * self.curvature

    @property
    def residual(self) -> Tensor:
        return self.rate - self.diffusion - self.source

    @property
    def concentration_loss(self) -> Tensor:
        return self.residual.square().mean(dim=1, keepdim=True)

    @property
    def potential_loss(self) -> Tensor:
        return self.potential_curvature.square().mean(dim=1, keepdim=True)

    @property
    def loss(self) -> Tensor:
        return self.concentration_loss + self.potential_loss

    def channel_losses(self) -> Tensor:
        return self.residual.square() + self.potential_curvature.square()

    def balanced_source(self) -> Tensor:
        return self.rate - self.diffusion

    def parameter_gradients(self) -> FieldPair:
        """Per-observation partials at fixed concentration and potential."""
        residual = self.residual
        return FieldPair(
            (-2 * residual * self.curvature).mean(dim=1, keepdim=True),
            (-2 * residual).mean(dim=1, keepdim=True),
        )

    def parameter_hessian(self) -> Tensor:
        coefficients = torch.stack(
            (self.curvature, torch.ones_like(self.curvature)),
            dim=-1,
        )
        return (
            2
            * (coefficients.transpose(1, 2) @ coefficients)
            / coefficients.size(1)
        )

    def with_coefficients(
        self,
        *,
        diffusivity: Tensor,
        source: Tensor,
    ) -> "TransportTerms":
        for coefficient in (diffusivity, source):
            if (
                coefficient.numel() != 1
                and coefficient.shape != self.rate.shape
            ):
                raise ValueError(
                    "Expected a scalar or one value per observation"
                )
        return self._replace(diffusivity=diffusivity, source=source)

    def detach(self) -> "TransportTerms":
        return TransportTerms(*(term.detach() for term in self))


class ElectrochemicalDerivatives(NamedTuple):
    """First-order field derivatives with respect to the encoded coordinates."""

    potential_gradient: Tensor
    concentration_gradient: Tensor
    concentration_rate: Tensor

    @classmethod
    def from_fields(
        cls,
        fields: Fields,
        time: Tensor,
        features: Tensor,
    ) -> "ElectrochemicalDerivatives":
        fields.validate()
        gradients = jacobian(fields.electrochemical.as_matrix(), features)
        return cls(
            gradients[:, 0],
            gradients[:, 1],
            derivative(fields.concentration, time),
        )

    def transport(
        self,
        features: Tensor,
        diffusivity: Tensor,
        source: Tensor,
    ) -> TransportTerms:
        """Differentiate the summed gradient channels as in the model loss."""
        potential = derivative(self.potential_gradient, features)
        concentration = derivative(self.concentration_gradient, features)
        return TransportTerms(
            self.concentration_rate,
            concentration,
            potential,
            diffusivity,
            source,
        ).with_coefficients(diffusivity=diffusivity, source=source)

    def axis_terms(
        self,
        features: Tensor,
        diffusivity: Tensor,
        source: Tensor,
        *,
        axis: int,
    ) -> TransportTerms:
        """Restrict the second derivative to a single specified coordinate."""
        if not 0 <= axis < features.size(1):
            raise IndexError("Axis outside feature domain")
        concentration = self.concentration_gradient[:, axis : axis + 1]
        potential = self.potential_gradient[:, axis : axis + 1]
        return TransportTerms(
            self.concentration_rate,
            partial(concentration, features, axis),
            partial(potential, features, axis),
            diffusivity,
            source,
        ).with_coefficients(diffusivity=diffusivity, source=source)

    def electric_field(self) -> Tensor:
        return -self.potential_gradient

    def diffusive_flux(self, diffusivity: Tensor) -> Tensor:
        if (
            diffusivity.numel() != 1
            and diffusivity.shape != self.concentration_rate.shape
        ):
            raise ValueError("Diffusivity must be shared or column-shaped")
        return -diffusivity * self.concentration_gradient

    def directional_gradients(self, direction: Tensor) -> FieldPair:
        if direction.ndim == 1:
            direction = direction.expand_as(self.potential_gradient)
        if direction.shape != self.potential_gradient.shape:
            raise ValueError("Direction and feature dimensions differ")
        return FieldPair(
            (self.potential_gradient * direction).sum(dim=1, keepdim=True),
            (self.concentration_gradient * direction).sum(
                dim=1, keepdim=True
            ),
        )

    def gradient_norms(self) -> FieldPair:
        return FieldPair(
            self.potential_gradient.norm(dim=1, keepdim=True),
            self.concentration_gradient.norm(dim=1, keepdim=True),
        )

    def normalized_alignment(self) -> Tensor:
        first, second = self.gradient_norms()
        scale = first * second
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        inner = self.potential_gradient * self.concentration_gradient
        return inner.sum(dim=1, keepdim=True) / safe

    def select(self, indices: Tensor) -> "ElectrochemicalDerivatives":
        return ElectrochemicalDerivatives(
            *(component.index_select(0, indices) for component in self)
        )


def flux_mismatch(
    derivatives: ElectrochemicalDerivatives,
    diffusivity: Tensor,
    normals: Tensor,
    prescribed_flux: Tensor,
) -> Tensor:
    """Outward diffusive flux minus a specified boundary value."""
    flux = derivatives.diffusive_flux(diffusivity)
    if normals.ndim == 1:
        normals = normals.expand_as(flux)
    if normals.shape != flux.shape:
        raise ValueError("Expected a normal vector for each sample")
    lengths = normals.norm(dim=1, keepdim=True)
    if (lengths == 0).any():
        raise ValueError("A boundary normal cannot vanish")
    normal_flux = (normals * flux).sum(dim=1, keepdim=True) / lengths
    if (
        prescribed_flux.numel() != 1
        and prescribed_flux.shape != normal_flux.shape
    ):
        raise ValueError("Expected one prescribed flux per observation")
    return normal_flux - prescribed_flux
