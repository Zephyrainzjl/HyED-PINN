"""Hybrid experts-decoupled and physics-informed neural network (HyED-PINN)."""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from . import Architecture
from .attention import MultiHeadAttention
from .experts import MixtureOfExperts
from .physics import (
    BalanceTerms,
    Coordinates,
    Fields,
    PhysicsLoss,
    balance_terms,
    evaluate_constraints,
)
from .readout import SOHReadout


class ModelOutput(NamedTuple):
    soh: Tensor
    losses: PhysicsLoss
    fields: Fields

    def as_tuple(self) -> tuple[Tensor, Tensor, list[Tensor]]:
        """Preserve the channel order and total loss returned by PINN_MOE."""
        return self.soh, self.losses.total, list(self.fields)


class PINN_MOE(nn.Module):
    """Estimate state of health from electrochemical, thermal and mechanical fields.

    The first input column is the time coordinate. The remaining columns enter
    the decoupling layer. Each field contributes a pair of latent quantities to
    the shared readout. The physics residual is evaluated per observation.
    """

    def __init__(
        self,
        input_dim: int = 11,
        output_dim: int = 12,
        num_heads: int = 4,
        head_dim: int = 24,
        dropout: float = 0,
        expert_input_dim: int = 12,
        num_experts: int = 3,
        expert_hidden_dim: int = 2,
    ):
        super().__init__()
        self.architecture = Architecture(
            input_dim,
            output_dim,
            num_heads,
            head_dim,
            dropout,
            expert_input_dim,
            num_experts,
            expert_hidden_dim,
        )
        self.Decoupling = MultiHeadAttention(
            input_dim, output_dim, num_heads, head_dim, dropout
        )
        self.multi_physics = MixtureOfExperts(
            expert_input_dim, num_experts, expert_hidden_dim
        )
        self.physics = SOHReadout()
        self.parameter_heat = nn.Parameter(torch.tensor(1.0))
        self.parameter_electricity1 = nn.Parameter(torch.tensor(1.0))
        self.parameter_electricity2 = nn.Parameter(torch.tensor(1.0))

    def initialize_weights(self) -> None:
        """Apply Xavier initialization to linear layers on explicit request."""
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)

    def _encode(self, tx: Tensor) -> tuple[Coordinates, Fields]:
        self.architecture.check_input(tx)
        coordinates = Coordinates.from_encoded(self.Decoupling(tx))
        _, responses = self.multi_physics(coordinates.expert_input())
        return coordinates, Fields.from_experts(responses)

    def predict(self, tx: Tensor) -> Tensor:
        """Evaluate only the SOH readout, including under torch.inference_mode()."""
        _, fields = self._encode(tx)
        return self.physics(torch.cat(fields, dim=1))

    def forward_fields(self, tx: Tensor) -> ModelOutput:
        """Expose the field variables and each contribution to the physics loss."""
        if not torch.is_grad_enabled():
            raise RuntimeError(
                "Physics residuals require autograd. Use predict() for inference."
            )
        if not tx.requires_grad:
            tx = tx.detach().requires_grad_(True)

        coordinates, fields = self._encode(tx)
        soh = self.physics(torch.cat(fields, dim=1))
        losses = evaluate_constraints(
            fields,
            coordinates,
            self.parameter_heat,
            self.parameter_electricity1,
            self.parameter_electricity2,
        )
        return ModelOutput(soh, losses, fields)

    def forward(self, tx: Tensor) -> tuple[Tensor, Tensor, list[Tensor]]:
        """Return SOH, physics loss and the six field channels with autograd enabled."""
        return self.forward_fields(tx).as_tuple()

    def field_values(self, tx: Tensor) -> Fields:
        """Evaluate the six readout variables without residual derivatives."""
        _, fields = self._encode(tx)
        return fields

    def signed_balances(self, tx: Tensor) -> BalanceTerms:
        """Evaluate signed physical terms before the quadratic reduction."""
        if not torch.is_grad_enabled():
            raise RuntimeError(
                "Balance terms require automatic differentiation"
            )
        self.architecture.check_input(tx)
        if not tx.requires_grad:
            tx = tx.detach().requires_grad_(True)
        coordinates, fields = self._encode(tx)
        return balance_terms(
            fields,
            coordinates,
            self.parameter_heat,
            self.parameter_electricity1,
            self.parameter_electricity2,
        )

    def predict_batched(self, tx: Tensor, batch_size: int) -> Tensor:
        """Bound the size of intermediate activations during evaluation."""
        self.architecture.check_input(tx)
        if batch_size <= 0:
            raise ValueError("Batch size must be positive")
        if self.training:
            raise RuntimeError(
                "Chunked prediction requires evaluation mode"
            )
        if not tx.shape[0]:
            return tx.new_empty((0, 1))
        predictions = [
            self.predict(chunk) for chunk in tx.split(batch_size, dim=0)
        ]
        return torch.cat(predictions, dim=0)

    def forward_batched(self, tx: Tensor, batch_size: int) -> ModelOutput:
        """Join field-resolved predictions while preserving their gradients."""
        self.architecture.check_input(tx)
        if batch_size <= 0 or tx.shape[0] == 0:
            raise ValueError(
                "Expected non-empty observations and positive batch size"
            )
        if self.training:
            raise RuntimeError(
                "Chunked evaluation requires evaluation mode"
            )
        parts = [
            self.forward_fields(chunk)
            for chunk in tx.split(batch_size, dim=0)
        ]
        soh = torch.cat([part.soh for part in parts], dim=0)
        losses = PhysicsLoss(
            *(
                torch.cat(channels, dim=0)
                for channels in zip(*(part.losses for part in parts))
            )
        )
        fields = Fields.concatenate(part.fields for part in parts)
        return ModelOutput(soh, losses, fields)

    def field_jacobian(self, tx: Tensor) -> Tensor:
        """Analytic field sensitivities in readout order for a fixed activation pattern."""
        self.architecture.check_input(tx)
        encoder_map = self.Decoupling.feature_jacobian()
        encoded = self.Decoupling(tx)
        expert_maps = self.multi_physics.response_jacobian(encoded)
        ordered = torch.cat(
            (
                expert_maps[:, 1, :2],
                expert_maps[:, 0, :2],
                expert_maps[:, 2, :2],
            ),
            dim=1,
        )
        return ordered @ encoder_map

    def channel_sensitivity(self, tx: Tensor) -> Tensor:
        """Resolve the SOH derivative into paths through the six field variables."""
        fields = self.field_values(tx)
        readout_map = self.physics.local_gradient(fields.as_matrix())
        field_map = self.field_jacobian(tx)
        return field_map * readout_map.unsqueeze(-1)

    def input_sensitivity(self, tx: Tensor) -> Tensor:
        """Sum every physical path back to the original input coordinates."""
        return self.channel_sensitivity(tx).sum(dim=1)

    def propagated_variance(self, tx: Tensor, covariance: Tensor) -> Tensor:
        """First-order output variance for a caller-provided input covariance."""
        width = self.architecture.input_dim
        if covariance.ndim not in (2, 3):
            raise ValueError(
                "Expected a shared or batched covariance matrix"
            )
        if covariance.shape[-2:] != (width, width):
            raise ValueError("Input covariance width mismatch")
        if covariance.ndim == 3 and covariance.size(0) not in (1, len(tx)):
            raise ValueError("Input covariance batch length mismatch")
        gradient = self.input_sensitivity(tx).unsqueeze(1)
        projected = gradient @ covariance @ gradient.transpose(1, 2)
        return projected.squeeze(-1)

    def predict_without_heads(self, tx: Tensor, removed: Tensor) -> Tensor:
        """Probe head dependence while leaving the time coordinate untouched."""
        self.architecture.check_input(tx)
        if self.training:
            raise RuntimeError("Head masking requires evaluation mode")
        if removed.dtype != torch.bool:
            raise TypeError("Use a Boolean mask to identify removed heads")
        trace = self.Decoupling.trace(tx)
        masked = self.Decoupling.masked_projection(trace, ~removed)
        responses = self.multi_physics.responses(masked)
        fields = Fields.from_experts(responses)
        return self.physics(fields.as_matrix())

    def head_effects(self, tx: Tensor) -> Tensor:
        """SOH change when removing each attention head in isolation."""
        if self.training:
            raise RuntimeError("Head analysis requires evaluation mode")
        reference = self.predict(tx)
        masks = torch.eye(
            self.architecture.num_heads,
            device=tx.device,
            dtype=torch.bool,
        )
        return torch.cat(
            [
                reference - self.predict_without_heads(tx, mask)
                for mask in masks
            ],
            dim=1,
        )
