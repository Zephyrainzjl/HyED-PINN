"""Field experts, auxiliary gating and response decomposition."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ExpertTrace(NamedTuple):
    """Per-expert responses and their auxiliary fusion."""

    responses: Tensor
    scores: Tensor
    weights: Tensor
    combined: Tensor
    estimate: Tensor

    @property
    def num_experts(self) -> int:
        return self.responses.shape[1]

    @property
    def batch_size(self) -> int:
        return self.responses.shape[0]

    def detach(self) -> "ExpertTrace":
        return ExpertTrace(*(value.detach() for value in self))

    def weighted_channels(self) -> Tensor:
        return self.responses * self.weights.unsqueeze(-1)

    def deviations(self) -> Tensor:
        return self.responses - self.combined.unsqueeze(1)

    def variance(self) -> Tensor:
        squared = self.deviations().square()
        return (self.weights.unsqueeze(-1) * squared).sum(dim=1)

    def covariance(self) -> Tensor:
        residuals = self.deviations()
        weighted = residuals * self.weights.unsqueeze(-1)
        return residuals.transpose(1, 2) @ weighted

    def entropy(self) -> Tensor:
        """Entropy of each routing distribution in natural units."""
        return -torch.special.xlogy(self.weights, self.weights).sum(dim=1)

    def effective_count(self) -> Tensor:
        return self.entropy().exp()

    def average_load(self) -> Tensor:
        if self.batch_size == 0:
            raise ValueError(
                "Routing load requires at least one observation"
            )
        return self.weights.mean(dim=0)

    def dominant_expert(self) -> Tensor:
        return self.weights.argmax(dim=1)

    def load_fraction(self) -> Tensor:
        winners = self.dominant_expert()
        if not winners.numel():
            raise ValueError("Cannot count winners for an empty batch")
        counts = torch.bincount(winners, minlength=self.num_experts)
        return counts.to(self.weights.dtype) / winners.numel()

    def response_distances(self) -> Tensor:
        """Pairwise distances between latent responses per sample."""
        return torch.cdist(self.responses, self.responses)

    def select(self, indices: Tensor) -> "ExpertTrace":
        return ExpertTrace(
            *(value.index_select(0, indices) for value in self)
        )


class FieldExpert(nn.Sequential):
    """Nonlinear expansion and contraction for an individual physical field."""

    def __init__(self, input_dim: int, width: int):
        super().__init__(
            nn.Linear(input_dim, 2 * width),
            nn.ReLU(),
            nn.Linear(2 * width, 4 * width),
            nn.ReLU(),
            nn.Linear(4 * width, 8 * width),
            nn.ReLU(),
            nn.Linear(8 * width, 4 * width),
            nn.ReLU(),
            nn.Linear(4 * width, width),
        )

    def stage_outputs(self, inputs: Tensor) -> tuple[Tensor, ...]:
        """Return the four hidden activations followed by the field pair."""
        result = []
        value = inputs
        for layer in self:
            value = layer(value)
            if isinstance(layer, nn.ReLU):
                result.append(value)
        result.append(value)
        return tuple(result)

    def local_jacobian(self, inputs: Tensor) -> Tensor:
        """Compose the linear maps restricted to the active ReLU units."""
        if inputs.ndim != 2:
            raise ValueError("Expected a sample matrix")
        width = inputs.size(1)
        jacobian = torch.eye(
            width,
            device=inputs.device,
            dtype=inputs.dtype,
        ).expand(len(inputs), -1, -1)
        value = inputs
        for layer in self:
            if isinstance(layer, nn.Linear):
                jacobian = layer.weight @ jacobian
            elif isinstance(layer, nn.ReLU):
                jacobian = jacobian * (value > 0).unsqueeze(-1)
            else:
                raise TypeError(
                    "Unsupported nonlinearity in a field expert"
                )
            value = layer(value)
        return jacobian


class MixtureOfExperts(nn.Module):
    """Parallel expert responses with a separately gated scalar estimate.

    The six-channel SOH readout uses the individual responses. Gating
    diagnostics describe the auxiliary scalar and its aggregation only.
    """

    def __init__(
        self, input_dim: int, num_experts: int, expert_hidden_dim: int
    ):
        super().__init__()
        if min(input_dim, num_experts, expert_hidden_dim) <= 0:
            raise ValueError("Expert dimensions must be positive")
        self.num_experts = num_experts
        self.experts = nn.ModuleList(
            FieldExpert(input_dim, expert_hidden_dim)
            for _ in range(num_experts)
        )
        self.gating_network = nn.Linear(input_dim, num_experts)
        self.output_layer = nn.Linear(expert_hidden_dim, 1)

    def initialize_weights(self) -> None:
        nn.init.xavier_uniform_(self.gating_network.weight)
        nn.init.xavier_uniform_(self.output_layer.weight)

    @staticmethod
    def routing_weights(scores: Tensor) -> Tensor:
        return F.softmax(torch.exp(scores / 500), dim=1)

    def responses(self, x: Tensor) -> Tensor:
        return torch.stack([expert(x) for expert in self.experts], dim=1)

    def response_jacobian(self, x: Tensor) -> Tensor:
        matrices = [expert.local_jacobian(x) for expert in self.experts]
        return torch.stack(matrices, dim=1)

    def routing_jacobian(self, x: Tensor) -> Tensor:
        """Differentiate routing probabilities with respect to encoder outputs."""
        scores = self.gating_network(x)
        transformed = torch.exp(scores / 500)
        weights = F.softmax(transformed, dim=1)
        simplex = torch.diag_embed(weights) - (
            weights.unsqueeze(2) * weights.unsqueeze(1)
        )
        slopes = (
            transformed.unsqueeze(-1) * self.gating_network.weight / 500
        )
        return simplex @ slopes

    def combine(self, responses: Tensor, weights: Tensor) -> Tensor:
        if responses.ndim != 3 or weights.shape != responses.shape[:2]:
            raise ValueError(
                "Routing weights must match sample and expert axes"
            )
        return torch.sum(responses * weights.unsqueeze(-1), dim=1)

    def trace(self, x: Tensor) -> ExpertTrace:
        responses = self.responses(x)
        scores = self.gating_network(x)
        weights = self.routing_weights(scores)
        combined = self.combine(responses, weights)
        return ExpertTrace(
            responses,
            scores,
            weights,
            combined,
            self.output_layer(combined),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        state = self.trace(x)
        return state.estimate, state.responses

    def scalar_contributions(self, trace: ExpertTrace) -> Tensor:
        """Per-expert terms before the common output bias."""
        channels = trace.weighted_channels()
        return F.linear(channels, self.output_layer.weight).squeeze(-1)

    def estimate_with_mask(
        self, trace: ExpertTrace, active: Tensor
    ) -> Tensor:
        """Recompute the auxiliary estimate over a selected set of experts."""
        if active.dtype != torch.bool:
            raise TypeError("Expected a Boolean expert mask")
        if active.ndim == 1:
            active = active.unsqueeze(0).expand_as(trace.weights)
        if active.shape != trace.weights.shape:
            raise ValueError("Mask width must match the number of experts")
        if not active.any(dim=1).all():
            raise ValueError("Every row must retain an expert")
        logits = torch.exp(trace.scores / 500)
        masked = logits.masked_fill(~active, -torch.inf)
        weights = F.softmax(masked, dim=1)
        return self.output_layer(self.combine(trace.responses, weights))

    def leave_one_out(self, trace: ExpertTrace) -> Tensor:
        """Auxiliary predictions with each expert removed in turn."""
        if self.num_experts < 2:
            raise ValueError("At least two experts are needed")
        masks = ~torch.eye(
            self.num_experts,
            dtype=torch.bool,
            device=trace.scores.device,
        )
        estimates = [
            self.estimate_with_mask(trace, active) for active in masks
        ]
        return torch.cat(estimates, dim=1)

    def estimate_jacobian(self, x: Tensor) -> Tensor:
        """Separate changes in the responses from changes in the weights."""
        state = self.trace(x)
        response_change = torch.einsum(
            "be,behi->bhi",
            state.weights,
            self.response_jacobian(x),
        )
        routing_change = torch.einsum(
            "beh,bei->bhi",
            state.responses,
            self.routing_jacobian(x),
        )
        return self.output_layer.weight @ (response_change + routing_change)
