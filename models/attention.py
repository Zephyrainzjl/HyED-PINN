"""Single-token multi-head projection with explicit head-level diagnostics."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ProjectedHeads(NamedTuple):
    query: Tensor
    key: Tensor
    value: Tensor

    @property
    def head_dim(self) -> int:
        return self.query.shape[-1]

    @property
    def num_heads(self) -> int:
        return self.query.shape[1]

    def scores(self) -> Tensor:
        scale = self.head_dim**0.5
        return (self.query @ self.key.transpose(-2, -1)) / scale

    def squared_norms(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return per-head squared norms before scaling."""
        return tuple(component.square().sum(dim=-1) for component in self)


class AttentionTrace(NamedTuple):
    """Projected heads and actual dropout weights of one evaluation."""

    heads: ProjectedHeads
    scores: Tensor
    weights: Tensor
    context: Tensor
    encoded: Tensor

    def detached(self) -> "AttentionTrace":
        heads = ProjectedHeads(*(value.detach() for value in self.heads))
        return AttentionTrace(
            heads,
            self.scores.detach(),
            self.weights.detach(),
            self.context.detach(),
            self.encoded.detach(),
        )

    def head_norms(self) -> Tensor:
        return torch.linalg.vector_norm(self.context, dim=(-1, -2))

    def finite_by_sample(self) -> Tensor:
        checks = [
            tensor.isfinite().flatten(1).all(dim=1)
            for tensor in (
                *self.heads,
                self.scores,
                self.weights,
                self.context,
                self.encoded,
            )
        ]
        return torch.stack(checks, dim=1).all(dim=1)


class MultiHeadAttention(nn.Module):
    """Project a feature vector through parallel heads with a time bypass.

    A sample supplies one token. Attention therefore normalizes along a
    singleton token axis. With dropout disabled and finite logits the value
    projection alone determines the transformed features.
    """

    def __init__(
        self,
        input_dim: int = 11,
        output_dim: int = 12,
        num_heads: int = 4,
        head_dim: int = 24,
        dropout: float = 0,
    ):
        super().__init__()
        if min(input_dim, output_dim) < 2:
            raise ValueError(
                "Both representations must include time and features"
            )
        if min(num_heads, head_dim) < 1:
            raise ValueError("Head count and width must be positive")
        self.input_dim = input_dim - 1
        self.output_dim = output_dim - 1
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = dropout
        width = num_heads * head_dim
        self.query = nn.Linear(self.input_dim, width)
        self.key = nn.Linear(self.input_dim, width)
        self.value = nn.Linear(self.input_dim, width)
        self.fc_out = nn.Linear(width, self.output_dim)
        self.dropout_layer = nn.Dropout(dropout)

    def _heads(self, projected: Tensor) -> Tensor:
        return projected.reshape(
            projected.shape[0], self.num_heads, 1, self.head_dim
        )

    def project(self, features: Tensor) -> ProjectedHeads:
        if features.ndim != 2 or features.size(1) != self.input_dim:
            raise ValueError("Unexpected width of the non-time features")
        return ProjectedHeads(
            self._heads(self.query(features)),
            self._heads(self.key(features)),
            self._heads(self.value(features)),
        )

    def _context(
        self, heads: ProjectedHeads
    ) -> tuple[Tensor, Tensor, Tensor]:
        scores = heads.scores()
        weights = self.dropout_layer(F.softmax(scores, dim=-1))
        return scores, weights, weights @ heads.value

    def _combine(self, time: Tensor, context: Tensor) -> Tensor:
        combined = self.fc_out(context.flatten(start_dim=1))
        return torch.cat((time, combined), dim=1)

    def trace(self, x: Tensor) -> AttentionTrace:
        """Capture a single pass, including the realized dropout mask."""
        heads = self.project(x[:, 1:])
        scores, weights, context = self._context(heads)
        return AttentionTrace(
            heads,
            scores,
            weights,
            context,
            self._combine(x[:, :1], context),
        )

    def forward(self, x: Tensor) -> Tensor:
        heads = self.project(x[:, 1:])
        _, _, context = self._context(heads)
        return self._combine(x[:, :1], context)

    def head_contributions(self, trace: AttentionTrace) -> Tensor:
        """Decompose the output projection before addition of its shared bias.

        The result has axes (sample, head, projected feature). Summing the
        head axis and adding fc_out.bias recovers the non-time channels.
        """
        context = trace.context.squeeze(2)
        if context.shape[1:] != (self.num_heads, self.head_dim):
            raise ValueError(
                "Trace and projection use incompatible head layouts"
            )
        projections = self.fc_out.weight.reshape(
            self.output_dim,
            self.num_heads,
            self.head_dim,
        )
        return torch.einsum("bhd,ohd->bho", context, projections)

    def masked_projection(
        self, trace: AttentionTrace, mask: Tensor
    ) -> Tensor:
        """Apply a head mask to an existing pass without resampling dropout."""
        if mask.ndim != 1 or mask.numel() != self.num_heads:
            raise ValueError("Expected one mask element per head")
        mask = mask.to(trace.context)
        context = trace.context * mask.view(1, -1, 1, 1)
        return self._combine(trace.encoded[:, :1], context)

    def _require_eval(self) -> None:
        if self.training or self.dropout_layer.training:
            raise RuntimeError(
                "The affine representation requires evaluation mode"
            )

    def affine_parameters(self) -> tuple[Tensor, Tensor]:
        """Compose the two linear maps for deterministic single-token attention."""
        self._require_eval()
        weight = self.fc_out.weight @ self.value.weight
        bias = F.linear(
            self.value.bias, self.fc_out.weight, self.fc_out.bias
        )
        return weight, bias

    def affine_projection(self, tx: Tensor) -> Tensor:
        """Evaluate the composed map without constructing score tensors."""
        weight, bias = self.affine_parameters()
        features = F.linear(tx[:, 1:], weight, bias)
        return torch.cat((tx[:, :1], features), dim=1)

    def feature_jacobian(self) -> Tensor:
        """Return the exact evaluation-mode Jacobian, including the time bypass."""
        weight, _ = self.affine_parameters()
        return torch.block_diag(weight.new_ones((1, 1)), weight)

    def project_covariance(self, covariance: Tensor) -> Tensor:
        """Propagate a supplied input covariance through the affine encoder."""
        width = self.input_dim + 1
        if covariance.shape[-2:] != (width, width):
            raise ValueError(
                "Input covariance does not match the encoder width"
            )
        jacobian = self.feature_jacobian()
        return jacobian @ covariance @ jacobian.transpose(-1, -2)

    def input_pullback(self, encoded_gradient: Tensor) -> Tensor:
        """Map a caller's encoded gradient to time and original features."""
        if encoded_gradient.shape[-1] != self.output_dim + 1:
            raise ValueError(
                "Gradient width must match the encoded features"
            )
        return encoded_gradient @ self.feature_jacobian()

    def head_maps(self) -> tuple[Tensor, Tensor]:
        """Return the independent affine maps before the shared output bias."""
        self._require_eval()
        value = self.value.weight.reshape(
            self.num_heads, self.head_dim, self.input_dim
        )
        bias = self.value.bias.reshape(self.num_heads, self.head_dim)
        output = self.fc_out.weight.reshape(
            self.output_dim,
            self.num_heads,
            self.head_dim,
        )
        weights = torch.einsum("ohd,hdi->hoi", output, value)
        offsets = torch.einsum("ohd,hd->ho", output, bias)
        return weights, offsets
