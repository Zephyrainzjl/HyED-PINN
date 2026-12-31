"""Shape-preserving operations for the six coupled field channels."""

from typing import Callable, Iterable, NamedTuple, Optional

import torch
from torch import Tensor


class FieldPair(NamedTuple):
    primary: Tensor
    secondary: Tensor

    def as_matrix(self) -> Tensor:
        return torch.cat(self, dim=1)

    def map(self, function: Callable[[Tensor], Tensor]) -> "FieldPair":
        return FieldPair(function(self.primary), function(self.secondary))

    def squared_norm(self) -> Tensor:
        return self.primary.square() + self.secondary.square()

    def inner_product(self, other: "FieldPair") -> Tensor:
        return (
            self.primary * other.primary + self.secondary * other.secondary
        )

    def difference(self, reference: "FieldPair") -> "FieldPair":
        return FieldPair(
            self.primary - reference.primary,
            self.secondary - reference.secondary,
        )


class Fields(NamedTuple):
    """The readout orders electrochemical, thermal and mechanical pairs.

    Every channel has shape (batch, 1). Tensor operations keep the leading
    sample axis even when a batch contains only one observation.
    """

    potential: Tensor
    concentration: Tensor
    temperature: Tensor
    heat_source: Tensor
    stress: Tensor
    force: Tensor

    @classmethod
    def from_experts(cls, responses: Tensor) -> "Fields":
        if (
            responses.ndim != 3
            or responses.size(1) < 3
            or responses.size(2) < 2
        ):
            raise ValueError(
                "Expected three expert responses with two channels each"
            )
        thermal, electrical, mechanical = responses[:, :3, :2].unbind(dim=1)
        return cls(
            *electrical.split(1, dim=1),
            *thermal.split(1, dim=1),
            *mechanical.split(1, dim=1),
        )

    @classmethod
    def from_matrix(cls, channels: Tensor) -> "Fields":
        if channels.ndim != 2 or channels.shape[1] != len(cls._fields):
            raise ValueError("Expected six columns in readout order")
        return cls(*channels.split(1, dim=1))

    @classmethod
    def from_pairs(
        cls,
        electrical: FieldPair,
        thermal: FieldPair,
        mechanical: FieldPair,
    ) -> "Fields":
        fields = cls(*electrical, *thermal, *mechanical)
        fields.validate()
        return fields

    @classmethod
    def concatenate(cls, batches: Iterable["Fields"]) -> "Fields":
        parts = tuple(batches)
        if not parts:
            raise ValueError("Cannot concatenate an empty sequence")
        for batch in parts:
            batch.validate()
        return cls(*(torch.cat(group, dim=0) for group in zip(*parts)))

    @property
    def batch_size(self) -> int:
        return self.potential.shape[0]

    @property
    def electrochemical(self) -> FieldPair:
        return FieldPair(self.potential, self.concentration)

    @property
    def thermal(self) -> FieldPair:
        return FieldPair(self.temperature, self.heat_source)

    @property
    def mechanical(self) -> FieldPair:
        return FieldPair(self.stress, self.force)

    def pairs(self) -> tuple[FieldPair, FieldPair, FieldPair]:
        return self.electrochemical, self.thermal, self.mechanical

    def as_matrix(self) -> Tensor:
        return torch.cat(self, dim=1)

    def as_experts(self) -> Tensor:
        """Restore the expert order from the readout order."""
        return torch.stack(
            (
                self.thermal.as_matrix(),
                self.electrochemical.as_matrix(),
                self.mechanical.as_matrix(),
            ),
            dim=1,
        )

    def validate(self, *, require_finite: bool = False) -> None:
        reference = self.potential
        for name, value in zip(self._fields, self):
            if value.ndim != 2 or value.size(1) != 1:
                raise ValueError(f"{name} must be a column vector")
            if value.shape != reference.shape:
                raise ValueError(f"Unexpected batch length for {name}")
            if value.device != reference.device:
                raise ValueError(f"Unexpected device for {name}")
            if value.dtype != reference.dtype:
                raise TypeError(f"Unexpected precision for {name}")
            if require_finite and not torch.isfinite(value).all():
                raise FloatingPointError(f"Non-finite entries in {name}")

    def map(self, function: Callable[[Tensor], Tensor]) -> "Fields":
        return Fields(*(function(channel) for channel in self))

    def detach(self) -> "Fields":
        return self.map(Tensor.detach)

    def clone(self) -> "Fields":
        return self.map(Tensor.clone)

    def select(self, indices: Tensor) -> "Fields":
        return self.map(lambda value: value.index_select(0, indices))

    def split(self, chunk_size: int) -> tuple["Fields", ...]:
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive")
        chunks = [value.split(chunk_size, dim=0) for value in self]
        return tuple(Fields(*group) for group in zip(*chunks))

    def broadcast_to(self, batch_size: int) -> "Fields":
        if self.batch_size not in (1, batch_size):
            raise ValueError(
                "Expected one reference row or one per observation"
            )
        return self.map(lambda value: value.expand(batch_size, 1))

    def difference(self, reference: "Fields") -> "Fields":
        reference = reference.broadcast_to(self.batch_size)
        return Fields(*(a - b for a, b in zip(self, reference)))

    def interpolate(
        self, reference: "Fields", fraction: Tensor
    ) -> "Fields":
        """Interpolate from the supplied reference to the current channels."""
        reference = reference.broadcast_to(self.batch_size)
        if fraction.ndim == 1:
            fraction = fraction[:, None]
        if fraction.ndim and fraction.shape not in (
            (1, 1),
            (self.batch_size, 1),
        ):
            raise ValueError(
                "Expected a scalar or one coefficient per sample"
            )
        return Fields(
            *(torch.lerp(a, b, fraction) for a, b in zip(reference, self))
        )

    def replace_pairs(
        self,
        *,
        electrochemical: Optional[FieldPair] = None,
        thermal: Optional[FieldPair] = None,
        mechanical: Optional[FieldPair] = None,
    ) -> "Fields":
        return Fields.from_pairs(
            self.electrochemical
            if electrochemical is None
            else electrochemical,
            self.thermal if thermal is None else thermal,
            self.mechanical if mechanical is None else mechanical,
        )

    def finite_mask(self) -> Tensor:
        return torch.isfinite(self.as_matrix()).all(dim=1)

    def pair_sums(self) -> Tensor:
        """Group additive contributions by their physical field."""
        matrix = self.as_matrix()
        return matrix.reshape(self.batch_size, 3, 2).sum(dim=2)

    def pair_norms(self) -> Tensor:
        return torch.cat(
            [pair.squared_norm().sqrt() for pair in self.pairs()], dim=1
        )

    def pair_products(self, other: "Fields") -> Tensor:
        other = other.broadcast_to(self.batch_size)
        return torch.cat(
            [
                a.inner_product(b)
                for a, b in zip(self.pairs(), other.pairs())
            ],
            dim=1,
        )

    def weighted_mean(self, weights: Tensor) -> "Fields":
        if weights.numel() != self.batch_size:
            raise ValueError("Each observation needs one weight")
        weights = weights.reshape(-1, 1)
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Weights must be finite and nonnegative")
        total = weights.sum()
        if total <= 0:
            raise ValueError("At least one weight must be positive")
        normalized = weights / total
        return self.map(
            lambda value: (value * normalized).sum(dim=0, keepdim=True)
        )

    def centered(self) -> "Fields":
        if not self.batch_size:
            raise ValueError("Cannot center an empty batch")
        return self.map(lambda x: x - x.mean(dim=0, keepdim=True))

    def covariance(self, correction: int = 1) -> Tensor:
        """Channel covariance across the current observations."""
        if correction < 0 or correction >= self.batch_size:
            raise ValueError("Invalid degrees-of-freedom correction")
        matrix = self.centered().as_matrix()
        return (
            matrix.transpose(0, 1) @ matrix / (self.batch_size - correction)
        )
