"""Coupling of the field responses to estimate state of health."""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .physics.fields import Fields


class SOHReadout(nn.Sequential):
    """Map the ordered pairs of field variables to a scalar SOH."""

    def __init__(self):
        super().__init__(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def trace(self, channels: Tensor) -> "ReadoutTrace":
        if channels.ndim != 2 or channels.size(1) != 6:
            raise ValueError("Expected six field channels")
        first = self[0](channels)
        active_first = self[1](first)
        second = self[2](active_first)
        active_second = self[3](second)
        estimate = self[4](active_second)
        return ReadoutTrace(
            channels,
            first,
            active_first,
            second,
            active_second,
            estimate,
        )

    def local_gradient(self, channels: Tensor) -> Tensor:
        """Evaluate the piecewise-constant readout gradient via the active units."""
        trace = self.trace(channels)
        upper = self[4].weight * (trace.second > 0)
        lower = (upper @ self[2].weight) * (trace.first > 0)
        return lower @ self[0].weight

    def linearize(self, channels: Tensor) -> "AffineRegion":
        """Compute per-sample coefficients within the current ReLU regions."""
        trace = self.trace(channels)
        upper = self[4].weight * (trace.second > 0)
        lower = (upper @ self[2].weight) * (trace.first > 0)
        coefficients = lower @ self[0].weight
        intercept = (
            self[4].bias
            + upper @ self[2].bias[:, None]
            + lower @ self[0].bias[:, None]
        )
        return AffineRegion(coefficients, intercept)

    def path_contributions(
        self,
        current: Fields,
        reference: Fields,
        *,
        steps: int,
    ) -> Fields:
        """Approximate a line integral using midpoint quadrature.

        This partitions the change in the scalar readout among its six
        inputs. The reference is supplied in latent coordinates.
        """
        if steps < 1:
            raise ValueError("Integration needs a positive step count")
        base = reference.broadcast_to(current.batch_size).as_matrix()
        difference = current.as_matrix() - base
        accumulator = torch.zeros_like(difference)
        for index in range(steps):
            fraction = (index + 0.5) / steps
            gradient = self.local_gradient(base + fraction * difference)
            accumulator = accumulator + gradient
        return Fields.from_matrix(difference * (accumulator / steps))

    def field_coalitions(
        self,
        current: Fields,
        reference: Fields,
    ) -> "Coalitions":
        """Evaluate every subset of the three pairs against a fixed reference."""
        pairs = current.pairs()
        baseline = reference.broadcast_to(current.batch_size).pairs()
        columns = []
        for mask in range(8):
            chosen = [
                pairs[index] if mask & (1 << index) else baseline[index]
                for index in range(3)
            ]
            selected = Fields.from_pairs(*chosen)
            columns.append(self(selected.as_matrix()))
        return Coalitions(torch.cat(columns, dim=1))

    def activation_margins(self, channels: Tensor) -> tuple[Tensor, Tensor]:
        """Distances to the two sets of activation boundaries in the local map."""
        trace = self.trace(channels)
        first_norms = self[0].weight.norm(dim=1)
        active = self[0].weight * (trace.first > 0).unsqueeze(-1)
        second_map = self[2].weight @ active
        second_norms = second_map.norm(dim=2)
        first = _boundary_distance(trace.first, first_norms)
        second = _boundary_distance(trace.second, second_norms)
        return first, second

    def region_radius(self, channels: Tensor) -> Tensor:
        """Radius of the largest centered ball within the activation region."""
        first, second = self.activation_margins(channels)
        return torch.cat((first, second), dim=1).amin(dim=1, keepdim=True)


def _boundary_distance(values: Tensor, norms: Tensor) -> Tensor:
    safe = torch.where(norms > 0, norms, torch.ones_like(norms))
    return torch.where(
        norms > 0,
        values.abs() / safe,
        torch.full_like(values, torch.inf),
    )


class ReadoutTrace(NamedTuple):
    channels: Tensor
    first: Tensor
    active_first: Tensor
    second: Tensor
    active_second: Tensor
    estimate: Tensor

    def active_counts(self) -> Tensor:
        return torch.stack(
            ((self.first > 0).sum(dim=1), (self.second > 0).sum(dim=1)),
            dim=1,
        )

    def activation_pattern(self) -> Tensor:
        return torch.cat((self.first > 0, self.second > 0), dim=1)

    def changed_units(self, other: "ReadoutTrace") -> Tensor:
        changed = self.activation_pattern() != other.activation_pattern()
        return changed.sum(dim=1, keepdim=True)

    def detach(self) -> "ReadoutTrace":
        return ReadoutTrace(*(value.detach() for value in self))


class AffineRegion(NamedTuple):
    coefficients: Tensor
    intercept: Tensor

    def apply(self, channels: Tensor) -> Tensor:
        linear = (channels * self.coefficients).sum(dim=1, keepdim=True)
        return linear + self.intercept

    def contributions(self, channels: Tensor) -> Fields:
        return Fields.from_matrix(channels * self.coefficients)

    def directional_derivative(self, direction: Tensor) -> Tensor:
        return (self.coefficients * direction).sum(dim=1, keepdim=True)


class Coalitions(NamedTuple):
    """Columns encode subsets with bits for electrical, thermal and stress pairs."""

    values: Tensor

    @property
    def reference(self) -> Tensor:
        return self.values[:, :1]

    @property
    def estimate(self) -> Tensor:
        return self.values[:, -1:]

    def marginal(self, field: int, subset: int) -> Tensor:
        if not 0 <= field < 3:
            raise IndexError("A field index must lie in [0, 2]")
        bit = 1 << field
        if subset & bit or not 0 <= subset < 8:
            raise ValueError("Subset must exclude the requested field")
        added = subset | bit
        return (
            self.values[:, added : added + 1]
            - self.values[:, subset : subset + 1]
        )

    def shapley_values(self) -> Tensor:
        """Exact mean marginal changes over the six possible field orders."""
        contributions = []
        for field in range(3):
            other = [1 << i for i in range(3) if i != field]
            first = self.marginal(field, 0)
            middle_a = self.marginal(field, other[0])
            middle_b = self.marginal(field, other[1])
            last = self.marginal(field, other[0] | other[1])
            contributions.append(
                (first + last) / 3 + (middle_a + middle_b) / 6
            )
        return torch.cat(contributions, dim=1)

    def closure_error(self) -> Tensor:
        parts = self.shapley_values().sum(dim=1, keepdim=True)
        return self.estimate - self.reference - parts

    def pair_interaction(self, first: int, second: int) -> Tensor:
        if first == second or not 0 <= second < 3:
            raise ValueError("Select two distinct physical fields")
        return self.marginal(first, 1 << second) - self.marginal(first, 0)

    def third_order_interaction(self) -> Tensor:
        return (
            self.marginal(0, 6)
            - self.marginal(0, 2)
            - self.marginal(0, 4)
            + self.marginal(0, 0)
        )
