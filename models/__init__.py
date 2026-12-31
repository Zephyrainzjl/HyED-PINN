"""Public architecture, component inventory and constructors for HyED-PINN."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Optional

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class Architecture:
    input_dim: int
    output_dim: int
    num_heads: int
    head_dim: int
    dropout: float
    expert_input_dim: int
    num_experts: int
    expert_hidden_dim: int

    def __post_init__(self) -> None:
        if self.input_dim < 2 or self.output_dim < 2:
            raise ValueError(
                "The encoder requires time and at least one feature"
            )
        if self.output_dim != self.expert_input_dim:
            raise ValueError(
                "The encoder output width must match the expert input width"
            )
        if self.num_heads < 1 or self.head_dim < 1:
            raise ValueError(
                "Attention requires a positive head count and head width"
            )
        if not 0 <= self.dropout <= 1:
            raise ValueError("Dropout probability must lie in [0, 1]")
        if self.num_experts < 3 or self.expert_hidden_dim < 2:
            raise ValueError(
                "The three physical fields each require two response channels"
            )

    def check_input(self, tx: Tensor) -> None:
        if tx.ndim != 2 or tx.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected a matrix with {self.input_dim} columns, got {tuple(tx.shape)}"
            )
        if not tx.is_floating_point():
            raise TypeError(
                "Time and features must be floating-point values"
            )

    @classmethod
    def from_model(cls, model: PINN_MOE) -> Architecture:
        encoder = model.Decoupling
        experts = model.multi_physics
        return cls(
            input_dim=encoder.query.in_features + 1,
            output_dim=encoder.fc_out.out_features + 1,
            num_heads=encoder.num_heads,
            head_dim=encoder.head_dim,
            dropout=encoder.dropout_layer.p,
            expert_input_dim=experts.gating_network.in_features,
            num_experts=len(experts.experts),
            expert_hidden_dim=experts.output_layer.in_features,
        )

    @property
    def attention_width(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def expert_widths(self) -> tuple[int, ...]:
        width = self.expert_hidden_dim
        return (
            self.expert_input_dim,
            2 * width,
            4 * width,
            8 * width,
            4 * width,
            width,
        )

    def resized(self, *, input_dim: int, encoded_dim: int) -> Architecture:
        return replace(
            self,
            input_dim=input_dim,
            output_dim=encoded_dim,
            expert_input_dim=encoded_dim,
        )

    def build(
        self,
        *,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> PINN_MOE:
        instance = PINN_MOE(**asdict(self))
        return instance.to(device=device, dtype=dtype)

    def parameter_layout(self) -> dict[str, tuple[int, ...]]:
        """Derive the expected tensor dimensions without allocating a model."""
        shapes = {
            "parameter_heat": (),
            "parameter_electricity1": (),
            "parameter_electricity2": (),
        }

        def linear(name: str, inputs: int, outputs: int) -> None:
            shapes[name + ".weight"] = (outputs, inputs)
            shapes[name + ".bias"] = (outputs,)

        for projection in ("query", "key", "value"):
            linear(
                "Decoupling." + projection,
                self.input_dim - 1,
                self.attention_width,
            )
        linear(
            "Decoupling.fc_out", self.attention_width, self.output_dim - 1
        )
        widths = self.expert_widths
        for expert in range(self.num_experts):
            for stage, (left, right) in enumerate(zip(widths, widths[1:])):
                path = f"multi_physics.experts.{expert}.{2 * stage}"
                linear(path, left, right)
        linear(
            "multi_physics.gating_network",
            self.expert_input_dim,
            self.num_experts,
        )
        linear("multi_physics.output_layer", self.expert_hidden_dim, 1)
        linear("physics.0", 6, 32)
        linear("physics.2", 32, 16)
        linear("physics.4", 16, 1)
        return shapes

    def validate_model(self, model: PINN_MOE) -> None:
        expected = self.parameter_layout()
        actual = dict(model.named_parameters())
        missing = set(expected).difference(actual)
        unknown = set(actual).difference(expected)
        if missing:
            raise ValueError(f"Missing parameters {sorted(missing)}")
        if unknown:
            raise ValueError(f"Unexpected parameters {sorted(unknown)}")
        for key, shape in expected.items():
            if actual[key].shape != shape:
                raise ValueError(f"{key} requires dimensions {shape}")
        if self != Architecture.from_model(model):
            raise ValueError("Encoder or expert configuration mismatch")


@dataclass(frozen=True)
class ParameterGroup:
    """A logical group of named parameters from a single model."""

    name: str
    entries: tuple[tuple[str, nn.Parameter], ...]

    @property
    def count(self) -> int:
        return sum(parameter.numel() for _, parameter in self.entries)

    @property
    def bytes(self) -> int:
        return sum(
            parameter.numel() * parameter.element_size()
            for _, parameter in self.entries
        )

    @property
    def trainable(self) -> int:
        return sum(
            parameter.numel()
            for _, parameter in self.entries
            if parameter.requires_grad
        )

    def nonfinite(self) -> tuple[str, ...]:
        return tuple(
            key
            for key, parameter in self.entries
            if not torch.isfinite(parameter.detach()).all()
        )

    def missing_gradients(self) -> tuple[str, ...]:
        return tuple(
            key
            for key, parameter in self.entries
            if parameter.requires_grad and parameter.grad is None
        )

    def gradient_norm(self) -> Optional[Tensor]:
        norms = [
            parameter.grad.detach().norm()
            for _, parameter in self.entries
            if parameter.grad is not None
        ]
        if not norms:
            return None
        return torch.stack(norms).norm()


def parameter_groups(model: PINN_MOE) -> tuple[ParameterGroup, ...]:
    """Partition parameters once, distinguishing the auxiliary gated path."""
    grouped = {}
    for key, parameter in model.named_parameters():
        if key.startswith("Decoupling."):
            name = "encoder"
        elif key.startswith("multi_physics.experts."):
            index = int(key.split(".")[2])
            fields = ("thermal", "electrochemical", "mechanical")
            name = (
                fields[index] if index < len(fields) else f"expert_{index}"
            )
        elif key.startswith("multi_physics."):
            name = "auxiliary_gate"
        elif key.startswith("physics."):
            name = "readout"
        elif key.startswith("parameter_"):
            name = "coefficients"
        else:
            raise ValueError(f"Unknown parameter group for {key}")
        grouped.setdefault(name, []).append((key, parameter))
    return tuple(
        ParameterGroup(name, tuple(entries))
        for name, entries in grouped.items()
    )


from .models import PINN_MOE, ModelOutput  # noqa: E402
from .native import NativePredictor  # noqa: E402
from .physics import Fields, PhysicsLoss  # noqa: E402

__all__ = [
    "Architecture",
    "Fields",
    "ModelOutput",
    "NativePredictor",
    "PINN_MOE",
    "ParameterGroup",
    "PhysicsLoss",
    "parameter_groups",
]
