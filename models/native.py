"""Optional CPU backend for small batches of scalar SOH predictions.

Build the sibling cpu_inference.cpp as a C++17 shared library. The entry
point takes an explicit local library path. Importing this module neither
loads a library nor compiles code.

A NativePredictor is a snapshot of the evaluation projections. Rebuild it
after modifying the source model. No pointer to a live parameter is retained.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Iterator, NamedTuple, Union

import torch
from torch import Tensor, nn

from .models import PINN_MOE


class Projection(NamedTuple):
    name: str
    layer: nn.Linear
    inputs: int
    outputs: int

    def tensors(self) -> tuple[Tensor, Tensor]:
        """Validate the memory layout assumed by the corresponding C++ layer."""
        if type(self.layer) is not nn.Linear:
            raise TypeError(
                f"{self.name} must be a standard linear projection"
            )
        weight = self.layer.weight
        bias = self.layer.bias
        if weight.shape != (self.outputs, self.inputs):
            raise ValueError(f"Unexpected weight shape for {self.name}")
        if bias is None or bias.shape != (self.outputs,):
            raise ValueError(f"Unexpected bias shape for {self.name}")
        return weight, bias


def _projections(model: PINN_MOE) -> Iterator[Projection]:
    """Walk the projections in the native constructor order."""
    encoder = model.Decoupling
    yield Projection("value", encoder.value, 10, 96)
    yield Projection("fc_out", encoder.fc_out, 96, 11)

    widths = (12, 4, 8, 16, 8, 2)
    for index, expert in enumerate(model.multi_physics.experts):
        if len(expert) != 9:
            raise ValueError(f"Unexpected depth of expert {index}")
        for offset, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
            layer = expert[2 * offset]
            if offset and type(expert[2 * offset - 1]) is not nn.ReLU:
                raise TypeError(
                    "Native field experts require ReLU activations"
                )
            yield Projection(
                f"expert.{index}.{offset}", layer, inputs, outputs
            )

    readout = model.physics
    if len(readout) != 5:
        raise ValueError("Unexpected SOH readout depth")
    if any(type(readout[i]) is not nn.ReLU for i in (1, 3)):
        raise TypeError("Native readout requires ReLU activations")
    yield Projection("readout.0", readout[0], 6, 32)
    yield Projection("readout.2", readout[2], 32, 16)
    yield Projection("readout.4", readout[4], 16, 1)


def _pack(model: PINN_MOE) -> Tensor:
    """Copy only parameters that affect the evaluation readout."""
    if any(module.training for module in model.modules()):
        raise ValueError("Use evaluation mode before taking a CPU snapshot")
    if len(model.multi_physics.experts) != 3:
        raise ValueError("The native backend expects exactly three experts")
    if any(
        module._forward_hooks or module._forward_pre_hooks
        for module in model.modules()
    ):
        raise ValueError("The CPU snapshot cannot preserve forward hooks")

    parts = []
    dtype = model.Decoupling.value.weight.dtype
    if dtype not in (torch.float32, torch.float64):
        raise TypeError("The native backend accepts float32 and float64")
    for projection in _projections(model):
        for tensor in projection.tensors():
            if tensor.dtype != dtype:
                raise TypeError(
                    "All projections must have the same precision"
                )
            if tensor.layout != torch.strided:
                raise ValueError("Expected dense projection parameters")
            parts.append(tensor.detach().cpu().reshape(-1))

    packed = torch.cat(parts).contiguous()
    if not torch.isfinite(packed).all():
        raise ValueError("Non-finite parameter in the inference snapshot")
    return packed


class _Library:
    """Typed bindings to the fixed-width CPU implementation."""

    _FUNCTIONS = {
        torch.float32: "hyed_predict_f32",
        torch.float64: "hyed_predict_f64",
    }

    def __init__(self, path: Union[str, Path], dtype: torch.dtype):
        resolved = Path(path).expanduser().resolve(strict=True)
        if not resolved.is_file():
            raise ValueError("Expected a shared library file")
        self.handle = ctypes.CDLL(str(resolved))
        self.handle.hyed_abi_version.argtypes = []
        self.handle.hyed_abi_version.restype = ctypes.c_uint32
        if self.handle.hyed_abi_version() != 1:
            raise RuntimeError("Incompatible HyED-PINN native ABI")

        self.handle.hyed_parameter_count.argtypes = []
        self.handle.hyed_parameter_count.restype = ctypes.c_size_t
        self.count = self.handle.hyed_parameter_count()
        self.function = getattr(self.handle, self._FUNCTIONS[dtype])
        pointer = ctypes.c_void_p
        size = ctypes.c_size_t
        self.function.argtypes = [
            pointer,
            size,
            pointer,
            size,
            pointer,
            size,
            size,
        ]
        self.function.restype = ctypes.c_int


class NativePredictor:
    """CPU-only SOH inference with a fixed set of projections.

    The single-token attention layer has unit softmax weights at evaluation
    for finite scores. The native computation skips its query and key paths.
    It also omits the unused auxiliary gate and the residual derivative graph.
    For other architectures or gradient calculations use PINN_MOE directly.
    """

    _ERRORS = {
        1: "Missing input, output or parameter buffer",
        2: "Mismatched number of parameters",
        3: "Inconsistent input buffer length",
        4: "Inconsistent output buffer length",
        5: "Batch size exceeds addressable range",
    }

    def __init__(self, model: PINN_MOE, library: Union[str, Path]):
        self._parameters = _pack(model)
        self._library = _Library(library, self._parameters.dtype)
        if self._parameters.numel() != self._library.count:
            raise RuntimeError(
                "Mismatch between native and PyTorch parameter layouts"
            )

    @property
    def dtype(self) -> torch.dtype:
        return self._parameters.dtype

    @property
    def storage_bytes(self) -> int:
        """Return the storage footprint of the copied projections."""
        return self._parameters.numel() * self._parameters.element_size()

    def _validate_input(self, tx: Tensor) -> None:
        if tx.device.type != "cpu":
            raise ValueError("Native prediction requires a CPU tensor")
        if tx.dtype != self.dtype:
            raise TypeError(f"Expected {self.dtype}, received {tx.dtype}")
        if tx.ndim != 2 or tx.shape[1] != 11:
            raise ValueError("Expected a matrix with eleven input columns")
        if tx.layout != torch.strided:
            raise ValueError("Sparse and nested inputs are unsupported")
        if torch.is_grad_enabled() and tx.requires_grad:
            raise RuntimeError(
                "The CPU snapshot does not implement backward"
            )

    def predict(self, tx: Tensor) -> Tensor:
        """Evaluate a dense CPU batch and allocate a fresh output tensor."""
        self._validate_input(tx)
        batch = tx.shape[0]
        source = tx.resolve_neg().contiguous()
        result = torch.empty((batch, 1), dtype=self.dtype, device="cpu")
        status = self._library.function(
            self._parameters.data_ptr(),
            self._parameters.numel(),
            source.data_ptr(),
            source.numel(),
            result.data_ptr(),
            result.numel(),
            batch,
        )
        if status:
            raise RuntimeError(
                self._ERRORS.get(status, f"Native error {status}")
            )
        return result

    def __call__(self, tx: Tensor) -> Tensor:
        return self.predict(tx)

    @torch.no_grad()
    def check_against(
        self,
        model: PINN_MOE,
        tx: Tensor,
        *,
        atol: float,
        rtol: float,
    ) -> None:
        """Check numerical agreement for a caller-supplied batch."""
        if model.training:
            raise ValueError(
                "The reference model must be in evaluation mode"
            )
        reference = model.predict(tx)
        actual = self.predict(tx)
        if not torch.isfinite(actual).all():
            raise FloatingPointError("Non-finite native prediction")
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
