# SPDX-FileCopyrightText: 2024-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: Apache-2.0

"""Provide utilities for layer initialization and parameter accounting."""

import math
from collections.abc import Callable
from typing import Any, Literal, Protocol, cast

import torch
from prettytable import PrettyTable
from torch import nn

from dlk.nets.spectral_norm import get_spectral_norm

# --------------------------------------
# Types
# --------------------------------------

TensorTransform = Callable[[torch.Tensor], torch.Tensor]
Nonlinearity = Literal[
    "linear",
    "conv1d",
    "conv2d",
    "conv3d",
    "conv_transpose1d",
    "conv_transpose2d",
    "conv_transpose3d",
    "sigmoid",
    "tanh",
    "relu",
    "leaky_relu",
    "selu",
]

SUPPORTED_NONLINEARITIES: set[str] = set(Nonlinearity.__args__)

ModuleFactory = Callable[..., nn.Module]
ConvFactory = Callable[[int, int], nn.Module]
LinearFactory = Callable[[int, int], nn.Module]
SampleFactory = Callable[[int, int, int], nn.Module]
NormalizationFactory = Callable[[int], nn.Module]
ActivationFactory = Callable[[], nn.Module]


class WeightedLayer(Protocol):
    """Define the interface required for parameter initialization helpers."""

    @property
    def weight(self) -> torch.Tensor:
        """Return the trainable weight tensor."""
        ...

    @property
    def bias(self) -> torch.Tensor | None:
        """Return the optional trainable bias tensor."""
        ...


WEIGHTED_LAYER_COMPATIBLE_TYPES = (
    nn.Linear,
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
)

# --------------------------------------


def resolve_activation(
    activation: ActivationFactory | bool,
    default: ActivationFactory | None,
    name: str = "activation",
) -> ActivationFactory | None:
    """Resolve an activation argument into a factory or `None`.

    Each layer calls the factory to get its own module, so layers never share
    the parameters of a trainable activation such as `nn.PReLU`.

    Args:
        activation: Activation factory, e.g. `nn.ReLU`; `True` for `default`,
            `False` for no activation.
        default: Factory that `True` maps to, or `None` if `True` is invalid.
        name: Argument name used in error messages.

    Returns:
        The activation factory, or `None` for no activation.

    Raises:
        TypeError: If `activation` is a module instance or not callable.
        ValueError: If `activation` is `True` and there is no `default`.
    """
    if isinstance(activation, bool):
        if not activation:
            return None
        if default is None:
            raise ValueError(
                f"invalid arg: {name}=True has no default; pass a factory such as "
                "nn.ReLU, or False"
            )
        return default
    if isinstance(activation, nn.Module) or not callable(activation):
        raise TypeError(
            f"invalid arg: {name} must be a factory such as nn.ReLU or a bool, "
            f"got {activation!r}"
        )
    return activation


def _resolve_nonlinearity(
    activation_name: str,
    default: Nonlinearity,
) -> Nonlinearity:
    """Resolve a string activation name into a supported nonlinearity literal.

    Args:
        activation_name: Raw name of the activation to resolve.
        default: Fallback nonlinearity when the name is unsupported.

    Returns:
        Valid nonlinearity literal accepted by ``torch.nn.init.calculate_gain``.
    """
    normalized_name = (
        "relu"
        if activation_name.lower() in {"silu", "gelu"}
        else activation_name.lower()
    )
    if normalized_name in SUPPORTED_NONLINEARITIES:
        return cast(Nonlinearity, normalized_name)
    return default


def get_gain(
    activation: object | None,
    default: Nonlinearity = "linear",
) -> float:
    """Calculate the gain for parameter initialization.

    Args:
        activation: Activation-like value used by the layer, or ``None``.
        default: Fallback gain mode when activation lookup fails.

    Returns:
        Gain value for initialization.
    """
    if isinstance(activation, nn.Module):
        activation_name = type(activation).__name__.lower()
        nonlinearity = _resolve_nonlinearity(activation_name, default)
        return nn.init.calculate_gain(nonlinearity)
    return nn.init.calculate_gain(default)


def _resolve_layer(module: Any, *, name: str = "module") -> WeightedLayer:
    # check the module class
    if not isinstance(module, WEIGHTED_LAYER_COMPATIBLE_TYPES):
        raise TypeError(
            f"{name} must be a supported Linear/Conv* layer, got {type(module).__name__}"
        )

    # validate protocol fields
    if not isinstance(module.weight, torch.Tensor):
        raise TypeError(f"{name}.weight must be a torch.Tensor")
    if module.bias is not None and not isinstance(module.bias, torch.Tensor):
        raise TypeError(f"{name}.bias must be torch.Tensor | None")

    return cast(WeightedLayer, module)


def set_init_parameters(
    layer: Any,
    gain: float = 1.0,
    bias_scale: float = 0.1,
) -> None:
    """Initialize trainable parameters of a layer.

    Layers wrapped with `parametrizations.spectral_norm` get an orthogonal weight in
    place of Xavier's. The normalization divides out any weight scale, so
    `gain` has no effect on them, and an orthogonal weight keeps every singular
    value at 1, so the layer starts norm-preserving (Anil et al., 2019). For
    convolutions, the normalization bounds the reshaped kernel matrix, not the
    convolution operator, whose norm can be larger (Sedghi et al., 2019; Gouk
    et al., 2021; Farnia et al., 2019).

    References:
        Miyato et al., "Spectral Normalization for Generative Adversarial
        Networks", ICLR 2018. https://arxiv.org/abs/1802.05957

        Anil et al., "Sorting Out Lipschitz Function Approximation", ICML 2019.
        https://arxiv.org/abs/1811.05381

        Sedghi et al., "The Singular Values of Convolutional Layers", ICLR 2019.
        https://arxiv.org/abs/1805.10408

        Gouk et al., "Regularisation of Neural Networks by Enforcing Lipschitz
        Continuity", Machine Learning 2021. https://arxiv.org/abs/1804.04368

        Farnia et al., "Generalizable Adversarial Training via Spectral
        Normalization", ICLR 2019. https://arxiv.org/abs/1811.07457

    Args:
        layer: Layer to initialize.
        gain: Gain scaling for Xavier initialization and the bias range.
        bias_scale: Uniform scale factor used for bias initialization.

    Returns:
        None.
    """
    spectral_norm_and_weight = get_spectral_norm(layer)
    layer = _resolve_layer(layer)
    if spectral_norm_and_weight is None:
        nn.init.xavier_uniform_(layer.weight, gain=gain)
    else:
        # initialize the trainable weight; `layer.weight` is derived from it
        spectral_norm, weight_orig = spectral_norm_and_weight
        nn.init.orthogonal_(weight_orig)
        # re-sync power-iteration vectors, as registering the parametrization does
        weight_mat = spectral_norm._reshape_weight_to_matrix(weight_orig.detach())
        spectral_norm._power_method(weight_mat, 15)
    if layer.bias is not None:
        lim = bias_scale * gain / math.sqrt(layer.bias.size(0))
        nn.init.uniform_(layer.bias, a=-lim, b=+lim)


def set_zero_parameters(layer: nn.Module) -> nn.Module:
    """Set all layer parameters to zero.

    Args:
        layer: Layer whose parameters are zeroed.

    Returns:
        The same layer with zeroed parameters.
    """
    for parameter in layer.parameters():
        torch.nn.init.zeros_(parameter)
    return layer


def get_parameters(net: nn.Module) -> tuple[int, int, PrettyTable]:
    """Build a table with parameter counts and trainability flags for a network.

    Source:
        https://stackoverflow.com/questions/49201236/check-the-total-number-of-parameters-in-a-pytorch-model

    Args:
        net: Network to inspect.

    Returns:
        Tuple containing trainable parameter count, non-trainable parameter
        count, and a formatted ``PrettyTable`` summary.
    """
    table = PrettyTable(["Module name", "Num. parameters", "Trainable"])
    table.align["Module name"] = "l"
    table.align["Num. parameters"] = "r"
    table.align["Trainable"] = "c"
    n_trainable_params = 0
    n_nontrainable_params = 0
    for name, parameter in net.named_parameters():
        n_params = parameter.numel()
        if parameter.requires_grad:
            table.add_row([name, n_params, True])
            n_trainable_params += n_params
        else:
            table.add_row([name, n_params, False])
            n_nontrainable_params += n_params
    table.add_divider()
    table.add_row(
        ["Total number of trainable parameters", f"{n_trainable_params}", True]
    )
    table.add_row(
        ["Total number of non-trainable parameters", f"{n_nontrainable_params}", False]
    )
    return n_trainable_params, n_nontrainable_params, table


def count_trainable_parameters(net: nn.Module) -> int:
    """Count the number of trainable parameters in a network.

    Args:
        net: Network to inspect.

    Returns:
        Number of parameters with ``requires_grad=True``.
    """
    assert isinstance(net, nn.Module), "Expected 'net' to be an nn.Module."
    return sum(
        parameter.numel() for parameter in net.parameters() if parameter.requires_grad
    )


def count_all_parameters(net: nn.Module) -> int:
    """Count the total number of parameters in a network.

    Args:
        net: Network to inspect.

    Returns:
        Total number of parameters, including non-trainable parameters.
    """
    assert isinstance(net, nn.Module), "Expected 'net' to be an nn.Module."
    return sum(parameter.numel() for parameter in net.parameters())
