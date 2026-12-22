"""Type aliases for numeric arrays yielded by time series iterators."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, TypeIs

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import torch

# A `type` alias is evaluated lazily, so importing it does not import torch.
type NumericArray = NDArray[np.integer | np.floating] | torch.Tensor


def is_tensor(value: object) -> TypeIs[torch.Tensor]:
    """
    Tell whether a value is a torch tensor, without importing torch.

    A tensor can exist only once torch has been imported, so when it has not
    been, the value cannot be one.

    Parameters
    ----------
    value: object
        The value to check.

    Returns
    -------
    bool: Whether the value is a `torch.Tensor`.
    """
    if "torch" not in sys.modules:
        return False
    import torch

    return isinstance(value, torch.Tensor)
