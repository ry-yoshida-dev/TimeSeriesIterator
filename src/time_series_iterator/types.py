"""Type aliases for numeric arrays yielded by time series iterators."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import torch

    # typing has TypeIs from Python 3.13 on; annotations are not evaluated, so it is read only here.
    from typing_extensions import TypeIs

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
