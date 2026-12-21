# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test that the batch-invariant mean does not depend on the input's strides."""

import pytest
import torch
from utils import skip_unsupported

from vllm.model_executor.determinism.batch_invariant import mean_batch_invariant
from vllm.platforms import current_platform

DEVICE_TYPE = current_platform.device_type


@skip_unsupported
def test_transposed_input_solo_matches_batched():
    """A single transposed item keeps its strides, a batch is copied by reshape."""
    torch.manual_seed(0)
    x = torch.rand((8, 1152, 256), device=DEVICE_TYPE).transpose(1, 2)

    mean = mean_batch_invariant(x, [-1])
    torch.testing.assert_close(mean, x.double().mean(-1).float())
    for i in range(len(x)):
        solo = x[i : i + 1]
        assert torch.equal(mean_batch_invariant(solo, [-1])[0], mean[i])


@skip_unsupported
@pytest.mark.parametrize("dim", [0, 1, 2])
def test_mean_does_not_depend_on_other_dims(dim):
    torch.manual_seed(0)
    x = torch.rand((64, 1152, 32), device=DEVICE_TYPE).movedim(1, dim).contiguous()

    mean = mean_batch_invariant(x, [dim])
    torch.testing.assert_close(mean, x.double().mean(dim).float())
    other = [d for d in range(3) if d != dim]
    for size0, size1 in [(1, 1), (1, 32), (64, 1), (3, 5)]:
        part = x.narrow(other[0], 0, size0).narrow(other[1], 0, size1).contiguous()
        assert torch.equal(mean_batch_invariant(part, [dim]), mean[:size0, :size1])
