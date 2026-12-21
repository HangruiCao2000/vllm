# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A Conv2d patch embedding must not depend on the other images in its batch."""

import pytest
import torch
from utils import skip_unsupported

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.conv import Conv2dLayer


@skip_unsupported
@pytest.mark.parametrize(
    "kernel,image",
    [
        ((14, 14), (336, 336)),  # CLIP-L/14-336
        ((14, 14), (384, 384)),  # SigLIP-so400m-384
    ],
)
def test_patch_embedding_batch_invariant(kernel, image):
    torch.manual_seed(0)
    with set_current_vllm_config(VllmConfig()), torch.inference_mode():
        layer = Conv2dLayer(3, 1024, kernel, stride=kernel, params_dtype=torch.bfloat16)
        layer = layer.cuda()
        layer.weight.normal_(std=0.02)
        layer.bias.normal_(std=0.02)
        x = torch.randn(64, 3, *image, device="cuda", dtype=torch.bfloat16)
        ref = layer.forward_cuda(x[:1])
        torch.testing.assert_close(
            ref, layer._forward_conv(x[:1]), rtol=2e-2, atol=2e-2
        )
        for n in (2, 7, 64):
            out = layer.forward_cuda(x[:n])[:1]
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
