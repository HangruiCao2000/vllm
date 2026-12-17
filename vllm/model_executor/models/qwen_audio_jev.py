# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from Qwen-Audio-Jev (https://github.com/QwenAudio/Qwen-Audio-Jev, MIT),
# whose audio encoder and adaptor are adapted from Megatron-LM
# (Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.)
"""Qwen-Audio-Jev: audio decisions read by heads at a `<decide>` token.

A Qwen3.5 backbone (MoE for the base variant, dense for tiny) reads the
request, then the audio's embeddings, then `<decide>`. Three linear heads score
the final hidden state of `<decide>`: `choice` (up to 64 options), `noul` (one
logit) and `score` (up to 10 levels). They are stacked into one `score`
classifier of 75 rows, read with the `classify` task at the last token; the
structured decisions endpoint slices out a question's rows.
"""

from collections.abc import Iterable, Mapping, Sequence
from functools import cached_property
from io import BytesIO
from typing import Any, Literal, TypedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import BatchFeature

from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import (
    AudioProcessorItems,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.qwen_audio_jev import QwenAudioJevConfig
from vllm.transformers_utils.repo_utils import get_hf_file_bytes

from .interfaces import (
    HasInnerState,
    IsHybrid,
    MultiModalEmbeddings,
    SupportsMultiModal,
    _require_is_multimodal,
)
from .interfaces_base import VllmModelForPooling, default_pooling_type
from .qwen3_5 import Qwen3_5ForCausalLMBase, Qwen3_5Model
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    maybe_prefix,
)

SAMPLING_RATE = 16_000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 128
AUDIO_START = "<|audio_start|>"
AUDIO_PAD = "<|audio_pad|>"
AUDIO_END = "<|audio_end|>"
#: The longest audio one request may attach, in seconds.
MAX_AUDIO_SECONDS = 600
#: The reference SDK attaches one or two audios to a question.
MAX_AUDIOS = 2
#: Streaming (Tiny only): each 160 ms chunk is one audio token, then a query.
STREAM_CHUNK_SAMPLES = 2560
STREAM_DECIDE = "<decide_streaming>"
#: `mm_processor_kwargs` that select streaming packing of an audio, and allow
#: zero-padding a partial final chunk.
STREAMING_KWARG = "jev_streaming"
PAD_FINAL_CHUNK_KWARG = "jev_pad_final_chunk"


def jev_audio_token_count(frames: int, downsample: int, window_size: int) -> int:
    """The embeddings the encoder and adaptor make of `frames` mel frames. The
    audio is encoded in windows of `window_size` frames."""
    windows, tail = divmod(frames, window_size)
    per_window = (window_size + downsample - 1) // downsample
    return windows * per_window + (tail + downsample - 1) // downsample


def jev_log_mel(waveform: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    """Whisper log-mel features `[frames, 128]` of a 16 kHz mono waveform, with
    the dynamic-range floor taken over the whole clip."""
    window = torch.hann_window(N_FFT)
    stft = torch.stft(
        waveform.float(), N_FFT, HOP_LENGTH, window=window, return_complex=True
    )
    # Whisper drops the last frame.
    magnitudes = stft[..., :-1].abs() ** 2
    log_spec = torch.clamp(filters @ magnitudes, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).transpose(0, 1).contiguous()


class JevAudioInputs(TypedDict):
    """`input_features` holds one tensor per audio: `[frames, 128]` mel
    features, or `[chunks, 16, 128]` for a streamed audio's 160 ms chunks."""

    type: Literal["audio_features"]
    input_features: torch.Tensor | list[torch.Tensor]


# ---------------------------------------------------------------- processing


class JevProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> QwenAudioJevConfig:
        return self.ctx.get_hf_config(QwenAudioJevConfig)

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(
            target_sr=SAMPLING_RATE,
            target_channels=1,
            expected_hidden_size=self._get_expected_hidden_size(),
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": MAX_AUDIOS}

    @cached_property
    def mel_filters(self) -> torch.Tensor:
        model_config = self.ctx.model_config
        data = get_hf_file_bytes(
            "mel_filters.npz", model_config.model, model_config.revision
        )
        if data is None:
            raise ValueError("Qwen-Audio-Jev checkpoints need mel_filters.npz")
        with np.load(BytesIO(data), allow_pickle=False) as f:
            return torch.from_numpy(f[f"mel_{N_MELS}"]).float()

    @property
    def downsample(self) -> int:
        # Two stride-2 convolutions, then the adaptor's frame stacking.
        return 4 * self.get_hf_config().audio_config["adaptor_downsample_rate"]

    def num_audio_tokens(self, frames: int) -> int:
        window = self.get_hf_config().audio_config["window_size"]
        return jev_audio_token_count(frames, self.downsample, window)

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int]:
        frames = MAX_AUDIO_SECONDS * SAMPLING_RATE // HOP_LENGTH
        return {"audio": self.num_audio_tokens(frames)}


class JevDummyInputsBuilder(BaseDummyInputsBuilder[JevProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return (AUDIO_START + AUDIO_PAD + AUDIO_END) * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        return {
            "audio": self._get_dummy_audios(
                length=MAX_AUDIO_SECONDS * SAMPLING_RATE,
                num_audios=mm_counts.get("audio", 0),
                overrides=mm_options.get("audio"),
            )
        }


class JevMultiModalProcessor(BaseMultiModalProcessor[JevProcessingInfo]):
    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        audios = hf_data.get("audio") or []
        streaming = bool(hf_kwargs.get(STREAMING_KWARG, False))
        pad_final = bool(hf_kwargs.get(PAD_FINAL_CHUNK_KWARG, False))
        if streaming and self.info.downsample != 16:
            raise ValueError(
                "streaming needs Qwen-Audio-3.1-Jev-Tiny (one token per 16 mel frames)"
            )
        filters = self.info.mel_filters
        features = []
        for audio in audios:
            waveform = torch.as_tensor(np.asarray(audio, dtype=np.float32))
            if waveform.ndim != 1 or waveform.numel() < N_FFT:
                raise ValueError(
                    f"an audio must be mono and at least {N_FFT} samples long"
                )
            if waveform.numel() > MAX_AUDIO_SECONDS * SAMPLING_RATE:
                raise ValueError(f"an audio is longer than {MAX_AUDIO_SECONDS} seconds")
            if not streaming:
                mel = jev_log_mel(waveform, filters)
            else:
                padding = (-waveform.numel()) % STREAM_CHUNK_SAMPLES
                if padding and not pad_final:
                    raise ValueError(
                        "a streamed audio ends in a partial 160 ms chunk; set "
                        f"{PAD_FINAL_CHUNK_KWARG} to zero-pad it"
                    )
                chunks = F.pad(waveform, (0, padding)).reshape(-1, STREAM_CHUNK_SAMPLES)
                # Each chunk is its own clip, with its own dynamic-range floor.
                mel = torch.stack([jev_log_mel(c, filters) for c in chunks])
            if not torch.isfinite(mel).all():
                raise ValueError("an audio has non-finite features")
            features.append(mel)
        return BatchFeature({"input_features": features}, tensor_type=None)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {"input_features": MultiModalFieldConfig.batched("audio")}

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        vocab = self.info.get_tokenizer().get_vocab()
        pad_id = vocab[AUDIO_PAD]
        streaming = bool(hf_processor_mm_kwargs.get(STREAMING_KWARG, False))
        features = out_mm_kwargs.get_data().get("input_features")

        def replacement(item_idx: int):
            if features is not None:
                value = features[item_idx]
                frames, chunks = value.shape[0], value.shape[0]
            else:
                audios = mm_items.get_items("audio", AudioProcessorItems)
                samples = audios.get_audio_length(item_idx)
                frames = samples // HOP_LENGTH
                chunks = -(-samples // STREAM_CHUNK_SAMPLES)
            if streaming:
                # One audio token per chunk, each followed by its query.
                tokens = [pad_id, vocab[STREAM_DECIDE]] * chunks
            else:
                tokens = [pad_id] * self.info.num_audio_tokens(frames)
            return PromptUpdateDetails.select_token_id(tokens, embed_token_id=pad_id)

        return [
            PromptReplacement(
                modality="audio", target=[pad_id], replacement=replacement
            )
        ]


# ------------------------------------------------------------ audio encoders


def _valid_mask(lengths: torch.Tensor, size: int) -> torch.Tensor:
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


class JevConv1d(nn.Module):
    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.conv = nn.Conv1d(input_size, output_size, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class JevFsmnAttention(nn.Module):
    """Self-attention with rotary positions plus an FSMN memory of the values."""

    def __init__(self, size: int, heads: int, kernel_size: int, rope_theta: float):
        super().__init__()
        self.heads, self.rope_theta = heads, rope_theta
        self.query = nn.Linear(size, size)
        self.key = nn.Linear(size, size, bias=False)
        self.value = nn.Linear(size, size)
        self.out = nn.Linear(size, size)
        self.fsmn_block = nn.Conv1d(size, size, kernel_size, groups=size, bias=False)
        self.padding = (kernel_size - 1) // 2

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, time, size = x.shape
        head_dim = size // self.heads
        q, k, v = self.query(x), self.key(x), self.value(x)
        memory = v * mask[..., None]
        memory = self.fsmn_block(
            F.pad(memory.transpose(1, 2), (self.padding, self.padding))
        )
        memory = (memory.transpose(1, 2) + v * mask[..., None]) * mask[..., None]
        q, k, v = (
            t.reshape(batch, time, self.heads, head_dim).transpose(1, 2)
            for t in (q, k, v)
        )
        # The angles are computed in FP32, then rounded to the activations'
        # dtype, as in the reference encoder.
        frequency = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, head_dim, 2, device=x.device).float() / head_dim)
        )
        angle = torch.outer(torch.arange(time, device=x.device).float(), frequency)
        angle = torch.cat((angle, angle), dim=-1)
        cos = angle.cos().to(x.dtype)[None, None]
        sin = angle.sin().to(x.dtype)[None, None]

        def rotate(t: torch.Tensor) -> torch.Tensor:
            left, right = t.chunk(2, dim=-1)
            return t * cos + torch.cat((-right, left), dim=-1) * sin

        result = F.scaled_dot_product_attention(
            rotate(q), rotate(k), v, attn_mask=mask[:, None, None, :]
        )
        result = result.masked_fill(~mask[:, None, :, None], 0)
        out = self.out(result.transpose(1, 2).reshape(batch, time, size))
        return out + memory


class JevFsmnEncoderLayer(nn.Module):
    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        size = config["encoder_dim"]
        self.attn = JevFsmnAttention(
            size, config["attention_heads"], config["kernel_size"], config["rope_theta"]
        )
        self.attn_ln = nn.LayerNorm(size)
        self.mlp = nn.Sequential(
            nn.Linear(size, size * 4), nn.GELU(), nn.Linear(size * 4, size)
        )
        self.mlp_ln = nn.LayerNorm(size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_ln(x), mask)
        return x + self.mlp(self.mlp_ln(x))


class JevAudioEncoder(nn.Module):
    """The base variant's encoder: bidirectional FSMN-attention blocks."""

    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        size = config["encoder_dim"]
        self.conv1 = JevConv1d(config["input_size"], size)
        self.conv2 = JevConv1d(size, size)
        self.blocks = nn.ModuleList(
            [JevFsmnEncoderLayer(config) for _ in range(config["num_blocks"])]
        )
        self.ln_post = nn.LayerNorm(size)

    def forward(
        self, speech: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.gelu(self.conv1(speech.transpose(1, 2)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        lengths = ((lengths + 1) // 2 + 1) // 2
        mask = _valid_mask(lengths, x.shape[1])
        for block in self.blocks:
            x = block(x, mask)
        return self.ln_post(x), lengths


class JevRMSNorm(nn.Module):
    """RMSNorm computed in FP32, scaled after rounding (Qwen3)."""

    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * value.to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


class JevQwen3Attention(nn.Module):
    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        size, self.head_dim = config["encoder_dim"], config["head_dim"]
        self.heads, self.kv_heads = config["attention_heads"], config["kv_heads"]
        eps = config["rms_norm_eps"]
        self.q_proj = nn.Linear(size, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(size, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(size, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, size, bias=False)
        self.q_norm = JevRMSNorm(self.head_dim, eps)
        self.k_norm = JevRMSNorm(self.head_dim, eps)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        batch, time, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(batch, time, -1, self.head_dim))
        k = self.k_norm(self.k_proj(x).view(batch, time, -1, self.head_dim))
        v = self.v_proj(x).view(batch, time, -1, self.head_dim)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        groups = self.heads // self.kv_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(batch, time, -1))


class JevQwen3MLP(nn.Module):
    def __init__(self, size: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(size, intermediate, bias=False)
        self.up_proj = nn.Linear(size, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class JevQwen3EncoderLayer(nn.Module):
    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        size, eps = config["encoder_dim"], config["rms_norm_eps"]
        self.self_attn = JevQwen3Attention(config)
        self.mlp = JevQwen3MLP(size, config["intermediate_size"])
        self.input_layernorm = JevRMSNorm(size, eps)
        self.post_attention_layernorm = JevRMSNorm(size, eps)

    def forward(self, x, mask, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), mask, cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class JevTinyAudioEncoder(nn.Module):
    """The tiny variant's encoder: Qwen3 blocks, bidirectional within each
    block of `block_causal_size` frames and causal across blocks."""

    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        size = config["encoder_dim"]
        self.conv1 = JevConv1d(config["input_size"], config["conv_dim"])
        self.conv2 = JevConv1d(config["conv_dim"], size)
        self.block_size = config["block_causal_size"]
        self.head_dim = config["head_dim"]
        self.rope_theta = config["rope_theta"]
        self.layers = nn.ModuleList(
            [JevQwen3EncoderLayer(config) for _ in range(config["num_blocks"])]
        )
        self.norm = JevRMSNorm(size, config["rms_norm_eps"])

    def forward(
        self, speech: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.gelu(self.conv1(speech.transpose(1, 2)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        lengths = ((lengths + 1) // 2 + 1) // 2
        valid = _valid_mask(lengths, x.shape[1])
        positions = torch.arange(x.shape[1], device=x.device)
        blocks = positions // self.block_size
        mask = valid[:, None, None, :] & (blocks[None, :] <= blocks[:, None])
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, device=x.device).float()
                / self.head_dim
            )
        )
        angle = torch.outer(positions.float(), inv_freq)
        angle = torch.cat((angle, angle), dim=-1)
        cos = angle.cos().to(x.dtype)[None, None]
        sin = angle.sin().to(x.dtype)[None, None]
        for layer in self.layers:
            x = layer(x, mask, cos, sin)
        return self.norm(x).masked_fill(~valid[..., None], 0), lengths


class JevAdaptorAttention(nn.Module):
    def __init__(self, size: int, heads: int):
        super().__init__()
        self.heads = heads
        self.w_qs = nn.Linear(size, size)
        self.w_ks = nn.Linear(size, size)
        self.w_vs = nn.Linear(size, size)
        self.linear = nn.Linear(size, size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, time, size = x.shape
        q, k, v = (
            proj(x).reshape(batch, time, self.heads, -1).transpose(1, 2)
            for proj in (self.w_qs, self.w_ks, self.w_vs)
        )
        scores = (q @ k.transpose(-2, -1)) / (q.shape[-1] ** 0.5)
        invalid = ~mask[:, None, None, :]
        probs = scores.masked_fill(invalid, -float("inf")).softmax(-1)
        probs = probs.masked_fill(invalid, 0.0)
        return self.linear((probs @ v).transpose(1, 2).reshape(batch, time, size))


class JevAdaptorFeedForward(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.w_1 = nn.Linear(size, size // 4)
        self.w_2 = nn.Linear(size // 4, size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(F.relu(self.w_1(x)))


class JevAdaptorLayer(nn.Module):
    def __init__(self, size: int, heads: int):
        super().__init__()
        self.self_attn = JevAdaptorAttention(size, heads)
        self.feed_forward = JevAdaptorFeedForward(size)
        self.norm1 = nn.LayerNorm(size, eps=1e-12)
        self.norm2 = nn.LayerNorm(size, eps=1e-12)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), mask)
        return x + self.feed_forward(self.norm2(x))


class JevAudioAdaptor(nn.Module):
    """Stacks `adaptor_downsample_rate` frames and projects them to the
    backbone's width."""

    def __init__(self, config: Mapping[str, Any], hidden_size: int):
        super().__init__()
        self.k = config["adaptor_downsample_rate"]
        self.linear1 = nn.Linear(
            config["encoder_dim"] * self.k, config["adaptor_ffn_dim"]
        )
        self.linear2 = nn.Linear(config["adaptor_ffn_dim"], hidden_size)
        self.blocks = nn.ModuleList(
            [
                JevAdaptorLayer(hidden_size, config["adaptor_attention_heads"])
                for _ in range(config["adaptor_num_layers"])
            ]
        )

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, time, size = x.shape
        chunks = (time + self.k - 1) // self.k
        x = F.pad(x, (0, 0, 0, chunks * self.k - time))
        x = self.linear2(F.relu(self.linear1(x.reshape(batch, chunks, size * self.k))))
        lengths = (lengths + self.k - 1) // self.k
        mask = _valid_mask(lengths, chunks)
        for block in self.blocks:
            x = block(x, mask)
        return x, lengths


# --------------------------------------------------------------------- model


@default_pooling_type(seq_pooling_type="LAST")
@MULTIMODAL_REGISTRY.register_processor(
    JevMultiModalProcessor,
    info=JevProcessingInfo,
    dummy_inputs=JevDummyInputsBuilder,
)
class JevForAudioDecision(
    nn.Module,
    SupportsMultiModal,
    HasInnerState,
    IsHybrid,
    VllmModelForPooling,
):
    is_pooling_model = True

    packed_modules_mapping = Qwen3_5ForCausalLMBase.packed_modules_mapping

    # The base variant keeps a `Qwen3_5MoeForCausalLM` (`language_model.model`),
    # the tiny one a bare `Qwen3_5TextModel` (`language_model`).
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"language_model.model.": "language_model."}
    )

    #: The heads, in the order they are stacked into `score`.
    HEADS = ("choice", "noul", "score")

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return AUDIO_START + AUDIO_PAD + AUDIO_END
        raise ValueError("Only audio modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: QwenAudioJevConfig = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        self.config = config
        self.vllm_config = vllm_config
        audio_config = config.audio_config
        self.window_size = audio_config["window_size"]
        self.max_windows_per_batch = audio_config["max_windows_per_batch"]
        self.bin_threshold = audio_config["bin_threshold"]

        with self._mark_tower_model(vllm_config, "audio"):
            encoder_cls = (
                JevTinyAudioEncoder if config.variant == "tiny" else JevAudioEncoder
            )
            self.audio_encoder = encoder_cls(audio_config)
            self.audio_adaptor = JevAudioAdaptor(audio_config, config.hidden_size)

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5Model(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

        self.head_sizes = {
            "choice": config.max_choice_options,
            "noul": 1,
            "score": config.max_score_levels,
        }
        self.score = ReplicatedLinear(
            config.hidden_size,
            config.num_decision_logits,
            bias=True,
            params_dtype=model_config.head_dtype,
            quant_config=None,
            return_bias=False,
            prefix=maybe_prefix(prefix, "score"),
        )
        pooler_config = model_config.pooler_config
        assert pooler_config is not None
        self.pooler = DispatchPooler.for_seq_cls(pooler_config, classifier=self.score)
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    # ------------------------------------------------------------- audio

    def _parse_audio_input(self, **kwargs: object) -> JevAudioInputs | None:
        features = kwargs.pop("input_features", None)
        if features is None:
            return None
        return JevAudioInputs(type="audio_features", input_features=features)

    def _encode_audio(self, speech: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Each audio's embeddings. Long audios are encoded in independent
        windows, batched by length as in the reference implementation."""
        param = self.audio_encoder.conv1.conv.weight
        chunks = [
            (i, start, value[start : start + self.window_size])
            for i, value in enumerate(speech)
            for start in range(0, len(value), self.window_size)
        ]
        chunks.sort(key=lambda item: len(item[2]))
        bins: list[list[tuple[int, int, torch.Tensor]]] = []
        current: list[tuple[int, int, torch.Tensor]] = []
        for chunk in chunks:
            if current and (
                len(current) >= self.max_windows_per_batch
                or len(chunk[2]) > len(current[-1][2]) + self.bin_threshold
            ):
                bins.append(current)
                current = []
            current.append(chunk)
        bins.append(current)

        outputs: dict[tuple[int, int], torch.Tensor] = {}
        for group in bins:
            features = nn.utils.rnn.pad_sequence(
                [item[2].to(param.device, param.dtype) for item in group],
                batch_first=True,
            )
            lengths = torch.tensor(
                [len(item[2]) for item in group], device=param.device
            )
            encoded, lengths = self.audio_encoder(features, lengths)
            adapted, lengths = self.audio_adaptor(encoded, lengths)
            for item, value, length in zip(group, adapted, lengths.tolist()):
                outputs[(item[0], item[1])] = value[:length]
        return [
            torch.cat([outputs[key] for key in sorted(outputs) if key[0] == index])
            for index in range(len(speech))
        ]

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        audio_input = self._parse_audio_input(**kwargs)
        if audio_input is None:
            return []
        features = audio_input["input_features"]
        items = list(features) if isinstance(features, torch.Tensor) else features
        # A streamed audio's chunks are encoded as independent clips, each
        # making one embedding; a whole audio is encoded in 60 s windows.
        clips: list[torch.Tensor] = []
        owners: list[int] = []
        for i, item in enumerate(items):
            parts = list(item) if item.ndim == 3 else [item]
            clips.extend(parts)
            owners.extend([i] * len(parts))
        encoded = self._encode_audio(clips)
        return tuple(
            torch.cat([e for e, o in zip(encoded, owners) if o == i])
            for i in range(len(items))
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=_require_is_multimodal(is_multimodal),
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    # ------------------------------------------------------------ hybrid

    get_mamba_state_dtype_from_config = classmethod(
        Qwen3_5ForCausalLMBase.get_mamba_state_dtype_from_config.__func__
    )
    get_mamba_state_shape_from_config = classmethod(
        Qwen3_5ForCausalLMBase.get_mamba_state_shape_from_config.__func__
    )
    get_mamba_state_copy_func = classmethod(
        Qwen3_5ForCausalLMBase.get_mamba_state_copy_func.__func__
    )

    # ----------------------------------------------------------- weights

    def _load_head(self, name: str, tensor: torch.Tensor) -> str:
        """Copy one decision head's weight or bias into its rows of `score`."""
        _, head, kind = name.rsplit(".", 2)
        start = 0
        for other in self.HEADS:
            if other == head:
                break
            start += self.head_sizes[other]
        rows = self.head_sizes[head]
        param = getattr(self.score, kind)
        if tensor.shape[0] != rows:
            raise ValueError(
                f"decision head {head} has {tensor.shape[0]} rows, expected {rows}"
            )
        with torch.no_grad():
            param[start : start + rows].copy_(tensor.to(param.dtype))
        return f"score.{kind}"

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        head_parts: set[str] = set()

        def rest():
            for name, tensor in weights:
                if name.startswith("jev_decision_head."):
                    head_parts.add(name)
                    loaded.add(self._load_head(name, tensor))
                else:
                    yield name, tensor

        loader = AutoWeightsLoader(self)
        loaded |= loader.load_weights(rest(), mapper=self.hf_to_vllm_mapper)
        expected = {
            f"jev_decision_head.{head}.{kind}"
            for head in self.HEADS
            for kind in ("weight", "bias")
        }
        if head_parts != expected:
            raise ValueError(
                f"missing decision head weights: {sorted(expected - head_parts)}"
            )
        return loaded
