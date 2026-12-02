from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True, slots=True)
class StreamTseConfig:
    sample_rate: int = 16_000
    frame_size: int = 160
    encoder_kernel: int = 320
    encoder_channels: int = 512
    bottleneck_channels: int = 128
    hidden_channels: int = 256
    repeats: int = 3
    blocks_per_repeat: int = 8
    embedding_dim: int = 192
    tcn_kernel: int = 3

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StreamTseConfig":
        fields = cls.__dataclass_fields__
        return cls(**{key: int(value) for key, value in payload.items() if key in fields})


class CausalTcnBlock(nn.Module):
    def __init__(self, channels: int, hidden: int, kernel: int, dilation: int) -> None:
        super().__init__()
        self.dilation = dilation
        self.kernel = kernel
        self.context = (kernel - 1) * dilation
        self.in_proj = nn.Conv1d(channels, hidden, 1)
        self.in_norm = ChannelwiseLayerNorm(hidden)
        self.depthwise = nn.Conv1d(hidden, hidden, kernel, dilation=dilation, groups=hidden)
        self.depth_norm = ChannelwiseLayerNorm(hidden)
        self.out_proj = nn.Conv1d(hidden, channels, 1)
        self.activation = nn.PReLU()

    def forward(self, value: Tensor) -> Tensor:
        hidden = self.activation(self.in_norm(self.in_proj(value)))
        hidden = F.pad(hidden, (self.context, 0))
        hidden = self.activation(self.depth_norm(self.depthwise(hidden)))
        return value + self.out_proj(hidden)

    def step(self, value: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.activation(self.in_norm(self.in_proj(value.unsqueeze(-1)))).squeeze(-1)
        sequence = torch.cat([state, hidden.unsqueeze(-1)], dim=-1)
        convolved = F.conv1d(
            sequence,
            self.depthwise.weight,
            self.depthwise.bias,
            dilation=self.dilation,
            groups=self.depthwise.groups,
        )
        convolved = self.activation(self.depth_norm(convolved)).squeeze(-1)
        output = value + self.out_proj(convolved.unsqueeze(-1)).squeeze(-1)
        return output, sequence[:, :, -self.context :]


class ChannelwiseLayerNorm(nn.Module):
    """Normalize channels independently at every time step; never sees future frames."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, value: Tensor) -> Tensor:
        if value.ndim == 2:
            return self.norm(value)
        return self.norm(value.transpose(1, 2)).transpose(1, 2)


class StreamTseModel(nn.Module):
    """Clean-room causal target-speaker Conv-TasNet."""

    def __init__(self, config: StreamTseConfig | None = None) -> None:
        super().__init__()
        self.config = config or StreamTseConfig()
        cfg = self.config
        self.encoder = nn.Conv1d(1, cfg.encoder_channels, cfg.encoder_kernel, stride=cfg.frame_size, bias=False)
        self.bottleneck = nn.Conv1d(cfg.encoder_channels, cfg.bottleneck_channels, 1)
        self.film = nn.ModuleList(
            [nn.Linear(cfg.embedding_dim, cfg.bottleneck_channels * 2) for _ in range(cfg.repeats)]
        )
        self.repeats = nn.ModuleList()
        for _ in range(cfg.repeats):
            self.repeats.append(
                nn.ModuleList(
                    [
                        CausalTcnBlock(
                            cfg.bottleneck_channels,
                            cfg.hidden_channels,
                            cfg.tcn_kernel,
                            2**index,
                        )
                        for index in range(cfg.blocks_per_repeat)
                    ]
                )
            )
        self.mask = nn.Sequential(nn.PReLU(), nn.Conv1d(cfg.bottleneck_channels, cfg.encoder_channels, 1))
        self.activity = nn.Conv1d(cfg.bottleneck_channels, 1, 1)
        self.decoder = nn.ConvTranspose1d(
            cfg.encoder_channels,
            1,
            cfg.encoder_kernel,
            stride=cfg.frame_size,
            bias=False,
        )

    @property
    def algorithmic_delay_samples(self) -> int:
        return self.config.frame_size + (self.config.encoder_kernel - self.config.frame_size)

    def forward(self, mixture: Tensor, embedding: Tensor) -> tuple[Tensor, Tensor]:
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        remainder = mixture.shape[-1] % self.config.frame_size
        if remainder:
            mixture = F.pad(mixture, (0, self.config.frame_size - remainder))
        encoded = F.relu(self.encoder(F.pad(mixture, (self.config.encoder_kernel - self.config.frame_size, 0))))
        hidden = self.bottleneck(encoded)
        for film, blocks in zip(self.film, self.repeats):
            scale, bias = film(embedding).chunk(2, dim=-1)
            hidden = hidden * (1.0 + scale.unsqueeze(-1)) + bias.unsqueeze(-1)
            for block in blocks:
                hidden = block(hidden)
        mask = torch.sigmoid(self.mask(hidden))
        activity = torch.sigmoid(self.activity(hidden)).squeeze(1)
        decoded = self.decoder(encoded * mask)
        return decoded[..., : mixture.shape[-1]].squeeze(1), activity


class StreamTseSession:
    def __init__(self, model: StreamTseModel, embedding: Tensor, *, device: str) -> None:
        self.model = model.eval().to(device)
        self.device = torch.device(device)
        self.embedding = embedding.reshape(1, -1).to(self.device)
        if self.embedding.shape[-1] != model.config.embedding_dim:
            raise ValueError(
                f"Embedding has {self.embedding.shape[-1]} dimensions; model expects {model.config.embedding_dim}."
            )
        self._cuda_graph = None
        self._graph_input = None
        self._graph_output = None
        self._graph_activity = None
        self.reset()

    @property
    def frame_size(self) -> int:
        return self.model.config.frame_size

    @property
    def sample_rate(self) -> int:
        return self.model.config.sample_rate

    @property
    def algorithmic_delay_samples(self) -> int:
        return self.model.algorithmic_delay_samples

    def reset(self) -> None:
        cfg = self.model.config
        if hasattr(self, "encoder_history"):
            self.encoder_history.zero_()
            for state in self.block_states:
                state.zero_()
            self.decoder_tail.zero_()
        else:
            self.encoder_history = torch.zeros(1, 1, cfg.encoder_kernel - cfg.frame_size, device=self.device)
            self.block_states = [
                torch.zeros(1, cfg.hidden_channels, block.context, device=self.device)
                for blocks in self.model.repeats
                for block in blocks
            ]
            self.decoder_tail = torch.zeros(1, 1, cfg.encoder_kernel - cfg.frame_size, device=self.device)
        self.last_activity = 0.0
        self.state_resets = getattr(self, "state_resets", -1) + 1

    @torch.inference_mode()
    def process_frame(self, frame: Tensor) -> Tensor:
        frame = frame.reshape(1, 1, -1).to(self.device)
        if frame.shape[-1] != self.model.config.frame_size:
            raise ValueError(f"Stream-TSE requires exactly {self.model.config.frame_size} samples per model frame.")
        if self._cuda_graph is not None:
            self._graph_input.copy_(frame)
            self._cuda_graph.replay()
            self.last_activity = float(self._graph_activity.item())
            return self._graph_output.reshape(-1)
        output, activity = self._process_frame_tensor(frame)
        self.last_activity = float(activity.item())
        return output.reshape(-1)

    def enable_cuda_graph(self, warmup_steps: int = 3) -> None:
        if self.device.type != "cuda" or self._cuda_graph is not None:
            return
        self._graph_input = torch.zeros(1, 1, self.frame_size, device=self.device)
        warmup_stream = torch.cuda.Stream(device=self.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(warmup_stream), torch.inference_mode():
            for _ in range(warmup_steps):
                self._process_frame_tensor(self._graph_input)
        torch.cuda.current_stream(self.device).wait_stream(warmup_stream)
        self.reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.inference_mode():
            self._graph_output, self._graph_activity = self._process_frame_tensor(self._graph_input)
        self._cuda_graph = graph
        self.reset()

    def _process_frame_tensor(self, frame: Tensor) -> tuple[Tensor, Tensor]:
        cfg = self.model.config
        encoder_input = torch.cat([self.encoder_history, frame], dim=-1)
        self.encoder_history.copy_(encoder_input[:, :, -self.encoder_history.shape[-1] :])
        encoded = F.relu(self.model.encoder(encoder_input)).squeeze(-1)
        hidden = self.model.bottleneck(encoded.unsqueeze(-1)).squeeze(-1)
        state_index = 0
        for film, blocks in zip(self.model.film, self.model.repeats):
            scale, bias = film(self.embedding).chunk(2, dim=-1)
            hidden = hidden * (1.0 + scale) + bias
            for block in blocks:
                hidden, next_state = block.step(hidden, self.block_states[state_index])
                self.block_states[state_index].copy_(next_state)
                state_index += 1
        mask = torch.sigmoid(self.model.mask(hidden.unsqueeze(-1))).squeeze(-1)
        activity = torch.sigmoid(self.model.activity(hidden.unsqueeze(-1))).reshape(())
        decoded = self.model.decoder((encoded * mask).unsqueeze(-1))
        decoded[:, :, : self.decoder_tail.shape[-1]] += self.decoder_tail
        output = decoded[:, :, : cfg.frame_size]
        self.decoder_tail.copy_(decoded[:, :, cfg.frame_size :])
        return output, activity
