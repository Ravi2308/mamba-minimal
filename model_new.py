"""Simple, minimal implementation of Mamba in one file of PyTorch
with learnable PE-modulated (alpha, beta) input for delta.
"""
from __future__ import annotations
import math
import json
from typing import Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from einops import rearrange, repeat, einsum


def sinusoidal_pe(seq_len: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Returns sinusoidal PE of shape (seq_len, dim)."""
    positions = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    half_dim = dim // 2
    if half_dim == 0:
        return torch.zeros((seq_len, dim), device=device, dtype=dtype)
    div_term = torch.exp(
        torch.arange(half_dim, device=device, dtype=torch.float32) * (-math.log(10000.0) / half_dim)
    )
    angles = positions * div_term.unsqueeze(0)
    pe = torch.zeros((seq_len, dim), device=device, dtype=torch.float32)
    pe[:, 0 : 2 * half_dim : 2] = torch.sin(angles)
    pe[:, 1 : 2 * half_dim : 2] = torch.cos(angles)
    return pe.to(dtype=dtype)


@dataclass
class ModelArgs:
    d_model: int
    n_layer: int
    vocab_size: int
    d_state: int = 16
    expand: int = 2
    dt_rank: Union[int, str] = 'auto'
    d_conv: int = 4
    pad_vocab_size_multiple: int = 8
    conv_bias: bool = True
    bias: bool = False

    def __post_init__(self):
        self.d_inner = int(self.expand * self.d_model)

        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)

        if self.vocab_size % self.pad_vocab_size_multiple != 0:
            self.vocab_size += (
                self.pad_vocab_size_multiple - self.vocab_size % self.pad_vocab_size_multiple
            )


class Mamba(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args

        self.embedding = nn.Embedding(args.vocab_size, args.d_model)
        self.layers = nn.ModuleList([ResidualBlock(args) for _ in range(args.n_layer)])
        self.norm_f = RMSNorm(args.d_model)

        self.lm_head = nn.Linear(args.d_model, args.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids):
        x = self.embedding(input_ids)

        for layer in self.layers:
            x = layer(x)

        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits

    @staticmethod
    def from_pretrained(pretrained_model_name: str):
        from transformers.utils import WEIGHTS_NAME, CONFIG_NAME
        from transformers.utils.hub import cached_file

        def load_config_hf(model_name):
            resolved_archive_file = cached_file(
                model_name, CONFIG_NAME, _raise_exceptions_for_missing_entries=False
            )
            return json.load(open(resolved_archive_file))

        def load_state_dict_hf(model_name, device=None, dtype=None):
            resolved_archive_file = cached_file(
                model_name, WEIGHTS_NAME, _raise_exceptions_for_missing_entries=False
            )
            return torch.load(resolved_archive_file, weights_only=True, map_location='cpu', mmap=True)

        config_data = load_config_hf(pretrained_model_name)
        args = ModelArgs(
            d_model=config_data['d_model'],
            n_layer=config_data['n_layer'],
            vocab_size=config_data['vocab_size'],
        )
        model = Mamba(args)

        state_dict = load_state_dict_hf(pretrained_model_name)
        new_state_dict = {key.replace('backbone.', ''): val for key, val in state_dict.items()}
        # strict=False because pe_proj is a new learnable layer not in base Mamba checkpoints
        model.load_state_dict(new_state_dict, strict=False)
        return model


class ResidualBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.mixer = MambaBlock(args)
        self.norm = RMSNorm(args.d_model)

    def forward(self, x):
        return self.mixer(self.norm(x)) + x


class MambaBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args

        self.in_proj = nn.Linear(args.d_model, args.d_inner * 2, bias=args.bias)

        self.conv1d = nn.Conv1d(
            in_channels=args.d_inner,
            out_channels=args.d_inner,
            bias=args.conv_bias,
            kernel_size=args.d_conv,
            groups=args.d_inner,
            padding=args.d_conv - 1,
        )

        # Learnable PE projection for delta modulation: d_in -> 2 * d_in (alpha, beta)
        self.pe_proj = nn.Linear(args.d_inner, args.d_inner * 2, bias=True)

        # x_proj takes PE-modulated x and outputs input-specific delta, B, C
        self.x_proj = nn.Linear(args.d_inner, args.dt_rank + args.d_state * 2, bias=False)

        # dt_proj projects delta from dt_rank to d_in
        self.dt_proj = nn.Linear(args.dt_rank, args.d_inner, bias=True)

        A = repeat(torch.arange(1, args.d_state + 1), 'n -> d n', d=args.d_inner)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(args.d_inner))
        self.out_proj = nn.Linear(args.d_inner, args.d_model, bias=args.bias)

    def forward(self, x):
        (b, l, d) = x.shape

        x_and_res = self.in_proj(x)
        (x, res) = x_and_res.split(split_size=[self.args.d_inner, self.args.d_inner], dim=-1)

        x = rearrange(x, 'b l d_in -> b d_in l')
        x = self.conv1d(x)[:, :, :l]
        x = rearrange(x, 'b d_in l -> b l d_in')

        x = F.silu(x)

        y = self.ssm(x)
        y = y * F.silu(res)
        return self.out_proj(y)

    def ssm(self, x):
        (b, l, d_in) = x.shape
        n = self.args.d_state

        A = -torch.exp(self.A_log.float())
        D = self.D.float()

        # 1. Build sinusoidal PE and project to (alpha, beta) of shape (b, l, d_in)
        pe = sinusoidal_pe(seq_len=l, dim=d_in, device=x.device, dtype=x.dtype)
        pe = pe.unsqueeze(0).expand(b, l, d_in)
        alpha, beta = self.pe_proj(pe).chunk(2, dim=-1)

        ### Uncomment this for ablation
        # # Fixed sinusoidal PE with no learnable projection (alpha = 1, beta = pe)
        # pe = sinusoidal_pe(seq_len=l, dim=d_in, device=x.device, dtype=x.dtype)
        # pe = pe.unsqueeze(0).expand(b, l, d_in)
        # x_for_dt = x + pe

        # 2. Modulate x for delta/projection computation: alpha * x + beta
        x_for_dt = alpha * x + beta

        x_dbl = self.x_proj(x_for_dt)  # (b, l, dt_rank + 2*n)
        (delta_in, B, C) = x_dbl.split(split_size=[self.args.dt_rank, n, n], dim=-1)
        delta = F.softplus(self.dt_proj(delta_in))  # (b, l, d_in)

        return self.selective_scan(x, delta, A, B, C, D)

    def selective_scan(self, u, delta, A, B, C, D):
        (b, l, d_in) = u.shape
        n = A.shape[1]

        deltaA = torch.exp(einsum(delta, A, 'b l d_in, d_in n -> b l d_in n'))
        deltaB_u = einsum(delta, B, u, 'b l d_in, b l n, b l d_in -> b l d_in n')

        x = torch.zeros((b, d_in, n), device=deltaA.device, dtype=deltaA.dtype)
        ys = []
        for i in range(l):
            x = deltaA[:, i] * x + deltaB_u[:, i]
            y = einsum(x, C[:, i, :], 'b d_in n, b n -> b d_in')
            ys.append(y)
        y = torch.stack(ys, dim=1)

        return y + u * D


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight