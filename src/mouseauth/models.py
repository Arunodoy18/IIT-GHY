"""sLSTM, MixConv and the fused sLSTM-MixConv feature extractor (paper Sections 4.1-4.2)."""
from __future__ import annotations

import torch
from torch import nn


class SwitchingLSTM(nn.Module):
    """LSTM with the paper's switching gate (Eqs. 9-10):

        s_t  = sigmoid(W_s [h_{t-1}, x_t] + b_s)
        hs_t = (1 - s_t) * x_t + s_t * h_t

    Gap 2: x_t (in_dim) and h_t (hidden) differ in size, so x_t is linearly projected
    to `hidden` on the shortcut path. Gap 2b: the paper does not say whether the
    recurrence carries h_t or hs_t; we keep the standard LSTM recurrence on h_t and
    apply the switch at the output, which also lets nn.LSTM run as one fused kernel.
    With use_switch=False this is a plain LSTM (the paper's LSTM baseline).

    Fix B (input_embed=True): instead of projecting x_t on the shortcut, embed the input
    once, e_t = W_e x_t + b_e (in_dim -> hidden), and run the whole cell on e_t. Then x_t
    and h_t have the same size and Eq. 10 holds exactly with an identity shortcut:
        hs_t = (1 - s_t) * e_t + s_t * h_t
    """

    def __init__(self, in_dim: int, hidden: int = 128, use_switch: bool = True, input_path: bool = True,
                 input_embed: bool = False):
        super().__init__()
        self.use_switch = use_switch
        self.input_path = input_path
        self.embed_in = nn.Linear(in_dim, hidden) if input_embed else None
        if input_embed:
            in_dim = hidden
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
        if use_switch:
            self.switch = nn.Linear(hidden + in_dim, hidden)
            if input_path:
                self.skip = nn.Identity() if in_dim == hidden else nn.Linear(in_dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, F) -> (B, T, H)
        if self.embed_in is not None:
            x = self.embed_in(x)
        h, _ = self.lstm(x)
        if not self.use_switch:
            return h
        h_prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
        s = torch.sigmoid(self.switch(torch.cat([h_prev, x], dim=-1)))
        if not self.input_path:       # diagnostic: gate only, no (1 - s) * x_t shortcut
            return s * h
        return (1 - s) * self.skip(x) + s * h


class MixConv1d(nn.Module):
    """Mixed depthwise convolution (Tan & Le, 2019) over the time axis.

    A pointwise conv lifts the input to `channels`, which are split into equal groups,
    each convolved depthwise with a different kernel size, then concatenated.
    """

    def __init__(self, in_dim: int, channels: int = 32, kernel_sizes=(3, 5, 7, 9)):
        super().__init__()
        if channels % len(kernel_sizes):
            raise ValueError("channels must be divisible by the number of kernel sizes")
        g = channels // len(kernel_sizes)
        self.pointwise = nn.Conv1d(in_dim, channels, kernel_size=1)
        self.splits = [g] * len(kernel_sizes)
        self.branches = nn.ModuleList(
            nn.Conv1d(g, g, kernel_size=k, padding=k // 2, groups=g) for k in kernel_sizes
        )
        self.norm = nn.BatchNorm1d(channels)
        self.act = nn.LeakyReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, F) -> (B, C, T)
        z = self.pointwise(x.transpose(1, 2))
        parts = torch.split(z, self.splits, dim=1)
        z = torch.cat([conv(p) for conv, p in zip(self.branches, parts)], dim=1)
        return self.act(self.norm(z))


class FeatureExtractor(nn.Module):
    """sLSTM branch + MixConv branch -> concat -> Linear -> embedding (Fig. 4).

    Gap 3: the paper gives no training objective. We train with a user-classification
    head (cross-entropy) and drop the head afterwards; `embed()` returns the features
    that go to the per-user iForest.

    Ablations / baselines via flags:
        full        use_rnn=True,  use_switch=True,  use_mixconv=True
        no_mixconv  use_rnn=True,  use_switch=True,  use_mixconv=False
        no_slstm    use_rnn=False,                   use_mixconv=True
        lstm        use_rnn=True,  use_switch=False, use_mixconv=False
    """

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        hidden: int = 128,
        conv_channels: int = 32,
        embed_dim: int = 128,
        use_rnn: bool = True,
        use_switch: bool = True,
        use_mixconv: bool = True,
        input_path: bool = True,
        input_embed: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not (use_rnn or use_mixconv):
            raise ValueError("need at least one branch")
        self.rnn = SwitchingLSTM(in_dim, hidden, use_switch, input_path, input_embed) if use_rnn else None
        self.mix = MixConv1d(in_dim, conv_channels) if use_mixconv else None
        fused = (hidden if use_rnn else 0) + (conv_channels if use_mixconv else 0)
        self.fuse = nn.Sequential(nn.Linear(fused, embed_dim), nn.LeakyReLU())
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()   # training only; embed() is unaffected
        self.head = nn.Linear(embed_dim, n_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.rnn is not None:
            parts.append(self.rnn(x).mean(dim=1))   # temporal mean pooling
        if self.mix is not None:
            parts.append(self.mix(x).mean(dim=2))   # global average pooling
        return self.fuse(torch.cat(parts, dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.embed(x)))


VARIANTS = {
    "full": dict(use_rnn=True, use_switch=True, use_mixconv=True),
    "no_mixconv": dict(use_rnn=True, use_switch=True, use_mixconv=False),
    "no_slstm": dict(use_rnn=False, use_switch=False, use_mixconv=True),
    "lstm": dict(use_rnn=True, use_switch=False, use_mixconv=False),
    # diagnostic: full model without the (1 - s) * x_t shortcut
    "full_noskip": dict(use_rnn=True, use_switch=True, use_mixconv=True, input_path=False),
    # Fix B: embed the input to `hidden` before the sLSTM so Eq. 10 holds exactly
    "full_embed": dict(use_rnn=True, use_switch=True, use_mixconv=True, input_embed=True),
}


def count_params(model: nn.Module, exclude_head: bool = False) -> int:
    return sum(
        p.numel() for n, p in model.named_parameters() if not (exclude_head and n.startswith("head."))
    )
