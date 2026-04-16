"""
Temporal Convolutional Network (TCN) for binary trade signal classification.

Architecture: stack of dilated causal residual blocks → global average pool → linear head.

Dilations double each layer (1, 2, 4, 8, 16, ...) so the receptive field grows
exponentially. With kernel_size=3 and 5 layers the receptive field is 63 bars,
covering a 60-bar input sequence completely.

Usage:
    from models.tcn import TCN
    model = TCN(in_channels=17)          # sensible defaults
    logits = model(x)                    # x: (batch, seq_len, features)
    proba  = torch.sigmoid(logits)
"""

import torch
import torch.nn as nn


# ── Residual block ─────────────────────────────────────────────────────────────

class _ResidualBlock(nn.Module):
    """
    One TCN residual block: two dilated causal convolutions + skip connection.

    Causal padding ensures the model never sees future timesteps.
    Dilation controls the effective receptive field per block.
    """

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel_size - 1) * dilation  # left-only padding for causality

        self.conv1 = nn.Conv1d(channels, channels, kernel_size,
                               dilation=dilation, padding=pad)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size,
                               dilation=dilation, padding=pad)
        self.norm1  = nn.LayerNorm(channels)
        self.norm2  = nn.LayerNorm(channels)
        self.drop   = nn.Dropout(dropout)
        self.act    = nn.GELU()
        self._pad   = pad

    def _chomp(self, x: torch.Tensor) -> torch.Tensor:
        # Remove the right-side padding added for causality
        return x[:, :, :-self._pad] if self._pad > 0 else x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, seq_len)
        out = self._chomp(self.conv1(x))
        out = self.norm1(out.transpose(1, 2)).transpose(1, 2)
        out = self.act(out)
        out = self.drop(out)

        out = self._chomp(self.conv2(out))
        out = self.norm2(out.transpose(1, 2)).transpose(1, 2)
        out = self.act(out)
        out = self.drop(out)

        return out + x   # residual connection (channels match throughout)


# ── TCN ────────────────────────────────────────────────────────────────────────

class TCN(nn.Module):
    """
    TCN binary classifier.

    Parameters
    ----------
    in_channels : int
        Number of input features per timestep (= len(FEATURE_COLS_ALL), typically 17).
    seq_len : int
        Input sequence length in bars. Used only to verify receptive field coverage.
    num_channels : int
        Number of convolutional channels used throughout the network.
    num_layers : int
        Number of residual blocks. Dilations are 1, 2, 4, ..., 2^(num_layers-1).
        With kernel_size=3 and num_layers=5 the receptive field is 63 bars.
    kernel_size : int
        Convolutional kernel size. Keep small (2–3) for 1-min financial data.
    dropout : float
        Dropout rate applied inside each residual block.
    """

    def __init__(
        self,
        in_channels:  int   = 17,
        seq_len:      int   = 60,
        num_channels: int   = 64,
        num_layers:   int   = 5,
        kernel_size:  int   = 3,
        dropout:      float = 0.2,
    ):
        super().__init__()

        # Receptive field sanity check
        rf = 1 + 2 * (kernel_size - 1) * sum(2**i for i in range(num_layers))
        if rf < seq_len:
            raise ValueError(
                f"TCN receptive field ({rf}) is smaller than seq_len ({seq_len}). "
                f"Increase num_layers or kernel_size."
            )

        # Project input features → channel dim
        self.input_proj = nn.Linear(in_channels, num_channels)

        # Residual blocks with exponentially increasing dilation
        self.blocks = nn.ModuleList([
            _ResidualBlock(num_channels, kernel_size, dilation=2**i, dropout=dropout)
            for i in range(num_layers)
        ])

        # Global average pool over time → single vector per sequence
        self.head = nn.Linear(num_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, seq_len, in_channels)

        Returns
        -------
        logits : (batch,)  — pass through sigmoid for probability
        """
        # Project features, then transpose to (batch, channels, seq_len) for Conv1d
        out = self.input_proj(x)          # (B, T, C)
        out = out.transpose(1, 2)         # (B, C, T)

        for block in self.blocks:
            out = block(out)              # (B, C, T)

        out = out.mean(dim=2)             # (B, C) — global average pool over time
        return self.head(out).squeeze(1)  # (B,)
