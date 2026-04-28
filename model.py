from typing import List, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConvBlock(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, act_fn: str = "gelu"):
        super().__init__()
        self.act_fn = nn.GELU()
        self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size=(3, 3), padding=(1, 1))
        self.conv2 = nn.Conv2d(out_dim, out_dim, kernel_size=(3, 3), padding=(1, 1))
        if in_dim != out_dim:
            self.shortcut = nn.Conv2d(in_dim, out_dim, kernel_size=(1, 1))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor):
        h = self.conv1(self.act_fn(x))
        h = self.conv2(self.act_fn(h))
        return h + self.shortcut(x)


class EncoderBlock(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, act_fn: str = "gelu"):
        super().__init__()
        self.res = ResidualConvBlock(in_dim, out_dim, act_fn=act_fn)

    def forward(self, x: torch.Tensor):
        return self.res(x)


class DecoderBlock(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, act_fn: str = "gelu"):
        super().__init__()
        self.res = ResidualConvBlock(in_dim + out_dim, out_dim, act_fn=act_fn)

    def forward(self, x: torch.Tensor):
        return self.res(x)


class BottleneckBlock(nn.Module):

    def __init__(self, n_channels: int, act_fn: str = "gelu"):
        super().__init__()
        self.res1 = ResidualConvBlock(n_channels, n_channels, act_fn=act_fn)
        self.res2 = ResidualConvBlock(n_channels, n_channels, act_fn=act_fn)

    def forward(self, x: torch.Tensor):
        x = self.res1(x)
        x = self.res2(x)
        return x


class Upsample(nn.Module):

    def __init__(self, n_channels: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(n_channels, n_channels, (4, 4), (2, 2), (1, 1))

    def forward(self, x: torch.Tensor):
        return self.conv(x)


class Downsample(nn.Module):

    def __init__(self, n_channels):
        super().__init__()
        self.conv = nn.Conv2d(n_channels, n_channels, (3, 3), (2, 2), (1, 1))

    def forward(self, x: torch.Tensor):
        return self.conv(x)


class Unet2D(nn.Module):

    def __init__(
        self,
        final_insize: int,
        final_out_dim: int,
        hidden_channels: int,
        act_fn: str = 'gelu',
        ch_mults: Union[Tuple[int, ...], List[int]] = (1, 2, 2, 4),
        n_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.final_insize = final_insize
        self.final_out_dim = final_out_dim
        self.hidden_channels = hidden_channels
        self.act_fn = nn.GELU()

        n_resolutions = len(ch_mults)
        n_channels = hidden_channels
        self.input_proj = nn.Conv2d(self.final_insize, n_channels, kernel_size=(3, 3), padding=(1, 1))

        down = []
        out_dim = in_dim = n_channels
        for i in range(n_resolutions):
            out_dim = in_dim * ch_mults[i]
            for _ in range(n_blocks):
                down.append(EncoderBlock(in_dim, out_dim, act_fn=act_fn))
                in_dim = out_dim
            if i < n_resolutions - 1:
                down.append(Downsample(in_dim))
        self.down = nn.ModuleList(down)

        self.middle = BottleneckBlock(out_dim, act_fn=act_fn)

        up = []
        in_dim = out_dim
        for i in reversed(range(n_resolutions)):
            out_dim = in_dim
            for _ in range(n_blocks):
                up.append(DecoderBlock(in_dim, out_dim, act_fn=act_fn))
            out_dim = in_dim // ch_mults[i]
            up.append(DecoderBlock(in_dim, out_dim, act_fn=act_fn))
            in_dim = out_dim
            if i > 0:
                up.append(Upsample(in_dim))
        self.up = nn.ModuleList(up)

        self.final = nn.Conv2d(in_dim, self.final_out_dim, kernel_size=(3, 3), padding=(1, 1))

    def forward(self, x: torch.Tensor):
        assert x.dim() == 5
        x = x.reshape(x.size(0), -1, *x.shape[3:])
        x = self.input_proj(x)

        h = [x]
        for m in self.down:
            x = m(x)
            h.append(x)

        x = self.middle(x)

        for m in self.up:
            if isinstance(m, Upsample):
                x = m(x)
            else:
                s = h.pop()
                x = torch.cat((x, s), dim=1)
                x = m(x)

        x = self.final(self.act_fn(x))
        return x
