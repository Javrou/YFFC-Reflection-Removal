import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft


# =====================================================
# Fourier Unit
# =====================================================
class FourierUnit(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Conv2d(in_channels * 2, out_channels * 2, 1)
        self.bn = nn.Identity()
        self.act = nn.Identity()
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, x):
        dtype = x.dtype
        b, c, h, w = x.shape

        with torch.cuda.amp.autocast(enabled=False):
            x = x.float()

            # FFT
            ffted = torch.fft.rfft2(x, norm='ortho')

            ffted = torch.view_as_real(ffted)  # [B,C,H,W//2+1,2]

            B, C, H, W2, _ = ffted.shape

            ffted = ffted.permute(0,1,4,2,3).reshape(B, C*2, H, W2)

            # conv
            ffted = self.conv(ffted)
            ffted = self.bn(ffted)
            ffted = self.act(ffted)

            # reshape
            ffted = ffted.reshape(B, C, 2, H, W2).permute(0,1,3,4,2)

            ffted = torch.view_as_complex(ffted.contiguous())

            out = torch.fft.irfft2(ffted, s=(h, w), norm='ortho')

            out = out * self.gamma

        return out.to(dtype)


# =====================================================
# FFC
# =====================================================
class FFC(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 ratio_gin=0.5, ratio_gout=0.5, padding=1):
        super(FFC, self).__init__()

        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg

        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg

        self.convl2l = nn.Conv2d(in_cl, out_cl, kernel_size, padding=padding)
        self.convl2g = nn.Conv2d(in_cl, out_cg, kernel_size, padding=padding)
        self.convg2l = nn.Conv2d(in_cg, out_cl, kernel_size, padding=padding)

        self.convg2g = FourierUnit(in_cg, out_cg)

        self.in_cg = in_cg
        self.out_cg = out_cg

    def forward(self, x):
        x_l, x_g = x

        # local
        out_xl = self.convl2l(x_l) + self.convg2l(x_g)

        # global（频域）
        out_xg = self.convl2g(x_l) + self.convg2g(x_g)

        return out_xl, out_xg


# =====================================================
# FFC + BN + Activation
# =====================================================
class FFC_BN_ACT(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 ratio_gin=0.5, ratio_gout=0.5,
                 activation_layer=nn.GELU, padding=1):

        super().__init__()

        self.ffc = FFC(in_channels, out_channels, kernel_size,
                       ratio_gin, ratio_gout, padding)

        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg

        # 改：BN → GN
        self.bn_l = nn.GroupNorm(8, out_cl)
        self.bn_g = nn.GroupNorm(8, out_cg)

        self.act_l = activation_layer()
        self.act_g = activation_layer()

    def forward(self, x):
        x_l, x_g = self.ffc(x)

        x_l = self.act_l(self.bn_l(x_l))
        x_g = self.act_g(self.bn_g(x_g))

        return x_l, x_g