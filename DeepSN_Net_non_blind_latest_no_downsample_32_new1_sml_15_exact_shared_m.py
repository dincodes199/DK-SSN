# -*- coding: utf-8 -*-
"""
Created on Wed Oct 29 18:44:33 2025

@author: Student
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Oct 29 18:33:13 2025

@author: Student
"""

# utils/DeepSN_Net_non_blind_stable.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# -------------------------------------------------
# Helpers
# -------------------------------------------------
def _pick_gn_groups(C: int, cap: int = 32) -> int:
    """
    Pick a GroupNorm group count that divides C and is <= cap.
    Falls back to 1 if no common choice found.
    """
    for g in [cap, 16, 8, 4, 2, 1]:
        if C % g == 0 and g <= cap:
            return g
    return 1


# -------------------------------------------------
# Blocks
# -------------------------------------------------
class Channle_attention(nn.Module):
    def __init__(self, in_channel, r=3):
        super().__init__()
        mid = max(1, in_channel // r)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channel, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(mid, in_channel, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.ca(x)


class Matrix_P_update(nn.Module):
    def __init__(self, in_channel, *args, **kwargs):
        super().__init__()
    def forward(self, *args, **kwargs):
        # never used in non-blind mode
        return None


class Matrix_Q_update(nn.Module):
    def __init__(self, in_channel, *args, **kwargs):
        super().__init__()
    def forward(self, *args, **kwargs):
        return None


class Basic_block(nn.Module):
    """
    Spatial + Spectral (FFT) branch with channel attention.
    Uses GroupNorm (stable for small batches). Adds residual.
    """
    def __init__(self, in_channel, ratio_spatial, ratio_freq):
        super().__init__()
        self.ca = Channle_attention(in_channel)

        # Spatial branch
        s_out = max(1, int(in_channel * ratio_spatial))
        self.conv1 = nn.Conv2d(in_channel, s_out, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(s_out, in_channel, kernel_size=3, padding=1, bias=False)
        self.relu = nn.ReLU(inplace=False)

        # Spectral branch
        self.norm = nn.GroupNorm(num_groups=_pick_gn_groups(in_channel), num_channels=in_channel)
        self.tanh = nn.Tanh()
        # complex linear maps in frequency domain: (C -> C*ratio_freq -> C)
        rf = max(1, int(ratio_freq))
        self.w1 = nn.Parameter(torch.empty(2, in_channel, in_channel * rf))
        self.w2 = nn.Parameter(torch.empty(2, in_channel * rf, in_channel))
        nn.init.kaiming_uniform_(self.w1, a=5**0.5)
        nn.init.kaiming_uniform_(self.w2, a=5**0.5)

    def forward(self, x):
        B, C, H, W = x.shape
        # spatial branch
        y1 = self.ca(x)
        y1 = self.conv1(y1)
        y1 = self.relu(y1)
        y1 = self.conv2(y1)

        # robust scale for spectral gating (stop-grad + cap to prevent blowup)
        y1_max = y1.abs().mean(dim=1, keepdim=True)
        y1_max = y1_max.clamp(1.0, 3.0).detach()

        # spectral branch (complex ops)
        y2 = self.norm(x)
        y2 = torch.fft.rfft2(y2, norm="backward")          # (B,C,H,W//2+1) complex
        y2 = y2.permute(0, 2, 3, 1)                        # (B,H,Wf,C)

        W1 = torch.complex(self.w1[0], self.w1[1])         # (C, C*rf)
        W2 = torch.complex(self.w2[0], self.w2[1])         # (C*rf, C)

        y2 = torch.matmul(y2, W1)                          # (B,H,Wf,C*rf)
        y2 = torch.complex(self.relu(y2.real), self.relu(y2.imag))
        y2 = torch.matmul(y2, W2)                          # (B,H,Wf,C)
        y2 = y2.permute(0, 3, 1, 2)                        # (B,C,H,Wf)
        y2 = torch.fft.irfft2(y2,s=(H, W), norm="backward")         # back to real (B,C,H,W)

        # smooth limiter (bounded)
        y2 = y1_max * self.tanh(y2 / y1_max)

        return x + y1 + y2


class Residual11Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias=True, res_scale=1):

        super(Residual11Block, self).__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=(kernel_size//2), bias=bias)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=(kernel_size//2), bias=bias)
        self.act1 = nn.ReLU(inplace=True)

    def forward(self, x):
        input = x
        x = self.conv1(x)
        x = self.act1(x)
        x = self.conv2(x)
        res = x
        x = res + input
        return x     
    

class Derivate(nn.Module):
    def __init__(self, in_channel, coefficient=2):
        super(Derivate,self).__init__()
        kernel_size=3
        padding=1
        features=16
        self.conv_D=nn.Conv2d(in_channels=in_channel, out_channels=features, kernel_size=kernel_size, padding=padding, bias=False)
        nn.init.xavier_normal_(self.conv_D.weight)
        rb_num = 2
        #self.conv_D = nn.Parameter(init.xavier_normal_(torch.Tensor(32, 32, 3, 3)))
        modules_body = [Residual11Block(in_channels=features, out_channels=features, kernel_size=kernel_size, bias=True, res_scale=1) for _ in range(rb_num)]
        self.body = nn.Sequential(*modules_body)
        self.conv_G = nn.Conv2d(in_channels=features, out_channels=in_channel, kernel_size=kernel_size, padding=padding, bias=False)
        nn.init.xavier_normal_(self.conv_G.weight) 
        
    def forward(self,x):
        inp=x
        x=self.conv_D(x)
        x=self.body(x)
        x=self.conv_G(x)
        result=x
        x=result+inp
        return x



class Derivate_ff(nn.Module):
    def __init__(self, in_channel, coefficient=2):
        super().__init__()
        mid = max(1, int(in_channel * coefficient))
        self.dconv1 = nn.Conv2d(in_channel, mid, kernel_size=1, bias=True)
        self.dconv2 = nn.Conv2d(mid, in_channel, kernel_size=1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.dconv2(self.relu(self.dconv1(x)))


class Auxiliary_variable_module(nn.Module):
    def __init__(self, in_channel, ratio_spatial, ratio_freq, coefficient):
        super().__init__()
        self.basic_block = Basic_block(in_channel, ratio_spatial, ratio_freq)
        self.deri_1 = Derivate(in_channel, coefficient)
        self.deri_2 = Derivate(in_channel, coefficient)

    def forward(self, x, mid):
        x = self.basic_block(x)
        x = x + mid
        out = self.deri_1(x)   # "semismooth" surrogate
        x = self.deri_2(x)     # used downstream as sd before sigmoid
        return out, x


# -------------------------------------------------
# Image / Multiplier updates
# -------------------------------------------------
class Image_update(nn.Module):
    """
    Non-blind denoising update (P=Q=I conceptually).
    Stable data term scaling + bounded gate + positive step sizes.
    """
    def __init__(self, in_channel, ratio_spatial, ratio_freq, coefficient, repeat):
        super().__init__()
        self.repeat = repeat
        self.auxiliary_variable = Auxiliary_variable_module(in_channel, ratio_spatial, ratio_freq, coefficient)
        self.basic_block1 = Basic_block(in_channel, ratio_spatial, ratio_freq)
        self.basic_block2 = Basic_block(in_channel, ratio_spatial, ratio_freq)
        self.basic_block3 = Basic_block(in_channel, ratio_spatial, ratio_freq)
        self.basic_block4 = Basic_block(in_channel, ratio_spatial, ratio_freq)

        # log step sizes ? exp() to keep positive
        self.eta_raw = nn.Parameter(torch.full([self.repeat], -4.0))  # exp(-4)˜1.8e-2

        # damping for inv_var
        self.lambda0 = 1.0

    def forward(self, x, z, mid, P, Q, inv_var=None, nonblind=True):
        # inv_var: (B,1,1,1), if None treat as 1
        if inv_var is None:
            inv_var = torch.ones(x.size(0), 1, 1, 1, device=x.device, dtype=x.dtype)

        # gently damp inv_var to alpha?(0,1); handle any tiny/zero sigmas
        inv_var = inv_var.clamp_min(1e-6)
        alpha = inv_var / (inv_var + self.lambda0)  # (B,1,1,1)

        for i in range(self.repeat):
            au, sd = self.auxiliary_variable(x, mid)  # au: aux term, sd: pre-gate
            sd = torch.sigmoid(sd)                    # bound to (0,1)

            if nonblind:
                hx, hz = x, z
            else:
                Pt = torch.transpose(P, -1, -2)
                Qt = torch.transpose(Q, -1, -2)
                hx = torch.matmul(torch.matmul(P, x), Q)
                hx = torch.matmul(torch.matmul(Pt, hx), Qt)
                hz = torch.matmul(torch.matmul(Pt, z), Qt)

            # sigma-aware data term (stable)
            data_term = alpha * (hx - hz) if not nonblind else alpha * (x - z)

            f = self.basic_block1(x)
            f = f + mid + au
            f = self.basic_block2(f)
            f = data_term + f

            if nonblind:
                hf = f
            else:
                Pt = torch.transpose(P, -1, -2)
                Qt = torch.transpose(Q, -1, -2)
                hf = torch.matmul(torch.matmul(P, f), Q)
                hf = torch.matmul(torch.matmul(Pt, hf), Qt)

            f = self.basic_block3(f)
            f = f * (1.0 - sd)           # attenuation only
            f = self.basic_block4(f)

            v = hf + f
            step = torch.exp(self.eta_raw[i])  # positive scalar
            step = step.clamp(1e-4, 5e-2)      # keep steps in a safe window
            x = x - step * v

        return x


class Multiplier_update(nn.Module):
    def __init__(self, in_channel, ratio_spatial, ratio_freq, coefficient):
        super().__init__()
        self.basic_block = Basic_block(in_channel, ratio_spatial, ratio_freq)
        self.auxiliary_variable = Auxiliary_variable_module(in_channel, ratio_spatial, ratio_freq, coefficient)

    def forward(self, x, mid):
        au = self.auxiliary_variable(x, mid)[0]
        x = self.basic_block(x)
        return mid + x - au


# -------------------------------------------------
# Top-level non-blind network (40×40 everywhere)
# -------------------------------------------------
class newton(nn.Module):
    def __init__(self,
                 ratio_spatial=1,
                 ratio_freq=1,
                 depth=6,
                 repeat=1,
                 downsampling_ratio=4,
                 coefficient=4,
                 in_channel_origin=1,
                 const=1):
        super().__init__()
        self.ratio_spatial = ratio_spatial
        self.ratio_freq = ratio_freq
        self.depth = depth
        self.repeat = repeat
        self.downsampling_ratio = downsampling_ratio
        self.coefficient = coefficient
        self.nonblind_denoise = True
        self.in_channel_origin = in_channel_origin
        # Keep parameter budget similar to r=4: width = const * C * r * r
        self.in_channel = const * in_channel_origin * downsampling_ratio * downsampling_ratio  # C * 16 by default

       # ---- Gentle channel lift/squeeze @ 40×40 (no spatial shrink) ----
        # self.down_scale = nn.Sequential(
        #     nn.Conv2d(self.in_channel_origin, self.in_channel, kernel_size=1, bias=False),
        #     nn.GroupNorm(num_groups=_pick_gn_groups(self.in_channel), num_channels=self.in_channel),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(self.in_channel, self.in_channel, kernel_size=3, padding=1, bias=False),
        # )
        # self.up_scale = nn.Sequential(
        #     nn.Conv2d(self.in_channel, self.in_channel_origin, kernel_size=1, bias=False),
        #     nn.GroupNorm(num_groups=_pick_gn_groups(self.in_channel_origin), num_channels=self.in_channel_origin),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(self.in_channel_origin, self.in_channel_origin, kernel_size=3, padding=1, bias=False),
        # )
        self.down_scale = nn.Sequential(
            nn.Conv2d(self.in_channel_origin, self.in_channel, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.in_channel),                       # Better stability for deep stacks

            nn.Conv2d(self.in_channel, self.in_channel, kernel_size=3, padding=1, groups=self.in_channel, bias=False),
            #nn.BatchNorm2d(self.in_channel),
            #nn.Conv2d(self.in_channel, self.in_channel, kernel_size=1, bias=False),
            #nn.BatchNorm2d(self.in_channel),

        )

        self.up_scale = nn.Sequential(
            nn.Conv2d(self.in_channel, self.in_channel_origin, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.in_channel_origin),

            nn.Conv2d(self.in_channel_origin, self.in_channel_origin, kernel_size=3, padding=1, groups=self.in_channel_origin, bias=False),
            #nn.BatchNorm2d(self.in_channel_origin),
            #nn.Conv2d(self.in_channel_origin, self.in_channel_origin, kernel_size=1, bias=False),
            #nn.BatchNorm2d(self.in_channel_origin),
        )

        # init feature
        self.conv_init = nn.Conv2d(self.in_channel, self.in_channel, kernel_size=1, bias=False)

        # Unrolled stages
        self.image_update_list = nn.ModuleList(
            [Image_update(self.in_channel, self.ratio_spatial, self.ratio_freq, self.coefficient, self.repeat)
             for _ in range(self.depth)]
        )
        self.multiplier_update_list =Multiplier_update(self.in_channel, self.ratio_spatial, self.ratio_freq, self.coefficient)

        # kept for compatibility; unused in non-blind mode
        self.matrix_P_update_list = nn.ModuleList(
            [Matrix_P_update(self.in_channel) for _ in range(self.depth - 1)]
        )
        self.matrix_Q_update_list = nn.ModuleList(
            [Matrix_Q_update(self.in_channel) for _ in range(self.depth - 1)]
        )

    def initialization(self, z):
        x = z
        mid = self.conv_init(z) + z
        if self.nonblind_denoise:
            p = q = None
        else:
            p = torch.matmul(z, z.transpose(-2, -1))
            q = torch.matmul(z.transpose(-2, -1), z)
            p = self.equalization(p)
            q = self.equalization(q)
        return x, mid, p, q

    @staticmethod
    def equalization(x):
        h = x.shape[2]
        x = rearrange(x, 'b c h w -> b c (h w)')
        x = torch.nn.functional.normalize(x, dim=-1)
        x = rearrange(x, 'b c (h w) -> b c h w', h=h, w=h)
        return x

    def forward(self, z, sigma=None):
        # Channel-lifted feature space 
        dz = self.down_scale(z)
        x, mid, p, q = self.initialization(dz)

        # inv_var = 1/sigma^2 (broadcast)
        if sigma is None:
            inv_var = None
        else:
            if isinstance(sigma, (float, int)):
                sigma = torch.tensor(sigma, dtype=dz.dtype, device=dz.device).view(1, 1, 1, 1)
            elif isinstance(sigma, torch.Tensor):
                sigma = sigma.to(dz.dtype).to(dz.device)
                if sigma.dim() == 0:
                    sigma = sigma.view(1, 1, 1, 1)
                elif sigma.dim() == 1:
                    sigma = sigma[:, None, None, None]
                elif sigma.dim() == 2:
                    sigma = sigma[:, :, None, None]
            #sigma = sigma.clamp_min(1e-3)  # avoid huge inv_var
            inv_var = 1.0 / (sigma ** 2)

        # Unrolled iterations
        for i in range(self.depth - 1):
            x = self.image_update_list[i](
                x, dz, mid, p, q, inv_var=inv_var, nonblind=self.nonblind_denoise
            )
            if not self.nonblind_denoise:
                p = self.matrix_P_update_list[i](x, dz, q)
                q = self.matrix_Q_update_list[i](x, dz, p)
            mid = self.multiplier_update_list(x, mid)

        x = self.image_update_list[self.depth - 1](
            x, dz, mid, p, q, inv_var=inv_var, nonblind=self.nonblind_denoise
        )

        # Back to image space + skip conn (still 40×40)
        x = self.up_scale(x) + z
        return x


# -------------------------------------------------
# Quick smoke test
# -------------------------------------------------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = newton(depth=8).to(device)
    x = torch.rand(4, 1, 40, 40, device=device)                  # 40x40 as requested
    sigma = torch.full((4, 1, 1, 1), 25.0 / 255.0, device=device)  # fixed sigma
    with torch.no_grad():
        y = model(x, sigma)
    print(y.shape, y.min().item(), y.max().item())
