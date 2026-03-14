import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
# from mamba_ssm import Mamba

# -------------------- Residual Block --------------------
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return F.relu(self.residual(x) + self.shortcut(x))

# -------------------- Squeeze-and-Excitation --------------------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w
        
# --------------------Mamba2DLayer--------------------

class Mamba2DBlock(nn.Module):
    def __init__(self, dim, kernel_size=3):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj_in = nn.Conv2d(dim, dim * 2, kernel_size=1)

        # Depthwise conv (mimics spatial state mixing)
        self.ssm_conv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size//2, groups=dim)

        # Gating mechanism
        self.gate = nn.Conv2d(dim, dim, kernel_size=1)

        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x):
        b, c, h, w = x.size()
        
        # [B, C, H, W] → [B, H*W, C] for LayerNorm
        x_ln = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        x_proj = self.proj_in(x_ln)
        u, v = x_proj.chunk(2, dim=1)

        # Spatially mix features with depthwise convolution
        v = self.ssm_conv(v)

        # Gating
        out = u * torch.sigmoid(self.gate(v))

        # Final projection
        return self.proj_out(out)


# -------------------- SegMamba2D Encoder --------------------
class ReSEVM(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        self.stage1 = nn.Sequential(
            ResidualBlock(in_channels, 64), 
            SEBlock(64), 
            Mamba2DBlock(64)
        )
        self.stage2 = nn.Sequential(
            nn.MaxPool2d(2), 
            ResidualBlock(64, 128), 
            SEBlock(128), 
            Mamba2DBlock(128)
        )
        self.stage3 = nn.Sequential(
            nn.MaxPool2d(2), 
            ResidualBlock(128, 256), 
            SEBlock(256), 
            Mamba2DBlock(256)
        )
        self.stage4 = nn.Sequential(
            nn.MaxPool2d(2), 
            ResidualBlock(256, 512), 
            SEBlock(512), 
            Mamba2DBlock(512)
        )

    def forward(self, x):
        f1 = self.stage1(x)  # 64
        f2 = self.stage2(f1) # 128
        f3 = self.stage3(f2) # 256
        f4 = self.stage4(f3) # 512
        return [f1, f2, f3, f4]


# -------------------- EfficientNet Encoder --------------------
class EfficientNetB4Encoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.model = timm.create_model('efficientnet_b4', pretrained=pretrained, features_only=True)

    def forward(self, x):
        return self.model(x)

# -------------------- Transformer --------------------
class DepthwiseConvTransformer(nn.Module):
    def __init__(self, in_ch, out_ch, expansion=4):
        super().__init__()
        hidden = in_ch * expansion
        self.proj1 = nn.Conv2d(in_ch, hidden, 1)
        self.dw    = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.bn    = nn.BatchNorm2d(hidden)
        self.act   = nn.GELU()
        self.proj2 = nn.Conv2d(hidden, out_ch, 1)

    def forward(self, x):
        x = self.proj1(x)
        x = self.dw(x)
        x = self.bn(x)
        x = self.act(x)
        return self.proj2(x)

# -------------------- Channel-Spatial Fusion --------------------
class ChannelSpatialFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.spatial = nn.Conv2d(channels, 1, 1)
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        x = x1 + x2
        sa = torch.sigmoid(self.spatial(x))
        ca = self.channel(x)
        return x * sa * ca

# -------------------- Gated Skip --------------------
class GatedSkip(nn.Module):
    def __init__(self, skip_ch, dec_ch):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(skip_ch, skip_ch, 1), nn.Sigmoid())
        self.project = nn.Conv2d(skip_ch, dec_ch, 1) if skip_ch != dec_ch else nn.Identity()

    def forward(self, skip, x):
        g = self.gate(skip)
        s = skip * g
        return self.project(s)

# -------------------- Decoder Block --------------------
class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.has_skip = skip_ch > 0
        if self.has_skip:
            self.gated = GatedSkip(skip_ch, in_ch)
        # conv input channels = in_ch (from up) + in_ch (projected skip)
        conv_in = in_ch * (2 if self.has_skip else 1)
        self.conv = nn.Sequential(
            nn.Conv2d(conv_in, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            SEBlock(out_ch)
        )

    def forward(self, x, skip=None):
        x = self.up(x)
        if self.has_skip and skip is not None:
            skip = F.interpolate(skip, size=x.shape[2:], mode='bilinear', align_corners=False)
            s = self.gated(skip, x)
            x = torch.cat([x, s], dim=1)
        return self.conv(x)

# -------------------- --------------------
class BiEncoder_ResMambaUnet(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, pretrained=True):
        super().__init__()
        self.enc1 = EfficientNetB4Encoder(pretrained=pretrained)
        self.enc2 = ReSEVM(in_channels)
        self.trans = DepthwiseConvTransformer(448, 512)
        self.fuse  = ChannelSpatialFusion(512)
        self.dec4  = DecoderBlock(512, 160, 256)
        self.dec3  = DecoderBlock(256, 56, 128)
        self.dec2  = DecoderBlock(128, 32, 64)
        self.dec1  = DecoderBlock(64, 0, 32)
        self.final = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        f1_1, f2_1, f3_1, f4_1, f5_1 = self.enc1(x)
        f1_2, f2_2, f3_2, f4_2        = self.enc2(x)
        t = self.trans(f5_1)
        t = F.interpolate(t, size=f4_2.shape[2:], mode='bilinear', align_corners=False)
        f = self.fuse(t, f4_2)
        d4 = self.dec4(f,  f4_1)
        d3 = self.dec3(d4, f3_1)
        d2 = self.dec2(d3, f2_1)
        d1 = self.dec1(d2, None)
        return self.final(d1)

# ---- sanity check ----
if __name__ == '__main__':
    m = BiEncoder_ResMambaUnet(in_channels=3, num_classes=1, pretrained=False)
    x = torch.randn(2,3,256,256)
    y = m(x)
    print('Output:', y.shape)  # expect [2,1,256,256]
