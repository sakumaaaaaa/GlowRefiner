"""
GlowRefiner: Glow-aware Refinement Network for Nighttime Image Dehazing
NTIRE 2026 Nighttime Image Dehazing Challenge - 5th Place (PSNR 26.018)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GlowRefiner(nn.Module):
    """
    Glow-aware Refinement Network for Nighttime Dehazing
    
    Key Innovations:
    1. Glow Detection Branch - Detects residual glow artifacts
    2. Adaptive Refinement - Learnable refinement strength
    3. Color Correction - Compensates nighttime color shift
    4. Detail Preservation - Maintains high-frequency textures
    
    Args:
        channels (int): Base channel number. Default: 64
    """
    def __init__(self, channels=64):
        super().__init__()
        
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2, True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(channels, channels*2, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(channels*2, channels*2, 3, padding=1),
            nn.LeakyReLU(0.2, True)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(channels*2, channels*4, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(channels*4, channels*4, 3, padding=1),
            nn.LeakyReLU(0.2, True)
        )
        
        # Innovation 1: Glow Detection Branch
        self.glow_det = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels*4, channels*2, 1),
            nn.ReLU(True),
            nn.Conv2d(channels*2, channels*4, 1),
            nn.Sigmoid()
        )
        self.glow_spatial = nn.Sequential(
            nn.Conv2d(channels*4, channels*2, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(channels*2, 1, 3, padding=1),
            nn.Sigmoid()
        )
        
        # Decoder with skip connections
        self.dec3 = nn.Sequential(
            nn.Conv2d(channels*4, channels*4, 3, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(channels*4, channels*2, 3, padding=1),
            nn.LeakyReLU(0.2, True)
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(channels*4, channels*2, 3, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(channels*2, channels, 3, padding=1),
            nn.LeakyReLU(0.2, True)
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(channels*2, channels, 3, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(channels, 3, 3, padding=1)
        )
        
        # Innovation 2: Adaptive Refinement
        self.detail_weight = nn.Parameter(torch.ones(1) * 0.5)
        
        # Innovation 3: Color Correction
        self.color_adjust = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(3, 16, 1),
            nn.ReLU(True),
            nn.Conv2d(16, 3, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # Innovation 4: Detail Preservation
        detail = x - F.avg_pool2d(F.pad(x, (3,3,3,3), mode='reflect'), 7, stride=1)
        
        # Color correction weight
        color_w = self.color_adjust(x)
        
        # Encode
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        
        # Glow-aware modulation
        glow_weight = self.glow_det(e3)
        e3 = e3 * (1 + 0.5 * glow_weight)
        
        # Decode with skip connections
        d3 = self.dec3(e3)
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        
        # Output with adaptive refinement
        out = x + d1 * torch.sigmoid(self.detail_weight)
        out = out * (1 + 0.1 * (color_w - 0.5))
        out = out + detail * 0.15
        
        return torch.clamp(out, 0, 1)


def build_glow_refiner(channels=64, pretrained=None):
    """Build GlowRefiner model with optional pretrained weights."""
    model = GlowRefiner(channels=channels)
    if pretrained is not None:
        state_dict = torch.load(pretrained, map_location='cpu')
        model.load_state_dict(state_dict)
    return model
