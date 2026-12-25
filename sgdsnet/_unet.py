import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    """Conv-ReLU-Conv-ReLU"""
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(ch_in, ch_out, 3, padding=1), nn.ReLU(inplace=True),
                                   nn.Conv2d(ch_out, ch_out, 3, padding=1), nn.ReLU(inplace=True))
    def forward(self, x):
        return self.block(x)

class EncoderBlock(nn.Module):
    """卷积 + 下采样"""
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.conv = ConvBlock(ch_in, ch_out)
        self.pool = nn.MaxPool2d(2)
    def forward(self, x):
        feature = self.conv(x)
        x = self.pool(feature)
        return feature, x

class DecoderBlock(nn.Module):
    """上采样 + 跳跃连接 + 卷积"""
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.up = nn.ConvTranspose2d(ch_in, ch_out, kernel_size=2, stride=2)
        self.conv = ConvBlock( ch_out * 2, ch_out)
    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, ch_in=3, ch_out=2, base_ch=32):
        super().__init__()
        # Encoder
        self.enc1 = EncoderBlock(ch_in, base_ch)
        self.enc2 = EncoderBlock(base_ch, base_ch*2)
        self.enc3 = EncoderBlock(base_ch*2, base_ch*4)
        self.enc4 = EncoderBlock(base_ch*4, base_ch*8)
        # Bottleneck
        self.bottleneck = ConvBlock(base_ch*8, base_ch*16)
        # Decoder
        self.dec4 = DecoderBlock(base_ch*16, base_ch*8)
        self.dec3 = DecoderBlock(base_ch*8, base_ch*4)
        self.dec2 = DecoderBlock(base_ch*4, base_ch*2)
        self.dec1 = DecoderBlock(base_ch*2, base_ch)
        # Segmentation head
        self.out = nn.Conv2d(base_ch, ch_out, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1, x = self.enc1(x)
        e2, x = self.enc2(x)
        e3, x = self.enc3(x)
        e4, x = self.enc4(x)
        # Bottleneck
        x = self.bottleneck(x)
        # Decoder + skip connections
        x = self.dec4(x, e4)
        x = self.dec3(x, e3)
        x = self.dec2(x, e2)
        x = self.dec1(x, e1)
        return self.out(x)