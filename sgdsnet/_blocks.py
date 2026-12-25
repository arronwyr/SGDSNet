import torch
from torch import nn

class PlainResidualBlock(nn.Module):
    """ResNet的残差模块（数据大小不发生变化）"""
    def __init__(self, ch_num, act_type='relu'):
        super().__init__()
        block = [nn.Conv2d(ch_num, ch_num, kernel_size=3, padding=1),
                 nn.BatchNorm2d(ch_num),]
        if act_type == 'relu':
            self.act = nn.ReLU(inplace=True)
            block.append(nn.ReLU(inplace=True))
        elif act_type == 'prelu':
            self.act = nn.PReLU()
            block.append(nn.PReLU())
        else:
            assert act_type == 'prelu_n'
            self.act = nn.PReLU(ch_num)
            block.append(nn.PReLU(ch_num))
        block += [nn.Conv2d(ch_num, ch_num, kernel_size=3, padding=1),
                  nn.BatchNorm2d(ch_num)]
        self.block = nn.Sequential(*block)

    def forward(self, x):
        y = x+self.block(x)
        y = self.act(y)
        return y
