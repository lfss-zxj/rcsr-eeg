# -*- coding: utf-8 -*-
"""
EEGNetV4: the EEG decoder used throughout the RCSR experiments.

A temporal -> spatial -> separable-convolution EEGNet with batch-norm,
ELU, two average-pooling stages and a final linear classifier. The classifier
input size is inferred from a dummy forward pass so the model is robust to
different ``samples`` lengths.
"""

from __future__ import annotations

import torch
from torch import nn


class EEGNetV4(nn.Module):
    def __init__(
        self,
        chans: int = 44,
        samples: int = 1000,
        nb_classes: int = 4,
        dropout_rate: float = 0.5,
        kern_length: int = 64,
        F1: int = 8,
        D: int = 2,
        F2: int = None,
        norm_rate: float = 0.25,
        pool1: int = 4,
        pool2: int = 8,
        sep_kern: int = 16,
        use_spatial_dropout: bool = False,
    ):
        super().__init__()
        if F2 is None:
            F2 = F1 * D
        self.chans = chans
        self.samples = samples
        self.nb_classes = nb_classes
        self.F1, self.D, self.F2 = F1, D, F2
        self.norm_rate = norm_rate

        Drop = nn.Dropout2d if use_spatial_dropout else nn.Dropout
        self.drop_cls = Drop

        self.conv_temporal = nn.Conv2d(
            in_channels=1,
            out_channels=F1,
            kernel_size=(1, kern_length),
            padding=(0, kern_length // 2),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(F1, affine=True)

        self.conv_spatial_depthwise = nn.Conv2d(
            in_channels=F1,
            out_channels=F1 * D,
            kernel_size=(chans, 1),
            groups=F1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(F1 * D, affine=True)
        self.elu = nn.ELU(inplace=True)
        self.avgpool1 = nn.AvgPool2d(kernel_size=(1, pool1))
        self.drop1 = Drop(dropout_rate)

        in_ch2 = F1 * D
        self.sep_depthwise = nn.Conv2d(
            in_channels=in_ch2,
            out_channels=in_ch2,
            kernel_size=(1, sep_kern),
            padding=(0, sep_kern // 2),
            groups=in_ch2,
            bias=False,
        )
        self.sep_pointwise = nn.Conv2d(
            in_channels=in_ch2,
            out_channels=F2,
            kernel_size=(1, 1),
            bias=False,
        )
        self.bn3 = nn.BatchNorm2d(F2, affine=True)
        self.avgpool2 = nn.AvgPool2d(kernel_size=(1, pool2))
        self.drop2 = Drop(dropout_rate)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, chans, samples)
            feat = self._forward_features(dummy)
            flat_dim = feat.shape[1]
        self.classifier = nn.Linear(flat_dim, nb_classes, bias=True)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, C, T]
        x = self.conv_temporal(x)
        if x.shape[-1] > self.samples:
            x = x[..., : self.samples]
        x = self.bn1(x)

        x = self.conv_spatial_depthwise(x)  # -> [B, F1*D, 1, T]
        x = self.bn2(x)
        x = self.elu(x)
        x = self.avgpool1(x)
        x = self.drop1(x)

        x = self.sep_depthwise(x)
        x = self.sep_pointwise(x)
        x = self.bn3(x)
        x = self.elu(x)
        x = self.avgpool2(x)
        x = self.drop2(x)

        x = torch.flatten(x, start_dim=1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self._forward_features(x)
        logits = self.classifier(feat)
        return logits

    @torch.no_grad()
    def apply_max_norm(self):
        w = self.conv_spatial_depthwise.weight.data
        self.conv_spatial_depthwise.weight.data = torch.renorm(w, p=2, dim=0, maxnorm=1.0)
        w = self.classifier.weight.data
        self.classifier.weight.data = torch.renorm(w, p=2, dim=0, maxnorm=self.norm_rate)
