from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        pad: int = 1,
    ) -> None:
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, pad, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        super().__init__(*layers)


class CrossScaleFusion(nn.Module):

    def __init__(self, fuse_d: int, in_d: int, out_d: int, drop_rate: float = 0.0,
                 lambda_decayed: float = 1.0) -> None:
        super().__init__()
        self.drop_rate = drop_rate
        self.fuse_d = fuse_d
        self.in_d = in_d
        self.out_d = out_d


        self.lambda_decayed = float(lambda_decayed)
        self.conv_fuse = nn.Sequential(
            nn.Conv2d(fuse_d, fuse_d, kernel_size=1, stride=1),
            nn.BatchNorm2d(fuse_d),
            nn.ReLU(inplace=True),
            nn.Conv2d(fuse_d, fuse_d, kernel_size=3, stride=1, padding=1, groups=fuse_d),
            nn.BatchNorm2d(fuse_d),
            nn.ReLU(inplace=True),
            nn.Conv2d(fuse_d, out_d, kernel_size=1, stride=1),
            nn.BatchNorm2d(out_d),
        )
        self.conv_identity = nn.Conv2d(in_d, out_d, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, c_fuse: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        c_fuse = self.conv_fuse(c_fuse)
        c_out = self.relu(c_fuse + self.lambda_decayed * self.conv_identity(c))
        return c_out


class CrossScaleReinforcement(nn.Module):

    def __init__(
        self,
        in_d: Sequence[int],
        out_d: int = 256,
        drop_rate: float = 0.0,
        lambda_decayed: float = 1.0,
        ffm_class: type = CrossScaleFusion,
    ) -> None:
        super().__init__()


        if len(in_d) != 5:
            raise ValueError(
                f"CrossScaleReinforcement expects in_d of length 5 (one entry per scale); got {len(in_d)}"
            )
        self.in_d = list(in_d)
        self.mid_d = out_d // 2
        self.out_d = out_d


        self.conv_scales = nn.ModuleDict()
        for orig_scale in range(2, 6):
            for target_scale in range(2, 6):
                key = f"conv_scale{target_scale}_c{orig_scale}"
                self.conv_scales[key] = self._create_conv_block(
                    self.in_d[orig_scale - 1],
                    self.mid_d,
                    scale=target_scale,
                    orig_scale=orig_scale,
                )


        self.conv_aggregation_s2 = ffm_class(self.mid_d * 4, self.in_d[1], out_d, drop_rate, lambda_decayed)
        self.conv_aggregation_s3 = ffm_class(self.mid_d * 4, self.in_d[2], out_d, drop_rate, lambda_decayed)
        self.conv_aggregation_s4 = ffm_class(self.mid_d * 4, self.in_d[3], out_d, drop_rate, lambda_decayed)
        self.conv_aggregation_s5 = ffm_class(self.mid_d * 4, self.in_d[4], out_d, drop_rate, lambda_decayed)

    def _create_conv_block(
        self,
        in_channels: int,
        mid_channels: int,
        scale: int,
        orig_scale: int,
    ) -> nn.Module:
        layers: list[nn.Module] = []
        if scale > orig_scale:

            layers.append(
                nn.MaxPool2d(
                    kernel_size=2 ** (scale - orig_scale),
                    stride=2 ** (scale - orig_scale),
                )
            )
        if scale == orig_scale:
            layers.extend([
                nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
            ])
        else:

            layers.extend([
                nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    mid_channels,
                    mid_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    groups=mid_channels,
                ),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
            ])
        return nn.Sequential(*layers)

    def _process_scale(self, c: torch.Tensor, scale_idx: int) -> list[torch.Tensor]:
        outputs = []
        for target in range(2, 6):
            key = f"conv_scale{target}_c{scale_idx + 2}"
            out = self.conv_scales[key](c)
            if target < scale_idx + 2:

                up = 2 ** (scale_idx + 2 - target)
                out = F.interpolate(out, scale_factor=(up, up), mode="bilinear", align_corners=False)
            outputs.append(out)
        return outputs

    def forward(
        self,
        c2: torch.Tensor,
        c3: torch.Tensor,
        c4: torch.Tensor,
        c5: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c2_scales = self._process_scale(c2, 0)
        c3_scales = self._process_scale(c3, 1)
        c4_scales = self._process_scale(c4, 2)
        c5_scales = self._process_scale(c5, 3)

        s2 = self.conv_aggregation_s2(
            torch.cat([c2_scales[0], c3_scales[0], c4_scales[0], c5_scales[0]], dim=1), c2
        )
        s3 = self.conv_aggregation_s3(
            torch.cat([c2_scales[1], c3_scales[1], c4_scales[1], c5_scales[1]], dim=1), c3
        )
        s4 = self.conv_aggregation_s4(
            torch.cat([c2_scales[2], c3_scales[2], c4_scales[2], c5_scales[2]], dim=1), c4
        )
        s5 = self.conv_aggregation_s5(
            torch.cat([c2_scales[3], c3_scales[3], c4_scales[3], c5_scales[3]], dim=1), c5
        )

        return s2, s3, s4, s5


class ProgressiveRefinement(nn.Module):

    def __init__(
        self,
        channels_list: Sequence[int],
        num_stages: int = 1,
        output_stage: str = "full",
        nonlinear: bool = False,
        resize_mode: str = "nearest",
    ) -> None:
        super().__init__()
        if output_stage not in ("full", "p2_only"):
            raise ValueError(
                f"Unknown output_stage={output_stage!r}; expected 'full' or 'p2_only'"
            )
        if resize_mode not in ("nearest", "unified"):
            raise ValueError(
                f"Unknown resize_mode={resize_mode!r}; expected 'nearest' or 'unified'"
            )
        if output_stage == "p2_only" and num_stages < 1:
            raise ValueError("p2_only requires num_stages >= 1 (P3_td1 must exist)")
        self.num_stages = num_stages
        self.output_stage = output_stage
        self.resize_mode = resize_mode
        cl = list(channels_list)

        def conv(c_in, c_out):
            m = nn.Conv2d(c_in, c_out, 3, padding=1)
            if nonlinear:
                return nn.Sequential(m, nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))
            return m


        self.td_convs = nn.ModuleList([
            conv(cl[i + 1] + cl[i], cl[i])
            for i in range(len(cl) - 1)
        ])


        self.reuse_convs = nn.ModuleList([
            conv(cl[0] + cl[1], cl[1]),
            conv(cl[1] + cl[0] * 2, cl[0]),
        ])


        self.out_convs_2 = conv(cl[0] * 2 + cl[1], cl[0])
        if output_stage == "full":
            self.out_convs_3 = conv(cl[1] + cl[2], cl[1])
            self.out_convs_4 = conv(cl[0], cl[2])

    def _resize(self, x: torch.Tensor, size: torch.Size) -> torch.Tensor:
        if self.resize_mode == "unified":
            th, tw = int(size[0]), int(size[1])
            ih, iw = int(x.shape[-2]), int(x.shape[-1])
            if th <= ih and tw <= iw and ih % th == 0 and iw % tw == 0:
                return F.max_pool2d(x, kernel_size=(ih // th, iw // tw))
            return F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return F.interpolate(x, size=size, mode="nearest")

    def forward(
        self,
        backbone_features: Sequence[torch.Tensor],
    ) -> list[torch.Tensor]:
        P2_in, P3_in, P4_in, P5_in = backbone_features


        P5_td = P5_in
        P4_td = self.td_convs[2](torch.cat([self._resize(P5_td, P4_in.shape[-2:]), P4_in], dim=1))
        P3_td = self.td_convs[1](torch.cat([self._resize(P4_td, P3_in.shape[-2:]), P3_in], dim=1))
        P2_td = self.td_convs[0](torch.cat([self._resize(P3_td, P2_in.shape[-2:]), P2_in], dim=1))

        P2_refine = P2_td
        for _ in range(self.num_stages):
            P3_td1 = self.reuse_convs[0](
                torch.cat([self._resize(P2_refine, P3_in.shape[-2:]), P3_in], dim=1)
            )
            resize_ = self._resize(P3_td1, P2_in.shape[-2:])
            cat_feature = torch.cat([resize_, P2_td, P2_in], dim=1)
            P2_refine = self.reuse_convs[1](cat_feature)

        if self.output_stage == "p2_only":


            P2_out = self.out_convs_2(
                torch.cat([
                    self._resize(P3_td1, P2_in.shape[-2:]),
                    P2_refine,
                    P2_in,
                ], dim=1)
            )
            return [P2_out]

        P4_out = self.out_convs_4(self._resize(P2_refine, P4_in.shape[-2:]))
        P3_out = self.out_convs_3(
            torch.cat([self._resize(P4_out, P3_in.shape[-2:]), P3_in], dim=1)
        )
        P2_out = self.out_convs_2(
            torch.cat([self._resize(P3_out, P2_in.shape[-2:]), P2_refine, P2_in], dim=1)
        )

        return [P2_out, P3_out, P4_out]


class SPURCore(nn.Module):

    def __init__(
        self,
        n_classes: int = 6,
        in_channels: Sequence[int] = (256, 512, 1024, 1024),
        out_channels: int = 256,
        decoder_out_channels: int | None = None,
        lambda_decayed: float = 1.0,
        prn_output_stage: str = "full",
        prn_resize_mode: str = "nearest",
        prn_nonlinear: bool = False,
    ) -> None:

        if decoder_out_channels is not None:
            out_channels = decoder_out_channels
        super().__init__()
        self.in_channels = list(in_channels)
        self.out_channels = out_channels


        self.frm = CrossScaleReinforcement(
            in_d=[in_channels[0]] + list(in_channels),
            out_d=out_channels,
            lambda_decayed=lambda_decayed,
        )


        self.neck = ProgressiveRefinement(
            channels_list=[out_channels] * 4,
            num_stages=1,
            output_stage=prn_output_stage,
            resize_mode=prn_resize_mode,
            nonlinear=prn_nonlinear,
        )


        self.out_conv = ConvBNReLU(out_channels, n_classes, kernel_size=1, pad=0)

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(features) != 4:
            raise ValueError(f"Decoder expects 4 features; got {len(features)}")
        c2, c3, c4, c5 = features
        s2, s3, s4, s5 = self.frm(c2, c3, c4, c5)
        p2 = self.neck([s2, s3, s4, s5])[0]
        return self.out_conv(p2)


class SPURDecoder(nn.Module):

    def __init__(
        self,
        in_channels_list: List[int],
        embed_dim: int = 256,
        num_classes: int = 6,
        adapter_out_channels: tuple = (256, 512, 1024, 1024),
        decayed_lambda: float = 1.0,
        tap3_resize: str = "stride_conv",
        prn_output_stage: str = "full",
        prn_resize_mode: str = "nearest",
        prn_nonlinear: bool = False,
    ):
        super().__init__()
        assert len(in_channels_list) == 4, (
            f"SPURDecoder expects 4 taps; got {len(in_channels_list)}. "
            f"Set cfg.layers_to_extract = [5, 12, 18, 24] (1-indexed config lands on "
            f"0-indexed [4, 11, 17, 23])."
        )
        self.embed_dim = embed_dim

        assert all(c == in_channels_list[0] for c in in_channels_list), (
            f"All 4 taps must share in_channels; got {in_channels_list}"
        )


        self._adapter_proj = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels_list[0],
                out_channels=oc,
                kernel_size=1, stride=1, padding=0,
            )
            for oc in adapter_out_channels
        ])


        c3 = adapter_out_channels[3]
        if tap3_resize == "stride_conv":
            tap3_layer = nn.Conv2d(c3, c3, kernel_size=3, stride=2, padding=1)
        elif tap3_resize == "maxpool":
            tap3_layer = nn.MaxPool2d(kernel_size=2, stride=2)
        elif tap3_resize == "depthwise_k3_s2":
            tap3_layer = nn.Conv2d(c3, c3, kernel_size=3, stride=2, padding=1,
                                    groups=c3, bias=False)
        else:
            raise ValueError(
                f"Unknown tap3_resize={tap3_resize!r}; expected one of "
                f"['stride_conv', 'maxpool', 'depthwise_k3_s2']"
            )
        self._tap3_resize = tap3_resize
        self._adapter_resize = nn.ModuleList([
            nn.ConvTranspose2d(adapter_out_channels[0], adapter_out_channels[0],
                               kernel_size=4, stride=4, padding=0),
            nn.ConvTranspose2d(adapter_out_channels[1], adapter_out_channels[1],
                               kernel_size=2, stride=2, padding=0),
            nn.Identity(),
            tap3_layer,
        ])


        self._decoder = SPURCore(
            n_classes=num_classes,
            in_channels=adapter_out_channels,
            out_channels=embed_dim,
            lambda_decayed=decayed_lambda,
            prn_output_stage=prn_output_stage,
            prn_resize_mode=prn_resize_mode,
            prn_nonlinear=prn_nonlinear,
        )


        self._variant_out_conv = self._decoder.out_conv
        self.fused_dim = embed_dim

    def forward(self, features: List[torch.Tensor], img_size: Tuple[int, int],
                return_features: bool = False,
                return_p2: bool = False):
        assert len(features) == 4, f"Expected 4 features, got {len(features)}"


        c2 = self._adapter_resize[0](self._adapter_proj[0](features[0]))
        c3 = self._adapter_resize[1](self._adapter_proj[1](features[1]))
        c4 = self._adapter_proj[2](features[2])
        c4 = self._adapter_resize[2](c4)
        c5 = self._adapter_resize[3](self._adapter_proj[3](features[3]))


        s2, s3, s4, s5 = self._decoder.frm(c2, c3, c4, c5)
        p2 = self._decoder.neck([s2, s3, s4, s5])[0]
        logits_h4 = self._variant_out_conv(p2)


        logits = F.interpolate(
            logits_h4, size=img_size, mode="bilinear", align_corners=False
        )

        if return_p2:

            return logits, logits_h4, p2
        if return_features:

            return logits, logits_h4
        return logits
