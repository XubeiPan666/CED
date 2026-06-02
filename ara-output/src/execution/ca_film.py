"""
Constraint-Aware FiLM (CA-FiLM) Modulation for LC-CA-DP
Extends standard FiLM to inject constraint and language features at multiple scales.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class CAFiLMLayer(nn.Module):
    """
    Single CA-FiLM layer that modulates features with conditioning.
    """

    def __init__(
        self,
        cond_dim: int,
        feature_dim: int,
        use_scale: bool = True,
        use_bias: bool = True,
    ):
        """
        Args:
            cond_dim: Conditioning dimension
            feature_dim: Feature dimension to modulate
            use_scale: Whether to use scale modulation
            use_bias: Whether to use bias modulation
        """
        super().__init__()

        self.use_scale = use_scale
        self.use_bias = use_bias

        # Projection from conditioning to scale/bias
        output_dim = 0
        if use_scale:
            output_dim += feature_dim
        if use_bias:
            output_dim += feature_dim

        self.proj = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, output_dim),
        )

        # Initialize to identity transformation
        if use_scale:
            nn.init.zeros_(self.proj[-1].weight[:feature_dim])
            nn.init.ones_(self.proj[-1].bias[:feature_dim])
        if use_bias:
            nn.init.zeros_(self.proj[-1].weight[feature_dim:])
            nn.init.zeros_(self.proj[-1].bias[feature_dim:])

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Features to modulate, shape (B, C, T) or (B, C)
            cond: Conditioning signal, shape (B, cond_dim)
        Returns:
            Modulated features, same shape as x
        """
        # Project conditioning
        params = self.proj(cond)  # (B, 2*C) or (B, C)

        # Split into scale and bias
        if self.use_scale and self.use_bias:
            scale, bias = params.chunk(2, dim=-1)
        elif self.use_scale:
            scale = params
            bias = 0
        else:
            scale = 1
            bias = params

        # Reshape for broadcasting
        if x.dim() == 3:
            # (B, C, T) -> need (B, C, 1)
            if self.use_scale:
                scale = scale.unsqueeze(-1)
            if self.use_bias:
                bias = bias.unsqueeze(-1)

        # Apply modulation
        if self.use_scale:
            x = scale * x
        if self.use_bias:
            x = x + bias

        return x


class MultiScaleCAFiLM(nn.Module):
    """
    Multi-scale CA-FiLM that injects conditioning at different UNet scales.

    This module maintains separate FiLM layers for each scale of the UNet
    (down blocks, mid block, up blocks).
    """

    def __init__(
        self,
        cond_dim: int,
        feature_dims: Dict[str, List[int]],
        use_scale: bool = True,
        use_bias: bool = True,
    ):
        """
        Args:
            cond_dim: Conditioning dimension (from feature fusion)
            feature_dims: Dictionary mapping scale names to feature dimensions
                Example: {
                    'down': [256, 512, 1024],
                    'mid': [1024],
                    'up': [512, 256],
                }
            use_scale: Whether to use scale modulation
            use_bias: Whether to use bias modulation
        """
        super().__init__()

        self.film_layers = nn.ModuleDict()

        for scale_name, dims in feature_dims.items():
            for i, dim in enumerate(dims):
                layer_name = f"{scale_name}_{i}"
                self.film_layers[layer_name] = CAFiLMLayer(
                    cond_dim=cond_dim,
                    feature_dim=dim,
                    use_scale=use_scale,
                    use_bias=use_bias,
                )

    def forward(
        self,
        features: Dict[str, List[torch.Tensor]],
        cond: torch.Tensor,
    ) -> Dict[str, List[torch.Tensor]]:
        """
        Args:
            features: Dictionary mapping scale names to lists of feature tensors
                Each feature tensor has shape (B, C, T)
            cond: Conditioning signal, shape (B, cond_dim)
        Returns:
            Modulated features, same structure as input
        """
        modulated = {}

        for scale_name, feat_list in features.items():
            modulated[scale_name] = []
            for i, feat in enumerate(feat_list):
                layer_name = f"{scale_name}_{i}"
                if layer_name in self.film_layers:
                    modulated_feat = self.film_layers[layer_name](feat, cond)
                    modulated[scale_name].append(modulated_feat)
                else:
                    modulated[scale_name].append(feat)

        return modulated


class CAConditionalResidualBlock1D(nn.Module):
    """
    Extended ConditionalResidualBlock1D with CA-FiLM support.

    This replaces the standard FiLM conditioning with CA-FiLM
    that can use constraint and language features.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        kernel_size: int = 3,
        n_groups: int = 8,
        cond_predict_scale: bool = True,
        use_ca_film: bool = True,
    ):
        """
        Args:
            in_channels: Input channels
            out_channels: Output channels
            cond_dim: Conditioning dimension
            kernel_size: Convolution kernel size
            n_groups: GroupNorm groups
            cond_predict_scale: Whether to predict scale (vs bias only)
            use_ca_film: Whether to use CA-FiLM (vs standard FiLM)
        """
        super().__init__()

        from diffusion_policy.model.diffusion.conv1d_components import Conv1dBlock

        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups),
            Conv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups),
        ])

        self.use_ca_film = use_ca_film
        self.cond_predict_scale = cond_predict_scale
        self.out_channels = out_channels

        if use_ca_film:
            # Use CA-FiLM for conditioning
            self.ca_film = CAFiLMLayer(
                cond_dim=cond_dim,
                feature_dim=out_channels,
                use_scale=cond_predict_scale,
                use_bias=True,
            )
        else:
            # Use standard FiLM conditioning
            cond_channels = out_channels
            if cond_predict_scale:
                cond_channels = out_channels * 2
            self.cond_encoder = nn.Sequential(
                nn.Mish(),
                nn.Linear(cond_dim, cond_channels),
                Rearrange('batch t -> batch t 1'),
            )

        # Residual connection
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) \
            if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features, shape (B, C_in, T)
            cond: Conditioning signal, shape (B, cond_dim)
        Returns:
            Output features, shape (B, C_out, T)
        """
        out = self.blocks[0](x)

        if self.use_ca_film:
            # Apply CA-FiLM modulation
            out = self.ca_film(out, cond)
        else:
            # Apply standard FiLM modulation
            embed = self.cond_encoder(cond)
            if self.cond_predict_scale:
                embed = embed.reshape(embed.shape[0], 2, self.out_channels, 1)
                scale = embed[:, 0, ...]
                bias = embed[:, 1, ...]
                out = scale * out + bias
            else:
                out = out + embed

        out = self.blocks[1](out)
        out = out + self.residual_conv(x)
        return out


class CAConditionalUnet1D(nn.Module):
    """
    Extended ConditionalUnet1D with CA-FiLM support.

    This UNet uses CA-FiLM layers instead of standard FiLM layers
    to incorporate constraint and language conditioning.
    """

    def __init__(
        self,
        input_dim: int,
        local_cond_dim: Optional[int] = None,
        global_cond_dim: Optional[int] = None,
        diffusion_step_embed_dim: int = 256,
        down_dims: List[int] = [256, 512, 1024],
        kernel_size: int = 3,
        n_groups: int = 8,
        cond_predict_scale: bool = True,
        use_ca_film: bool = True,
    ):
        """
        Args:
            input_dim: Input dimension (action_dim)
            local_cond_dim: Local conditioning dimension
            global_cond_dim: Global conditioning dimension
            diffusion_step_embed_dim: Diffusion timestep embedding dimension
            down_dims: UNet downsample dimensions
            kernel_size: Convolution kernel size
            n_groups: GroupNorm groups
            cond_predict_scale: Whether to predict scale in FiLM
            use_ca_film: Whether to use CA-FiLM
        """
        super().__init__()

        from diffusion_policy.model.diffusion.conv1d_components import Downsample1d, Upsample1d, Conv1dBlock
        from diffusion_policy.model.diffusion.positional_embedding import SinusoidalPosEmb
        from einops.layers.torch import Rearrange

        all_dims = [input_dim] + list(down_dims)
        start_dim = down_dims[0]

        # Diffusion timestep encoder
        dsed = diffusion_step_embed_dim
        diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )

        # Global conditioning dimension
        cond_dim = dsed
        if global_cond_dim is not None:
            cond_dim += global_cond_dim

        in_out = list(zip(all_dims[:-1], all_dims[1:]))

        # Local conditioning encoder
        local_cond_encoder = None
        if local_cond_dim is not None:
            _, dim_out = in_out[0]
            dim_in = local_cond_dim
            local_cond_encoder = nn.ModuleList([
                CAConditionalResidualBlock1D(
                    dim_in, dim_out, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale,
                    use_ca_film=use_ca_film,
                ),
                CAConditionalResidualBlock1D(
                    dim_in, dim_out, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale,
                    use_ca_film=use_ca_film,
                ),
            ])

        # Mid modules
        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([
            CAConditionalResidualBlock1D(
                mid_dim, mid_dim, cond_dim=cond_dim,
                kernel_size=kernel_size, n_groups=n_groups,
                cond_predict_scale=cond_predict_scale,
                use_ca_film=use_ca_film,
            ),
            CAConditionalResidualBlock1D(
                mid_dim, mid_dim, cond_dim=cond_dim,
                kernel_size=kernel_size, n_groups=n_groups,
                cond_predict_scale=cond_predict_scale,
                use_ca_film=use_ca_film,
            ),
        ])

        # Down modules
        down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (len(in_out) - 1)
            down_modules.append(nn.ModuleList([
                CAConditionalResidualBlock1D(
                    dim_in, dim_out, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale,
                    use_ca_film=use_ca_film,
                ),
                CAConditionalResidualBlock1D(
                    dim_out, dim_out, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale,
                    use_ca_film=use_ca_film,
                ),
                Downsample1d(dim_out) if not is_last else nn.Identity(),
            ]))

        # Up modules
        up_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (len(in_out) - 1)
            up_modules.append(nn.ModuleList([
                CAConditionalResidualBlock1D(
                    dim_out * 2, dim_in, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale,
                    use_ca_film=use_ca_film,
                ),
                CAConditionalResidualBlock1D(
                    dim_in, dim_in, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale,
                    use_ca_film=use_ca_film,
                ),
                Upsample1d(dim_in) if not is_last else nn.Identity(),
            ]))

        # Final convolution
        final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=kernel_size),
            nn.Conv1d(start_dim, input_dim, 1),
        )

        self.diffusion_step_encoder = diffusion_step_encoder
        self.local_cond_encoder = local_cond_encoder
        self.up_modules = up_modules
        self.down_modules = down_modules
        self.final_conv = final_conv

        logger.info(
            "number of parameters: %e", sum(p.numel() for p in self.parameters())
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        local_cond: Optional[torch.Tensor] = None,
        global_cond: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Args:
            sample: Noisy action trajectory, shape (B, T, input_dim)
            timestep: Diffusion timestep
            local_cond: Local conditioning, shape (B, T, local_cond_dim)
            global_cond: Global conditioning, shape (B, global_cond_dim)
        Returns:
            Predicted noise, shape (B, T, input_dim)
        """
        import einops

        sample = einops.rearrange(sample, 'b h t -> b t h')

        # 1. Encode timestep
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        timesteps = timesteps.expand(sample.shape[0])

        global_feature = self.diffusion_step_encoder(timesteps)

        if global_cond is not None:
            global_feature = torch.cat([global_feature, global_cond], axis=-1)

        # 2. Encode local features
        h_local = list()
        if local_cond is not None:
            local_cond = einops.rearrange(local_cond, 'b h t -> b t h')
            resnet, resnet2 = self.local_cond_encoder
            x = resnet(local_cond, global_feature)
            h_local.append(x)
            x = resnet2(local_cond, global_feature)
            h_local.append(x)

        # 3. UNet forward pass with CA-FiLM
        x = sample
        h = []
        for idx, (resnet, resnet2, downsample) in enumerate(self.down_modules):
            x = resnet(x, global_feature)
            if idx == 0 and len(h_local) > 0:
                x = x + h_local[0]
            x = resnet2(x, global_feature)
            h.append(x)
            x = downsample(x)

        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature)

        for idx, (resnet, resnet2, upsample) in enumerate(self.up_modules):
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, global_feature)
            if idx == len(self.up_modules) and len(h_local) > 0:
                x = x + h_local[1]
            x = resnet2(x, global_feature)
            x = upsample(x)

        x = self.final_conv(x)
        x = einops.rearrange(x, 'b t h -> b h t')

        return x
