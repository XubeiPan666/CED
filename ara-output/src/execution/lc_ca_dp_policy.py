"""
Language-Conditioned Constraint-Aware Diffusion Policy (LC-CA-DP)

This module implements the main policy that integrates:
1. Visual encoding (existing ResNet18)
2. Constraint encoding (new)
3. Language encoding (new)
4. CA-FiLM conditioning (new)
5. Diffusion-based action generation (modified)

Main contribution: Combining constraints and language for multi-agent manipulation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
from diffusion_policy.common.pytorch_util import dict_apply

from src.execution.constraint_encoder import ConstraintEncoder, MultiAgentConstraintEncoder
from src.execution.language_encoder import LanguageEncoder
from src.execution.ca_film import CAConditionalUnet1D


class LcCaDpPolicy(BaseImagePolicy):
    """
    Language-Conditioned Constraint-Aware Diffusion Policy.

    This policy extends Diffusion Policy with:
    - Constraint conditioning from object annotations
    - Language conditioning from task descriptions
    - CA-FiLM modulation for multi-scale conditioning
    - Optional auxiliary tasks for constraint prediction
    """

    def __init__(
        self,
        shape_meta: dict,
        noise_scheduler,
        obs_encoder: MultiImageObsEncoder,
        horizon: int,
        n_action_steps: int,
        n_obs_steps: int,
        num_inference_steps: Optional[int] = None,
        obs_as_global_cond: bool = True,
        diffusion_step_embed_dim: int = 256,
        down_dims: Tuple[int, ...] = (256, 512, 1024),
        kernel_size: int = 5,
        n_groups: int = 8,
        cond_predict_scale: bool = True,
        # LC-CA-DP specific parameters
        constraint_dim: int = 128,
        language_dim: int = 128,
        use_ca_film: bool = True,
        use_auxiliary_loss: bool = True,
        auxiliary_loss_weight: float = 0.1,
        language_dropout: float = 0.1,
        num_agents: int = 1,
        **kwargs
    ):
        """
        Args:
            shape_meta: Shape metadata for actions and observations
            noise_scheduler: DDPM noise scheduler
            obs_encoder: Visual observation encoder
            horizon: Action prediction horizon
            n_action_steps: Number of action steps to execute
            n_obs_steps: Number of observation steps
            num_inference_steps: Number of denoising steps for inference
            obs_as_global_cond: Whether to use observation as global conditioning
            diffusion_step_embed_dim: Diffusion timestep embedding dimension
            down_dims: UNet downsample dimensions
            kernel_size: Convolution kernel size
            n_groups: GroupNorm groups
            cond_predict_scale: Whether to predict scale in FiLM
            constraint_dim: Constraint feature dimension
            language_dim: Language feature dimension
            use_ca_film: Whether to use CA-FiLM (vs standard FiLM)
            use_auxiliary_loss: Whether to use auxiliary constraint prediction loss
            auxiliary_loss_weight: Weight for auxiliary loss
            language_dropout: Dropout rate for classifier-free guidance
            num_agents: Number of agents
            **kwargs: Additional arguments
        """
        super().__init__()

        # Parse shapes
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = action_shape[0]

        # Get feature dim
        obs_feature_dim = obs_encoder.output_shape()[0]

        # Initialize components
        self.obs_encoder = obs_encoder
        self.noise_scheduler = noise_scheduler
        self.horizon = horizon
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.action_dim = action_dim
        self.obs_feature_dim = obs_feature_dim
        self.use_auxiliary_loss = use_auxiliary_loss
        self.auxiliary_loss_weight = auxiliary_loss_weight
        self.num_agents = num_agents
        self.kwargs = kwargs

        # Constraint Encoder
        if num_agents > 1:
            self.constraint_encoder = MultiAgentConstraintEncoder(
                output_dim=constraint_dim,
                num_agents=num_agents,
            )
        else:
            self.constraint_encoder = ConstraintEncoder(
                output_dim=constraint_dim,
            )

        # Language Encoder
        self.language_encoder = LanguageEncoder(
            output_dim=language_dim,
            language_dropout=language_dropout,
        )

        # Feature Fusion
        fused_dim = obs_feature_dim * n_obs_steps + constraint_dim + language_dim
        self.feature_fusion = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(inplace=True),
            nn.Linear(fused_dim, fused_dim),
        )

        # Global conditioning dimension
        global_cond_dim = fused_dim

        # Create diffusion model (CA-FiLM or standard)
        input_dim = action_dim
        if use_ca_film:
            model = CAConditionalUnet1D(
                input_dim=input_dim,
                local_cond_dim=None,
                global_cond_dim=global_cond_dim,
                diffusion_step_embed_dim=diffusion_step_embed_dim,
                down_dims=list(down_dims),
                kernel_size=kernel_size,
                n_groups=n_groups,
                cond_predict_scale=cond_predict_scale,
                use_ca_film=True,
            )
        else:
            from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
            model = ConditionalUnet1D(
                input_dim=input_dim,
                local_cond_dim=None,
                global_cond_dim=global_cond_dim,
                diffusion_step_embed_dim=diffusion_step_embed_dim,
                down_dims=list(down_dims),
                kernel_size=kernel_size,
                n_groups=n_groups,
                cond_predict_scale=cond_predict_scale,
            )

        self.model = model
        self.use_ca_film = use_ca_film

        # Mask generator
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if obs_as_global_cond else obs_feature_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )

        # Normalizer
        self.normalizer = LinearNormalizer()

        # Auxiliary heads (optional)
        if use_auxiliary_loss:
            self.constraint_predictor = nn.Sequential(
                nn.Linear(obs_feature_dim, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, constraint_dim),
            )
            self.constraint_classifier = nn.Sequential(
                nn.Linear(constraint_dim, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 3),  # 3 constraint types
            )

        # Inference steps
        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

    def encode_conditions(
        self,
        obs_dict: Dict[str, torch.Tensor],
        constraint: Optional[Dict[str, torch.Tensor]] = None,
        language: Optional[List[str]] = None,
        force_language_dropout: bool = False,
    ) -> torch.Tensor:
        """
        Encode all conditioning signals into a single feature vector.

        Args:
            obs_dict: Observation dictionary
            constraint: Constraint dictionary
            language: Language descriptions
            force_language_dropout: Force language dropout for classifier-free guidance
        Returns:
            Global conditioning vector, shape (B, global_cond_dim)
        """
        B = next(iter(obs_dict.values())).shape[0]
        device = next(iter(obs_dict.values())).device

        # Encode observations
        this_nobs = dict_apply(obs_dict, lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)
        obs_cond = nobs_features.reshape(B, -1)  # (B, obs_feature_dim * n_obs_steps)

        # Encode constraints
        if constraint is not None:
            if self.num_agents > 1:
                constraint_features = self.constraint_encoder(constraint, nobs_features)
            else:
                constraint_features = self.constraint_encoder(constraint, nobs_features)
        else:
            # Zero features if no constraints provided
            constraint_features = torch.zeros(B, self.constraint_encoder.output_dim, device=device)

        # Encode language
        if language is not None:
            language_features = self.language_encoder(language, force_dropout=force_language_dropout)
        else:
            # Use null embedding
            language_features = self.language_encoder.null_embedding.unsqueeze(0).expand(B, -1)

        # Fuse features
        fused = torch.cat([obs_cond, constraint_features, language_features], dim=-1)
        global_cond = self.feature_fusion(fused)

        return global_cond

    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        constraint: Optional[Dict[str, torch.Tensor]] = None,
        language: Optional[List[str]] = None,
        force_language_dropout: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Predict actions given observations, constraints, and language.

        Args:
            obs_dict: Observation dictionary
            constraint: Constraint dictionary
            language: Language descriptions
            force_language_dropout: Force language dropout for classifier-free guidance
        Returns:
            Dictionary with 'action' and 'action_pred' keys
        """
        assert 'past_action' not in obs_dict

        # Normalize input
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        Da = self.action_dim

        # Encode conditions
        global_cond = self.encode_conditions(
            obs_dict, constraint, language, force_language_dropout
        )

        # Prepare action generation
        device = self.device
        dtype = self.dtype
        cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        # Run sampling
        nsample = self.conditional_sample(
            cond_data,
            cond_mask,
            local_cond=None,
            global_cond=global_cond,
            **self.kwargs
        )

        # Unnormalize prediction
        naction_pred = nsample[..., :Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # Get action
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:, start:end]

        result = {
            'action': action,
            'action_pred': action_pred
        }
        return result

    def conditional_sample(
        self,
        condition_data: torch.Tensor,
        condition_mask: torch.Tensor,
        local_cond: Optional[torch.Tensor] = None,
        global_cond: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Run conditional sampling (denoising) process.

        Args:
            condition_data: Data to condition on
            condition_mask: Mask for conditioned positions
            local_cond: Local conditioning
            global_cond: Global conditioning
            generator: Random number generator
            **kwargs: Additional arguments for scheduler
        Returns:
            Sampled action trajectory
        """
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator
        )

        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # Apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            # Predict model output
            model_output = model(
                trajectory, t,
                local_cond=local_cond,
                global_cond=global_cond
            )

            # Compute previous step
            trajectory = scheduler.step(
                model_output, t, trajectory,
                generator=generator,
                **kwargs
            ).prev_sample

        # Ensure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]

        return trajectory

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        **kwargs
    ) -> torch.Tensor:
        """
        Compute training loss.

        Args:
            batch: Training batch containing obs, action, constraint, language
            **kwargs: Additional arguments
        Returns:
            Total loss (main + auxiliary)
        """
        assert 'valid_mask' not in batch

        # Normalize input
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        # Encode conditions
        global_cond = self.encode_conditions(
            batch['obs'],
            batch.get('constraint'),
            batch.get('language'),
        )

        # Prepare trajectory
        trajectory = nactions
        cond_data = trajectory

        # Generate inpainting mask
        condition_mask = self.mask_generator(trajectory.shape)

        # Sample noise and timestep
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (batch_size,), device=trajectory.device
        ).long()

        # Forward diffusion
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)

        # Compute loss mask
        loss_mask = ~condition_mask

        # Apply conditioning
        noisy_trajectory[condition_mask] = cond_data[condition_mask]

        # Predict noise
        pred = self.model(
            noisy_trajectory, timesteps,
            local_cond=None,
            global_cond=global_cond
        )

        # Compute main loss
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        main_loss = F.mse_loss(pred, target, reduction='none')
        main_loss = main_loss * loss_mask.type(main_loss.dtype)
        main_loss = main_loss.mean()

        # Compute auxiliary loss (optional)
        aux_loss = torch.tensor(0.0, device=main_loss.device)
        if self.use_auxiliary_loss and 'constraint' in batch:
            # Constraint prediction auxiliary task
            obs_features = self.obs_encoder(
                dict_apply(nobs, lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
            )
            pred_constraint = self.constraint_predictor(obs_features)

            # Get target constraint features
            with torch.no_grad():
                target_constraint = self.constraint_encoder(
                    batch['constraint'], obs_features
                )

            aux_loss = F.mse_loss(pred_constraint, target_constraint)

        # Total loss
        total_loss = main_loss + self.auxiliary_loss_weight * aux_loss

        if 'output_pred' in kwargs:
            return total_loss, pred
        return total_loss

    def set_normalizer(self, normalizer: LinearNormalizer):
        """Set normalizer from dataset statistics."""
        self.normalizer.load_state_dict(normalizer.state_dict())
