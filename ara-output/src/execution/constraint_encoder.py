"""
Constraint Encoder for LC-CA-DP
Encodes compositional constraints from object annotations into feature vectors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class ConstraintMLP(nn.Module):
    """MLP for encoding individual constraint matrices."""

    def __init__(self, input_dim: int = 16, hidden_dims: list = [64, 128], output_dim: int = 128):
        """
        Args:
            input_dim: Input dimension (4x4 matrix flattened = 16)
            hidden_dims: Hidden layer dimensions
            output_dim: Output feature dimension
        """
        super().__init__()

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(inplace=True),
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Constraint matrix flattened, shape (B, N, 16) or (B, 16)
        Returns:
            Encoded features, shape (B, N, output_dim) or (B, output_dim)
        """
        return self.mlp(x)


class ConstraintAttention(nn.Module):
    """Attention-based aggregation for multiple constraints."""

    def __init__(self, query_dim: int, key_dim: int, num_heads: int = 1, dropout: float = 0.1):
        """
        Args:
            query_dim: Dimension of query (from visual features)
            key_dim: Dimension of key/value (from constraint features)
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = key_dim // num_heads
        assert self.head_dim * num_heads == key_dim, "key_dim must be divisible by num_heads"

        self.query_proj = nn.Linear(query_dim, key_dim)
        self.key_proj = nn.Linear(key_dim, key_dim)
        self.value_proj = nn.Linear(key_dim, key_dim)
        self.out_proj = nn.Linear(key_dim, key_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            query: Visual features, shape (B, query_dim)
            key_value: Constraint features, shape (B, N, key_dim)
            mask: Padding mask, shape (B, N), True for valid positions
        Returns:
            Aggregated features, shape (B, key_dim)
        """
        B, N, _ = key_value.shape

        # Project queries and keys
        q = self.query_proj(query).unsqueeze(1)  # (B, 1, key_dim)
        k = self.key_proj(key_value)              # (B, N, key_dim)
        v = self.value_proj(key_value)            # (B, N, key_dim)

        # Reshape for multi-head attention
        q = q.view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, 1, D)
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, D)
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, D)

        # Compute attention scores
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, 1, N)

        # Apply mask if provided
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
            attn = attn.masked_fill(~mask, float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Aggregate values
        out = torch.matmul(attn, v)  # (B, H, 1, D)
        out = out.transpose(1, 2).contiguous().view(B, 1, -1)  # (B, 1, key_dim)
        out = self.out_proj(out).squeeze(1)  # (B, key_dim)

        return out


class ConstraintEncoder(nn.Module):
    """
    Encodes compositional constraints from object annotations.

    Input: Constraint annotations (contact_points, functional_points, target_pose)
    Output: Constraint feature vector
    """

    def __init__(
        self,
        input_dim: int = 16,  # 4x4 matrix flattened
        hidden_dims: list = [64, 128],
        output_dim: int = 128,
        num_heads: int = 1,
        dropout: float = 0.1,
        constraint_noise_std: float = 0.01,
    ):
        """
        Args:
            input_dim: Input dimension for each constraint matrix
            hidden_dims: Hidden layer dimensions
            output_dim: Output feature dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
            constraint_noise_std: Standard deviation of constraint noise augmentation
        """
        super().__init__()

        self.constraint_noise_std = constraint_noise_std

        # Per-constraint MLPs for different constraint types
        self.contact_point_mlp = ConstraintMLP(input_dim, hidden_dims, output_dim)
        self.functional_point_mlp = ConstraintMLP(input_dim, hidden_dims, output_dim)
        self.target_pose_mlp = ConstraintMLP(input_dim, hidden_dims, output_dim)

        # Attention aggregation
        self.attention = ConstraintAttention(
            query_dim=512,  # From visual encoder
            key_dim=output_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Type embedding
        self.type_embedding = nn.Embedding(3, output_dim)  # 3 constraint types

    def forward(
        self,
        constraint: Dict[str, torch.Tensor],
        visual_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            constraint: Dictionary containing:
                - contact_points: (B, N_cp, 4, 4)
                - functional_points: (B, N_fp, 4, 4)
                - target_pose: (B, N_tp, 4, 4)
                - mask: (B, N_max) padding mask
            visual_features: Visual features from encoder, shape (B, 512)
        Returns:
            Constraint features, shape (B, output_dim)
        """
        # Flatten constraint matrices
        contact_flat = constraint['contact_points'].flatten(-2)  # (B, N_cp, 16)
        functional_flat = constraint['functional_points'].flatten(-2)  # (B, N_fp, 16)
        target_flat = constraint['target_pose'].flatten(-2)  # (B, N_tp, 16)

        # Add noise augmentation during training
        if self.training and self.constraint_noise_std > 0:
            contact_flat = contact_flat + torch.randn_like(contact_flat) * self.constraint_noise_std
            functional_flat = functional_flat + torch.randn_like(functional_flat) * self.constraint_noise_std
            target_flat = target_flat + torch.randn_like(target_flat) * self.constraint_noise_std

        # Encode each constraint type
        contact_features = self.contact_point_mlp(contact_flat)  # (B, N_cp, D)
        functional_features = self.functional_point_mlp(functional_flat)  # (B, N_fp, D)
        target_features = self.target_pose_mlp(target_flat)  # (B, N_tp, D)

        # Add type embeddings
        B = contact_features.shape[0]
        contact_features = contact_features + self.type_embedding(torch.zeros(B, dtype=torch.long, device=contact_features.device))
        functional_features = functional_features + self.type_embedding(torch.ones(B, dtype=torch.long, device=functional_features.device))
        target_features = target_features + self.type_embedding(2 * torch.ones(B, dtype=torch.long, device=target_features.device))

        # Concatenate all constraints
        all_constraints = torch.cat([
            contact_features,
            functional_features,
            target_features,
        ], dim=1)  # (B, N_cp + N_fp + N_tp, D)

        # Create mask
        N_total = all_constraints.shape[1]
        if 'mask' in constraint:
            mask = constraint['mask']  # (B, N_max)
            # Extend mask to match concatenated constraints
            if mask.shape[1] < N_total:
                pad_size = N_total - mask.shape[1]
                mask = F.pad(mask, (0, pad_size), value=False)
        else:
            mask = torch.ones(B, N_total, dtype=torch.bool, device=all_constraints.device)

        # Aggregate with attention
        constraint_features = self.attention(
            query=visual_features,
            key_value=all_constraints,
            mask=mask,
        )  # (B, D)

        return constraint_features


class MultiAgentConstraintEncoder(nn.Module):
    """
    Extends ConstraintEncoder for multi-agent scenarios with coordination.
    """

    def __init__(
        self,
        input_dim: int = 16,
        hidden_dims: list = [64, 128],
        output_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_agents: int = 2,
    ):
        """
        Args:
            input_dim: Input dimension for each constraint matrix
            hidden_dims: Hidden layer dimensions
            output_dim: Output feature dimension
            num_heads: Number of attention heads for inter-agent coordination
            dropout: Dropout rate
            num_agents: Number of agents
        """
        super().__init__()

        self.num_agents = num_agents

        # Per-agent constraint encoders
        self.agent_encoders = nn.ModuleList([
            ConstraintEncoder(input_dim, hidden_dims, output_dim, num_heads=1, dropout=dropout)
            for _ in range(num_agents)
        ])

        # Inter-agent attention for coordination
        self.inter_agent_attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Output projection
        self.output_proj = nn.Linear(output_dim, output_dim)

    def forward(
        self,
        constraints: Dict[str, Dict[str, torch.Tensor]],
        visual_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            constraints: Dictionary mapping agent_id to constraint dict
            visual_features: Visual features, shape (B, 512)
        Returns:
            Joint constraint features, shape (B, output_dim)
        """
        B = visual_features.shape[0]
        device = visual_features.device

        # Encode per-agent constraints
        agent_features = []
        for i in range(self.num_agents):
            agent_key = f'agent_{i}'
            if agent_key in constraints:
                features = self.agent_encoders[i](constraints[agent_key], visual_features)
            else:
                # Zero features for missing agents
                features = torch.zeros(B, self.agent_encoders[0].attention.key_proj.out_features, device=device)
            agent_features.append(features)

        # Stack agent features: (B, N_agents, D)
        agent_features = torch.stack(agent_features, dim=1)

        # Inter-agent attention
        coord_features, _ = self.inter_agent_attention(
            query=agent_features,
            key=agent_features,
            value=agent_features,
        )  # (B, N_agents, D)

        # Residual connection
        coord_features = coord_features + agent_features

        # Aggregate across agents
        joint_features = coord_features.mean(dim=1)  # (B, D)
        joint_features = self.output_proj(joint_features)

        return joint_features
