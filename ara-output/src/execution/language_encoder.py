"""
Language Encoder for LC-CA-DP
Encodes natural language task descriptions into feature vectors using CLIP.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class LanguageEncoder(nn.Module):
    """
    Encodes natural language task descriptions using CLIP text encoder.

    Input: List of task descriptions
    Output: Language feature vectors
    """

    def __init__(
        self,
        model_name: str = "ViT-B/32",
        output_dim: int = 128,
        frozen: bool = True,
        language_dropout: float = 0.1,
        max_length: int = 77,
    ):
        """
        Args:
            model_name: CLIP model name
            output_dim: Output feature dimension
            frozen: Whether to freeze CLIP weights
            language_dropout: Dropout rate for classifier-free guidance
            max_length: Maximum sequence length
        """
        super().__init__()

        self.output_dim = output_dim
        self.language_dropout = language_dropout
        self.max_length = max_length

        # Load CLIP model
        try:
            import clip
            self.clip_model, _ = clip.load(model_name, device="cpu")
            self.clip_dim = self.clip_model.text_projection.shape[1]
        except ImportError:
            # Fallback: use simple embedding for testing
            print("Warning: CLIP not available, using simple embedding")
            self.clip_model = None
            self.clip_dim = 512

        # Freeze CLIP if specified
        if frozen and self.clip_model is not None:
            for param in self.clip_model.parameters():
                param.requires_grad = False

        # Projection layer
        self.projection = nn.Sequential(
            nn.Linear(self.clip_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, output_dim),
        )

        # Null embedding for classifier-free guidance
        self.null_embedding = nn.Parameter(torch.randn(output_dim))

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """
        Encode text using CLIP.

        Args:
            texts: List of text descriptions
        Returns:
            Text embeddings, shape (B, clip_dim)
        """
        if self.clip_model is None:
            # Fallback: random embeddings
            B = len(texts)
            return torch.randn(B, self.clip_dim, device=self.null_embedding.device)

        import clip
        device = next(self.parameters()).device
        tokens = clip.tokenize(texts, truncate=True).to(device)
        text_features = self.clip_model.encode_text(tokens)
        return text_features.float()

    def forward(
        self,
        texts: List[str],
        force_dropout: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            texts: List of task descriptions
            force_dropout: Force language dropout (for classifier-free guidance)
        Returns:
            Language features, shape (B, output_dim)
        """
        B = len(texts)
        device = self.null_embedding.device

        # Apply language dropout during training
        if self.training and self.language_dropout > 0:
            # Randomly drop language conditioning
            dropout_mask = torch.rand(B, device=device) > self.language_dropout
        elif force_dropout:
            dropout_mask = torch.zeros(B, dtype=torch.bool, device=device)
        else:
            dropout_mask = torch.ones(B, dtype=torch.bool, device=device)

        # Encode text
        text_features = self.encode_text(texts)  # (B, clip_dim)

        # Project to output dimension
        language_features = self.projection(text_features)  # (B, output_dim)

        # Apply dropout mask
        null_embed = self.null_embedding.unsqueeze(0).expand(B, -1)
        language_features = torch.where(
            dropout_mask.unsqueeze(-1),
            language_features,
            null_embed,
        )

        return language_features


class LanguageConstraintAligner(nn.Module):
    """
    Aligns language features with constraint features for better grounding.
    """

    def __init__(self, language_dim: int, constraint_dim: int, align_dim: int = 64):
        """
        Args:
            language_dim: Language feature dimension
            constraint_dim: Constraint feature dimension
            align_dim: Alignment feature dimension
        """
        super().__init__()

        self.language_proj = nn.Linear(language_dim, align_dim)
        self.constraint_proj = nn.Linear(constraint_dim, align_dim)
        self.temperature = nn.Parameter(torch.ones(1) * 0.07)

    def forward(
        self,
        language_features: torch.Tensor,
        constraint_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            language_features: (B, language_dim)
            constraint_features: (B, constraint_dim)
        Returns:
            aligned_language: (B, align_dim)
            aligned_constraint: (B, align_dim)
        """
        # Project to alignment space
        lang_proj = F.normalize(self.language_proj(language_features), dim=-1)
        con_proj = F.normalize(self.constraint_proj(constraint_features), dim=-1)

        return lang_proj, con_proj

    def compute_alignment_loss(
        self,
        language_features: torch.Tensor,
        constraint_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute contrastive alignment loss between language and constraints.

        Args:
            language_features: (B, language_dim)
            constraint_features: (B, constraint_dim)
        Returns:
            Alignment loss scalar
        """
        lang_proj, con_proj = self.forward(language_features, constraint_features)

        # Compute similarity matrix
        similarity = torch.matmul(lang_proj, con_proj.T) / self.temperature

        # Labels: diagonal is positive
        B = language_features.shape[0]
        labels = torch.arange(B, device=similarity.device)

        # Contrastive loss
        loss = F.cross_entropy(similarity, labels)

        return loss


class TemplateLanguageGenerator:
    """
    Generates language descriptions from task configurations.
    Useful for bootstrapping language annotations.
    """

    # Task templates
    TEMPLATES = {
        'LiftBarrier': [
            "Two robots lift the barrier together",
            "Collaboratively lift the barrier using both robots",
            "Robot A and Robot B coordinate to lift the barrier",
        ],
        'PassShoe': [
            "Robot A passes the shoe to Robot B",
            "Transfer the shoe from one robot to another",
            "Two robots pass the shoe between them",
        ],
        'TwoRobotsStackCube': [
            "Stack two cubes using two robots",
            "Robot A places cube A, Robot B stacks cube B on top",
            "Collaboratively stack cubes with two robots",
        ],
        'ThreeRobotsStackCube': [
            "Three robots work together to stack cubes",
            "Coordinate three robots to stack cubes sequentially",
            "Robot A, B, and C stack cubes in order",
        ],
        'LongPipelineDelivery': [
            "Four robots pass objects in a pipeline",
            "Chain delivery from Robot 4 to Robot 1",
            "Sequential object passing through four robots",
        ],
        'TakePhoto': [
            "Four robots coordinate to take a photo",
            "Align cameras and take a photo together",
            "Multi-robot collaborative photography",
        ],
    }

    @classmethod
    def generate(cls, task_name: str, num_samples: int = 3) -> List[str]:
        """
        Generate language descriptions for a task.

        Args:
            task_name: Name of the task
            num_samples: Number of descriptions to generate
        Returns:
            List of language descriptions
        """
        if task_name in cls.TEMPLATES:
            templates = cls.TEMPLATES[task_name]
            return templates[:num_samples]
        else:
            return [f"Complete the {task_name} task"] * num_samples

    @classmethod
    def generate_with_variations(cls, task_name: str, num_samples: int = 10) -> List[str]:
        """
        Generate diverse language descriptions with variations.

        Args:
            task_name: Name of the task
            num_samples: Number of descriptions to generate
        Returns:
            List of diverse language descriptions
        """
        base_templates = cls.TEMPLATES.get(task_name, [f"Complete the {task_name} task"])

        variations = []
        prefixes = ["Please", "Can you", "I need you to", ""]
        suffixes = ["carefully", "quickly", "precisely", ""]

        for template in base_templates:
            for prefix in prefixes:
                for suffix in suffixes:
                    if prefix or suffix:
                        desc = f"{prefix} {template} {suffix}".strip()
                        variations.append(desc)
                    else:
                        variations.append(template)

        # Shuffle and return requested number
        import random
        random.shuffle(variations)
        return variations[:num_samples]
