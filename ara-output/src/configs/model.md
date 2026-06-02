# Model Configuration

## LC-CA-DP Model Architecture

### Overall Architecture

```yaml
model:
  name: LC-CA-DP
  type: diffusion_policy.policy.lc_ca_dp_policy.LcCaDpPolicy
  
  # Visual Encoder
  visual_encoder:
    type: resnet18
    pretrained: true
    output_dim: 512
    frozen: false
  
  # Constraint Encoder
  constraint_encoder:
    type: mlp_attention
    input_dim: 16  # 4x4 matrix flattened
    hidden_dims: [64, 128]
    output_dim: 128
    num_heads: 1
    dropout: 0.1
  
  # Language Encoder
  language_encoder:
    type: clip_text
    model_name: ViT-B/32
    output_dim: 512
    projection_dim: 128
    frozen: true
  
  # Feature Fusion
  feature_fusion:
    type: concatenation
    input_dims: [512, 128, 128]  # obs, constraint, language
    output_dim: 768
  
  # CA-FiLM
  ca_film:
    type: multi_scale
    scales: [down, mid, up]
    film_type: scale_and_bias
  
  # Conditional UNet
  conditional_unet:
    type: conditional_unet1d
    input_dim: 8  # action_dim
    global_cond_dim: 768
    diffusion_step_embed_dim: 256
    down_dims: [256, 512, 1024]
    kernel_size: 5
    n_groups: 8
    cond_predict_scale: true
  
  # Auxiliary Heads
  auxiliary_heads:
    constraint_predictor:
      type: mlp
      input_dim: 512
      hidden_dims: [256, 128]
      output_dim: 128
    constraint_classifier:
      type: mlp
      input_dim: 128
      hidden_dims: [64]
      output_dim: 3  # contact, functional, target
```

## Component Details

### Visual Encoder
```yaml
visual_encoder:
  architecture: ResNet18
  input_shape: [3, 240, 320]
  output_shape: [512]
  preprocessing:
    - normalize: imagenet
    - random_crop: [224, 224]
  augmentation:
    - random_crop: true
    - color_jitter: false
```

### Constraint Encoder
```yaml
constraint_encoder:
  # Per-constraint MLP
  per_constraint_mlp:
    layers:
      - linear: [16, 64]
      - relu
      - linear: [64, 128]
      - relu
  
  # Attention aggregation
  attention:
    query_dim: 512  # from visual features
    key_dim: 128
    value_dim: 128
    num_heads: 1
    dropout: 0.1
  
  # Constraint types
  constraint_types:
    - contact_points: variable_length
    - functional_points: variable_length
    - target_pose: fixed_length
```

### Language Encoder
```yaml
language_encoder:
  # CLIP text encoder
  clip_model: ViT-B/32
  max_length: 77
  output_dim: 512
  
  # Projection layer
  projection:
    layers:
      - linear: [512, 256]
      - relu
      - linear: [256, 128]
  
  # Training
  frozen: true
  language_dropout: 0.1
```

### CA-FiLM
```yaml
ca_film:
  # Per-scale projection
  scale_projections:
    down:
      - linear: [768, 256 * 2]  # scale + bias
      - split: [256, 256]
    mid:
      - linear: [768, 1024 * 2]
      - split: [1024, 1024]
    up:
      - linear: [768, 256 * 2]
      - split: [256, 256]
  
  # Modulation
  modulation_type: scale_and_bias  # or bias_only
  initialization: zeros  # start with identity
```

### Auxiliary Heads
```yaml
auxiliary_heads:
  # Constraint prediction
  constraint_predictor:
    input: visual_features  # from ResNet
    architecture:
      - linear: [512, 256]
      - relu
      - dropout: 0.1
      - linear: [256, 128]
    loss: mse
    weight: 0.1
  
  # Constraint type classification
  constraint_classifier:
    input: constraint_features  # from constraint encoder
    architecture:
      - linear: [128, 64]
      - relu
      - linear: [64, 3]
    loss: cross_entropy
    weight: 0.05
```

## Parameter Count

| Component | Parameters | Notes |
|-----------|-----------|-------|
| Visual Encoder | 11.2M | ResNet18 |
| Constraint Encoder | 0.5M | MLP + Attention |
| Language Encoder | 151M | CLIP (frozen) |
| Feature Fusion | 0.6M | Linear layers |
| CA-FiLM | 2.1M | Per-scale projections |
| Conditional UNet | 25.3M | Main diffusion model |
| Auxiliary Heads | 0.3M | Prediction heads |
| **Total** | **~191M** | ~40M trainable |

## Input/Output Specifications

### Training Input
```python
batch = {
    'obs': {
        'head_camera': torch.Tensor,  # (B, T_obs, 3, 240, 320)
        'joint_pos': torch.Tensor,    # (B, T_obs, 8)
    },
    'action': torch.Tensor,           # (B, T, 8)
    'constraint': {
        'contact_points': torch.Tensor,  # (B, N_cp, 4, 4)
        'functional_points': torch.Tensor,  # (B, N_fp, 4, 4)
        'target_pose': torch.Tensor,    # (B, N_tp, 4, 4)
        'mask': torch.Tensor,           # (B, N_max) padding mask
    },
    'language': List[str],             # (B,) task descriptions
}
```

### Training Output
```python
losses = {
    'main_loss': torch.Tensor,      # action prediction loss
    'aux_loss': torch.Tensor,       # auxiliary task loss
    'total_loss': torch.Tensor,     # weighted sum
}
```

### Inference Input
```python
obs = {
    'head_camera': torch.Tensor,    # (B, T_obs, 3, 240, 320)
    'joint_pos': torch.Tensor,      # (B, T_obs, 8)
}
constraint = {
    'contact_points': torch.Tensor,
    'functional_points': torch.Tensor,
    'target_pose': torch.Tensor,
    'mask': torch.Tensor,
}
language = List[str]                 # (B,) task descriptions
```

### Inference Output
```python
actions = {
    'action': torch.Tensor,         # (B, n_action_steps, 8)
    'action_pred': torch.Tensor,    # (B, T, 8) full horizon
}
```
