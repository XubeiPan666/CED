# Solution Architecture

## Component Graph

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           LC-CA-DP Architecture                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │   Visual     │    │  Constraint  │    │   Language   │                  │
│  │   Encoder    │    │   Encoder    │    │   Encoder    │                  │
│  │  (ResNet18)  │    │  (MLP+GNN)   │    │  (CLIP/BERT) │                  │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘                  │
│         │                   │                   │                          │
│         ▼                   ▼                   ▼                          │
│  ┌─────────────────────────────────────────────────────────┐              │
│  │              Feature Fusion Module                       │              │
│  │         h = [h_obs; h_con; h_lang]                      │              │
│  └──────────────────────────┬──────────────────────────────┘              │
│                             │                                              │
│                             ▼                                              │
│  ┌─────────────────────────────────────────────────────────┐              │
│  │           Constraint-Aware FiLM (CA-FiLM)               │              │
│  │                                                          │              │
│  │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐  │              │
│  │  │  Down   │  │  Down   │  │   Mid   │  │   Up    │  │              │
│  │  │ Block 1 │→ │ Block 2 │→ │  Block  │→ │ Block 1 │  │              │
│  │  │ +CA-FiLM│  │ +CA-FiLM│  │ +CA-FiLM│  │ +CA-FiLM│  │              │
│  │  └─────────┘  └─────────┘  └─────────┘  └─────────┘  │              │
│  └──────────────────────────┬──────────────────────────────┘              │
│                             │                                              │
│                             ▼                                              │
│  ┌─────────────────────────────────────────────────────────┐              │
│  │              Conditional UNet 1D                         │              │
│  │         (Action Trajectory Generation)                   │              │
│  └──────────────────────────┬──────────────────────────────┘              │
│                             │                                              │
│                             ▼                                              │
│  ┌─────────────────────────────────────────────────────────┐              │
│  │              DDPM Scheduler                              │              │
│  │         (Iterative Denoising)                           │              │
│  └──────────────────────────┬──────────────────────────────┘              │
│                             │                                              │
│                             ▼                                              │
│  ┌─────────────────────────────────────────────────────────┐              │
│  │              Multi-Agent Action Output                   │              │
│  │         [a_1, a_2, ..., a_N]                           │              │
│  └─────────────────────────────────────────────────────────┘              │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Component Descriptions

### 1. Visual Encoder (Existing)
- **Input**: RGB images from head cameras (B, T_obs, 3, 240, 320)
- **Architecture**: ResNet18 (pretrained on ImageNet)
- **Output**: Visual features h_obs (B, T_obs, 512)
- **Location**: `diffusion_policy/model/vision/multi_image_obs_encoder.py`

### 2. Constraint Encoder (New)
- **Input**: Constraint annotations from JSON files
  - contact_points_pose: (N_cp, 4, 4)
  - functional_matrix: (N_fp, 4, 4)
  - target_pose: (N_tp, 4, 4)
- **Architecture**: 
  - Per-constraint MLP: 16 → 64 → 128
  - Graph Neural Network for inter-constraint relations
  - Aggregation: Attention-weighted sum
- **Output**: Constraint features h_con (B, 128)
- **Location**: `src/execution/constraint_encoder.py` (to be implemented)

### 3. Language Encoder (New)
- **Input**: Natural language task description (string)
- **Architecture**: 
  - CLIP text encoder (frozen) or BERT
  - Projection layer: 512 → 128
- **Output**: Language features h_lang (B, 128)
- **Location**: `src/execution/language_encoder.py` (to be implemented)

### 4. Feature Fusion Module (New)
- **Input**: h_obs, h_con, h_lang
- **Architecture**: 
  - Concatenation: [h_obs; h_con; h_lang]
  - Linear projection: (512 + 128 + 128) → 768
- **Output**: Fused features h_fused (B, 768)
- **Location**: `src/execution/feature_fusion.py` (to be implemented)

### 5. CA-FiLM Modulation (New)
- **Input**: Intermediate UNet features x, fused features h_fused
- **Architecture**:
  - Per-scale projection: h_fused → (γ, β) for each scale
  - Modulation: γ ⊙ x + β
- **Output**: Modulated features
- **Location**: `src/execution/ca_film.py` (to be implemented)

### 6. Conditional UNet 1D (Modified)
- **Input**: Noisy action trajectory, timestep, global conditioning
- **Architecture**: Existing ConditionalUnet1D with CA-FiLM injection
- **Output**: Predicted noise (or sample)
- **Location**: `diffusion_policy/model/diffusion/conditional_unet1d.py`

### 7. DDPM Scheduler (Existing)
- **Input**: Predicted noise, current trajectory, timestep
- **Architecture**: Standard DDPM scheduler
- **Output**: Denoised trajectory
- **Location**: `diffusers.schedulers.scheduling_ddpm`

### 8. Multi-Agent Action Output
- **Input**: Denoised trajectory
- **Processing**: Split into per-agent actions
- **Output**: Joint actions for all agents

## Data Flow

```
Training:
  batch = {
    'obs': {'head_camera': (B, T_obs, 3, 240, 320), 'joint_pos': (B, T_obs, 8)},
    'action': (B, T, 8),
    'constraint': {'contact_points': ..., 'functional_points': ..., 'target_pose': ...},
    'language': ['task description', ...]
  }
  
  1. Visual Encoder: obs → h_obs
  2. Constraint Encoder: constraint → h_con
  3. Language Encoder: language → h_lang
  4. Feature Fusion: [h_obs, h_con, h_lang] → h_fused
  5. Diffusion Process: action + noise → noisy_action
  6. UNet + CA-FiLM: noisy_action + h_fused → predicted_noise
  7. Loss: MSE(predicted_noise, noise)

Inference:
  obs, constraint, language → h_fused
  random_noise → trajectory (iterative denoising with CA-FiLM)
  trajectory → per-agent actions
```

## Integration Points with Existing Code

### Files to Modify:
1. `diffusion_policy/policy/diffusion_unet_image_policy.py`
   - Add constraint and language inputs
   - Integrate CA-FiLM conditioning

2. `diffusion_policy/model/diffusion/conditional_unet1d.py`
   - Add CA-FiLM modulation in residual blocks

3. `diffusion_policy/workspace/robotworkspace.py`
   - Update training loop for new inputs
   - Add auxiliary loss terms

4. `diffusion_policy/dataset/robot_image_dataset.py`
   - Load constraint annotations
   - Add language descriptions

5. `eval_multi_dp.py`
   - Update inference for new conditioning

### Files to Create:
1. `src/execution/constraint_encoder.py`
2. `src/execution/language_encoder.py`
3. `src/execution/feature_fusion.py`
4. `src/execution/ca_film.py`
5. `src/execution/auxiliary_heads.py`
