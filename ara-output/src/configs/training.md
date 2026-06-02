# Training Configuration

## Hyperparameters

### Optimization

| Parameter | Value | Rationale | Search Range | Sensitivity | Source |
|-----------|-------|-----------|--------------|-------------|--------|
| optimizer | AdamW | Standard for diffusion models | - | Low | Default |
| learning_rate | 1e-4 | Standard for fine-tuning | [1e-5, 1e-3] | Medium | Default |
| weight_decay | 1e-6 | Regularization | [1e-7, 1e-4] | Low | Default |
| lr_scheduler | cosine | Smooth decay | [step, cosine, linear] | Low | Default |
| warmup_steps | 500 | Stabilize early training | [100, 1000] | Low | Default |
| batch_size | 64 | GPU memory limit | [32, 128] | Medium | Default |
| num_epochs | 300 | Sufficient convergence | [200, 500] | Medium | Default |
| gradient_accumulation | 1 | Effective batch size | [1, 4] | Low | Default |

### Diffusion

| Parameter | Value | Rationale | Search Range | Sensitivity | Source |
|-----------|-------|-----------|--------------|-------------|--------|
| num_train_timesteps | 100 | Standard DDPM | [50, 200] | Low | Default |
| num_inference_steps | 10 | Real-time requirement | [5, 50] | High | H06 |
| beta_schedule | squaredcos_cap_v2 | Smooth noise schedule | [linear, cosine, squaredcos] | Low | Default |
| prediction_type | epsilon | Standard noise prediction | [epsilon, sample] | Low | Default |
| horizon | 8 | Action prediction horizon | [4, 16] | Medium | Default |
| n_obs_steps | 3 | Observation history | [1, 5] | Medium | H07 |
| n_action_steps | 8 | Action execution steps | [4, 12] | Medium | Default |

### Architecture

| Parameter | Value | Rationale | Search Range | Sensitivity | Source |
|-----------|-------|-----------|--------------|-------------|--------|
| obs_encoder | resnet18 | Standard visual encoder | [resnet18, resnet34, resnet50] | Medium | Default |
| diffusion_step_embed_dim | 256 | Sufficient for timestep encoding | [128, 512] | Low | Default |
| down_dims | [256, 512, 1024] | Standard UNet scales | [[128,256,512], [256,512,1024]] | Medium | Default |
| kernel_size | 5 | Standard conv kernel | [3, 5, 7] | Low | Default |
| n_groups | 8 | GroupNorm groups | [4, 8, 16] | Low | Default |
| cond_predict_scale | True | FiLM scale+bias | [True, False] | Low | Default |

### LC-CA-DP Specific

| Parameter | Value | Rationale | Search Range | Sensitivity | Source |
|-----------|-------|-----------|--------------|-------------|--------|
| constraint_dim | 128 | Constraint feature dimension | [64, 128, 256] | Medium | H01 |
| language_dim | 128 | Language feature dimension | [64, 128, 256] | Medium | H03 |
| ca_film_scales | all | CA-FiLM injection points | [down, mid, up, all] | High | H02 |
| auxiliary_loss_weight | 0.1 | Auxiliary task weight | [0.01, 0.1, 1.0] | Medium | H04 |
| language_dropout | 0.1 | Classifier-free guidance | [0.0, 0.1, 0.3] | Medium | H09 |
| constraint_noise_std | 0.01 | Constraint augmentation | [0.0, 0.01, 0.1] | Low | H08 |
| num_attention_heads | 4 | Multi-agent attention | [1, 4, 8] | Medium | H10 |

### EMA

| Parameter | Value | Rationale | Search Range | Sensitivity | Source |
|-----------|-------|-----------|--------------|-------------|--------|
| use_ema | True | Stabilize training | - | Low | Default |
| ema_update_after_step | 0 | Start EMA immediately | [0, 100] | Low | Default |
| ema_power | 0.75 | EMA decay rate | [0.5, 0.9] | Low | Default |

### Data

| Parameter | Value | Rationale | Search Range | Sensitivity | Source |
|-----------|-------|-----------|--------------|-------------|--------|
| num_demonstrations | 150 | Per-task demo count | [10, 50, 100, 150] | High | E01 |
| image_size | [240, 320] | Camera resolution | [224, 224] for pretrained | Low | Default |
| crop_randomizer | True | Data augmentation | [True, False] | Low | Default |
| color_jitter | False | Avoid visual artifacts | [True, False] | Low | Default |

## Training Schedule

### Phase 1: Pre-training (Optional)
- Train visual encoder on ImageNet (already done via pretrained ResNet18)
- Train language encoder on robotics corpus (optional fine-tuning)

### Phase 2: Main Training
1. Load pre-trained encoders
2. Initialize CA-FiLM and auxiliary heads
3. Train for 300 epochs with main + auxiliary loss
4. Save best model based on validation loss

### Phase 3: Fine-tuning (Optional)
- Fine-tune on specific tasks with lower learning rate
- Curriculum learning from simple to complex tasks

## Hardware Requirements

| Resource | Specification | Notes |
|----------|--------------|-------|
| GPU | NVIDIA A100 80GB | Or equivalent |
| GPU Memory | ~24GB | For batch_size=64 |
| Training Time | ~24 hours | For 300 epochs |
| Storage | ~100GB | For datasets and checkpoints |

## Seeds

| Purpose | Seed | Notes |
|---------|------|-------|
| Training | 42 | Main seed |
| Evaluation | 1000-1099 | 100 test seeds |
| Data Collection | 0-149 | 150 demo seeds |
