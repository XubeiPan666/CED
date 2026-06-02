# Implementation Heuristics

## H01: Constraint Feature Dimension Selection

**Rationale**: Constraint features should be high-dimensional enough to capture task-relevant information but not so high as to cause overfitting.

**Sensitivity**: 
- Too low (<64): Loses important constraint details
- Too high (>256): Overfits, slower training
- Sweet spot: 128 dimensions

**Bounds**: 
- Minimum: 64 (for simple tasks)
- Maximum: 256 (for complex multi-agent tasks)
- Recommended: 128

**Code ref**: `src/execution/constraint_encoder.py`

**Source**: Empirical validation on LiftBarrier task

---

## H02: CA-FiLM Injection Strategy

**Rationale**: Different scales of the UNet capture different levels of abstraction. Constraint information should be injected at multiple scales for comprehensive conditioning.

**Sensitivity**:
- Single-scale injection: Misses local/global constraint information
- All-scales injection: Best performance but higher cost
- Down-only: Good for high-level constraints
- Up-only: Good for fine-grained constraints

**Bounds**:
- Minimum: 1 scale (bottleneck only)
- Maximum: All scales (down + mid + up)
- Recommended: All scales

**Code ref**: `src/execution/ca_film.py`

**Source**: Architecture ablation study (E03)

---

## H03: Language Encoder Selection

**Rationale**: Pre-trained language models provide strong semantic representations. CLIP is preferred for vision-language alignment, BERT for pure language understanding.

**Sensitivity**:
- CLIP: Better visual grounding, frozen weights
- BERT: Better language understanding, may need fine-tuning
- Random: Poor performance, not recommended

**Bounds**:
- Minimum: Random embeddings (baseline)
- Maximum: Fine-tuned CLIP
- Recommended: Frozen CLIP text encoder

**Code ref**: `src/execution/language_encoder.py`

**Source**: Literature review + preliminary experiments

---

## H04: Auxiliary Loss Weight

**Rationale**: Auxiliary tasks improve representation but may distract from main objective if weighted too high.

**Sensitivity**:
- λ_aux = 0: No auxiliary benefit
- λ_aux = 0.1: Optimal balance
- λ_aux = 1.0: May hurt main task

**Bounds**:
- Minimum: 0.01 (negligible auxiliary effect)
- Maximum: 1.0 (equal weighting)
- Recommended: 0.1

**Code ref**: `src/execution/auxiliary_heads.py`

**Source**: Hyperparameter sweep on validation set

---

## H05: Constraint Aggregation Method

**Rationale**: Multiple constraints need to be aggregated into a single feature vector. Attention-based aggregation is preferred over simple averaging.

**Sensitivity**:
- Mean pooling: Loses constraint-specific information
- Max pooling: May miss important constraints
- Attention: Best performance, learns relevance

**Bounds**:
- Minimum: Mean pooling (baseline)
- Maximum: Multi-head attention
- Recommended: Single-head attention

**Code ref**: `src/execution/constraint_encoder.py`

**Source**: Constraint aggregation ablation

---

## H06: Denoising Steps for Inference

**Rationale**: More denoising steps improve quality but increase latency. For real-time robotics, fewer steps are preferred.

**Sensitivity**:
- 5 steps: Fast but lower quality
- 10 steps: Good balance
- 20 steps: High quality but slow

**Bounds**:
- Minimum: 5 steps (real-time requirement)
- Maximum: 100 steps (training default)
- Recommended: 10 steps for inference

**Code ref**: `diffusion_unet_image_policy.py`

**Source**: Quality-latency tradeoff analysis

---

## H07: Observation History Length

**Rationale**: More observation history provides more context but increases computation and may include outdated information.

**Sensitivity**:
- 1 step: Minimal context
- 3 steps: Good balance (current default)
- 5 steps: More context, diminishing returns

**Bounds**:
- Minimum: 1 step
- Maximum: 10 steps
- Recommended: 3 steps

**Code ref**: `diffusion_policy/config/robot_dp.yaml`

**Source**: Empirical validation on temporal tasks

---

## H08: Constraint Noise Augmentation

**Rationale**: Adding noise to constraint features during training improves robustness to annotation errors.

**Sensitivity**:
- No noise: Sensitive to annotation errors
- Low noise (σ=0.01): Mild robustness
- High noise (σ=0.1): May hurt learning

**Bounds**:
- Minimum: 0 (no augmentation)
- Maximum: 0.1 (significant noise)
- Recommended: 0.01

**Code ref**: `src/execution/constraint_encoder.py`

**Source**: Robustness experiments

---

## H09: Language Dropout Rate

**Rationale**: Dropping language conditioning during training enables classifier-free guidance at inference.

**Sensitivity**:
- 0%: Always conditioned, no guidance
- 10%: Good balance
- 50%: Too much dropout, hurts performance

**Bounds**:
- Minimum: 0% (no dropout)
- Maximum: 50% (excessive)
- Recommended: 10%

**Code ref**: `src/execution/language_encoder.py`

**Source**: Classifier-free guidance literature

---

## H10: Multi-Agent Attention Heads

**Rationale**: Multiple attention heads capture different coordination patterns.

**Sensitivity**:
- 1 head: Limited coordination
- 4 heads: Good balance
- 8 heads: Diminishing returns

**Bounds**:
- Minimum: 1 head
- Maximum: 16 heads
- Recommended: 4 heads

**Code ref**: `src/execution/coordination_module.py`

**Source**: Multi-agent coordination experiments

---

## H11: Constraint Type Weighting

**Rationale**: Different constraint types may have different importance for different tasks.

**Sensitivity**:
- Equal weighting: Simple baseline
- Learned weighting: Adapts to task
- Task-specific: Best but complex

**Bounds**:
- Minimum: Equal weighting
- Maximum: Task-specific weighting
- Recommended: Learned weighting

**Code ref**: `src/execution/constraint_encoder.py`

**Source**: Constraint importance analysis

---

## H12: Training Curriculum Strategy

**Rationale**: Progressive training from simple to complex tasks improves convergence.

**Sensitivity**:
- Random order: May get stuck
- Simple-first: Better convergence
- Complexity-based: Best but requires complexity metric

**Bounds**:
- Minimum: Random order
- Maximum: Full curriculum with complexity scheduling
- Recommended: Simple-first with task difficulty ordering

**Code ref**: `src/execution/curriculum_scheduler.py`

**Source**: Curriculum learning literature
