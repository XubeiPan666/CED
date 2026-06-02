# Problem Statement

## Observations

### O1: Ignored Compositional Constraints
RoboFactory defines rich compositional constraints through object annotation files (JSON format), including:
- `contact_points_pose`: Pre-annotated grasp contact point poses on objects
- `functional_matrix`: Functional operation points for task completion
- `target_pose`: Target placement poses

**Evidence**: The annotation files are loaded during motion planning (`motionplanner.py:275-286`), but the Diffusion Policy training pipeline (`diffusion_unet_image_policy.py`) does not use this information at all. The policy learns purely from visual observations and joint states.

### O2: Per-Task Independent Training
Current multi-agent policy training treats each task independently:
- Each agent trains a separate Diffusion Policy model
- Task-specific data collection, preprocessing, and training pipelines
- No knowledge transfer between tasks

**Evidence**: `eval_multi_dp.py` loads independent checkpoints for each agent. Training scripts (`train.sh`) require task-specific configurations.

### O3: No Language Grounding
Tasks are identified by string names (e.g., "LiftBarrier-rf", "PassShoe-rf"), but there is no mechanism to specify tasks through natural language instructions.

**Evidence**: Task configuration in `robot_dp.yaml` uses hardcoded task names without language interface.

### O4: Reactive Policy Without Anticipation
Current Diffusion Policy is purely reactive - it generates actions based on current observations without predicting future states or anticipating partner behaviors.

**Evidence**: `predict_action()` method in `diffusion_unet_image_policy.py:123-186` only conditions on current/past observations.

## Gaps

### G1: Constraint-Action Disconnection
**Gap**: Rich constraint information exists in the task specification but is completely disconnected from policy learning.

**Impact**: 
- Policy must implicitly learn grasp constraints from limited demonstrations
- Poor generalization to novel object configurations
- Suboptimal sample efficiency

### G2: Task Inflexibility
**Gap**: Each task requires complete retraining, preventing knowledge reuse and compositional generalization.

**Impact**:
- Cannot handle new task compositions without data collection
- No transfer learning between related tasks
- High computational cost for expanding task repertoire

### G3: Implicit Coordination
**Gap**: Multi-agent coordination relies solely on environment-level synchronization without explicit coordination mechanisms.

**Impact**:
- Suboptimal timing coordination
- No anticipation of partner actions
- Lower success rate on complex collaborative tasks

## Key Insight

**Core Hypothesis**: By integrating compositional constraints and language instructions as explicit conditioning signals into the diffusion process, we can achieve:
1. **Constraint-aware action generation** that respects physical manipulation constraints
2. **Language-conditioned flexibility** for zero-shot task specification
3. **Improved sample efficiency** through structured prior knowledge

**Technical Innovation**: The Constraint-Aware FiLM (CA-FiLM) modulation mechanism injects both constraint features and language embeddings into the ConditionalUnet1D at multiple scales, enabling the diffusion model to "understand" what constraints to satisfy and what task to perform.

## Assumptions

### A1: Constraint Completeness
The annotation files provide sufficient constraint information for task completion. This is validated by the high success rate of the motion planner (>95% on most tasks).

### A2: Language-Constraint Alignment
Natural language instructions can be accurately mapped to constraint configurations. This requires a training dataset of (language, constraint) pairs.

### A3: Constraint Transferability
Constraints learned from one task composition can transfer to novel compositions. For example, "grasp the left handle" constraint should generalize across different objects with handles.

### A4: Visual Grounding Feasibility
The policy can ground language instructions and constraint information in visual observations. This assumes the visual encoder (ResNet18) can extract relevant features.

## Problem Formulation

Given:
- Observation space $\mathcal{O}$: RGB images from head cameras + joint states
- Constraint space $\mathcal{C}$: Compositional constraints from annotation files
- Language space $\mathcal{L}$: Natural language task descriptions
- Action space $\mathcal{A}$: Joint actions for N agents

Learn a policy $\pi_\theta: \mathcal{O} \times \mathcal{C} \times \mathcal{L} \rightarrow \mathcal{A}$ that:
1. Maximizes task success rate
2. Satisfies physical constraints
3. Generalizes to novel task compositions
