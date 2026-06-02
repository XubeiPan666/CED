# Experimental Verification Plans

## E01: Sample Efficiency Comparison

**Verifies**: C01

**Setup**:
- Dataset: RoboFactory benchmark (LiftBarrier, PassShoe, TwoRobotsStackCube, ThreeRobotsStackCube, LongPipelineDelivery)
- Training sizes: {10, 25, 50, 75, 100, 150} demonstrations per task
- Baselines: Vanilla Diffusion Policy, Diffusion Policy + State Augmentation
- LC-CA-DP variants: Constraint-only, Language-only, Full model
- Seeds: 3 random seeds per configuration

**Procedure**:
1. Collect demonstration data using motion planner for each training size
2. Train all models with identical hyperparameters (300 epochs, batch_size=64)
3. Evaluate on 100 test episodes per task
4. Plot success rate vs. number of demonstrations curves
5. Compute area under the curve (AUC) for each method

**Metrics**:
- Primary: Success rate at each training size
- Secondary: AUC, convergence speed (epochs to 90% final performance)
- Statistical: Mean ± std across seeds

**Expected Outcome**:
- LC-CA-DP should achieve equivalent performance with 3x fewer demonstrations
- Constraint-only variant should show largest improvement in sample efficiency
- Full model should achieve best final performance

**Baselines**:
- Vanilla Diffusion Policy (current implementation)
- Diffusion Policy + Data Augmentation (random cropping, color jitter)
- Diffusion Policy + State Augmentation (joint state perturbation)

**Dependencies**: None

---

## E02: Zero-Shot Generalization

**Verifies**: C02

**Setup**:
- Base tasks: {LiftBarrier, PassShoe, TwoRobotsStackCube} (trained with language)
- Novel tasks: {ThreeRobotsStackCube, LongPipelineDelivery, TakePhoto} (zero-shot)
- Language instructions: Human-annotated descriptions for all tasks
- Baselines: Vanilla DP (task-specific), Multi-task DP (all tasks jointly)

**Procedure**:
1. Train LC-CA-DP on base tasks with language instructions
2. Generate language instructions for novel tasks
3. Evaluate zero-shot performance on novel tasks
4. Compare with task-specific and multi-task baselines
5. Analyze failure modes

**Metrics**:
- Primary: Zero-shot success rate on novel tasks
- Secondary: Success rate gap between zero-shot and task-specific
- Analysis: Failure mode categorization (constraint violation, language misunderstanding, coordination failure)

**Expected Outcome**:
- Zero-shot success rate >50% on novel tasks
- Performance gap <20% compared to task-specific training
- Most failures should be coordination failures, not constraint violations

**Baselines**:
- Vanilla Diffusion Policy (task-specific, upper bound)
- Multi-task Diffusion Policy (joint training, no language)
- Random Policy (lower bound)

**Dependencies**: C01

---

## E03: Architecture Ablation

**Verifies**: C03

**Setup**:
- Conditioning methods: {Concatenation, Single-point FiLM, Multi-scale FiLM, CA-FiLM}
- Injection points: {Down only, Mid only, Up only, All scales}
- Constraint types: {Contact points only, Functional points only, All constraints}
- Task: LiftBarrier (representative multi-agent task)

**Procedure**:
1. Implement all conditioning variants in ConditionalUnet1D
2. Train each variant with identical data and hyperparameters
3. Evaluate on 100 test episodes
4. Compare success rates and training curves

**Metrics**:
- Primary: Success rate
- Secondary: Training loss convergence, inference time
- Analysis: Per-constraint-type contribution

**Expected Outcome**:
- CA-FiLM > Multi-scale FiLM > Single-point FiLM > Concatenation
- All-scales injection outperforms single-scale
- Contact points contribute most to performance

**Baselines**:
- Concatenation (naive conditioning)
- Single-point FiLM (standard FiLM at bottleneck)
- No conditioning (vanilla DP)

**Dependencies**: C01

---

## E04: Multi-Agent Coordination Analysis

**Verifies**: C04

**Setup**:
- Coordination modes: {Independent, Shared Constraint, Full Coordination}
- Tasks: {LiftBarrier, PassShoe, TwoRobotsStackCube, ThreeRobotsStackCube, LongPipelineDelivery}
- Agent numbers: {2, 3, 4}
- Metrics: Success rate, collision rate, synchronization error

**Procedure**:
1. Implement coordination variants
2. Train on all multi-agent tasks
3. Evaluate success rate and coordination metrics
4. Analyze coordination patterns

**Metrics**:
- Primary: Success rate improvement over independent baseline
- Secondary: Collision rate, synchronization error (temporal alignment)
- Analysis: Coordination pattern visualization

**Expected Outcome**:
- Full Coordination > Shared Constraint > Independent
- Improvement scales with task complexity (more agents → larger improvement)
- Collision rate decreases significantly with coordination

**Baselines**:
- Independent per-agent policies (current implementation)
- Shared Constraint (shared representation, no explicit coordination)
- Communication-based (explicit message passing)

**Dependencies**: C01

---

## E05: Auxiliary Task Ablation

**Verifies**: C05

**Setup**:
- Auxiliary tasks: {None, Constraint Prediction, Future State Prediction, Both}
- Prediction targets: Contact points, Functional points, Target poses
- Task: All tasks

**Procedure**:
1. Add auxiliary prediction heads to the model
2. Train with different auxiliary task configurations
3. Evaluate main task success rate
4. Analyze learned representations

**Metrics**:
- Primary: Success rate improvement
- Secondary: Auxiliary task accuracy, representation quality (linear probe)
- Analysis: Feature visualization (t-SNE)

**Expected Outcome**:
- Both auxiliary tasks improve success rate by >5%
- Constraint prediction improves grasp accuracy
- Future prediction improves coordination

**Baselines**:
- No auxiliary task (vanilla LC-CA-DP)
- Single auxiliary task variants

**Dependencies**: C01

---

## E06: Benchmark Comparison

**Verifies**: C06

**Setup**:
- Methods: {Vanilla DP, BC-Transformer, DP3D, LC-CA-DP (ours)}
- Tasks: All 11 RoboFactory tasks
- Metrics: Success rate, sample efficiency, generalization
- Evaluation: 100 episodes per task, 3 seeds

**Procedure**:
1. Implement baseline methods
2. Train all methods with identical data splits
3. Evaluate on all tasks
4. Rank methods by average success rate

**Metrics**:
- Primary: Average success rate across all tasks
- Secondary: Per-task success rate, training time, inference time
- Statistical: Significance tests (paired t-test)

**Expected Outcome**:
- LC-CA-DP achieves highest average success rate
- Improvement >20% over vanilla DP
- Consistent improvement across task types

**Baselines**:
- Vanilla Diffusion Policy
- Behavior Cloning Transformer
- 3D Diffusion Policy (if applicable)

**Dependencies**: C01, C02, C03, C04

---

## E07: Language-Constraint Alignment Analysis

**Verifies**: C07

**Setup**:
- Analysis methods: Attention visualization, Gradient-based attribution, Probing classifiers
- Language variations: Paraphrases, synonyms, different specificity levels
- Tasks: Representative tasks with clear constraint-language mappings

**Procedure**:
1. Extract attention patterns from language-conditioned layers
2. Compute alignment scores between language tokens and constraint features
3. Train probing classifiers to predict constraints from language embeddings
4. Test with language variations

**Metrics**:
- Primary: Alignment score (attention-based)
- Secondary: Probing accuracy, robustness to paraphrases
- Qualitative: Attention heatmaps

**Expected Outcome**:
- Meaningful alignment between language components and constraints
- High probing accuracy (>80%)
- Robust to paraphrases but sensitive to constraint-relevant keywords

**Baselines**:
- Random alignment (shuffle constraint features)
- Language-only model (no constraint conditioning)

**Dependencies**: C02

---

## E08: Real-World Transfer (Optional)

**Verifies**: Generalization to real world

**Setup**:
- Robot: Franka Panda (real hardware)
- Tasks: Simplified versions of LiftBarrier, PassShoe
- Transfer method: Sim-to-real with domain randomization

**Procedure**:
1. Train LC-CA-DP in simulation with domain randomization
2. Deploy on real robot
3. Evaluate success rate and constraint satisfaction

**Metrics**:
- Primary: Real-world success rate
- Secondary: Constraint satisfaction rate, failure mode analysis

**Expected Outcome**:
- Success rate >40% in real world (sim-to-real gap <30%)
- Constraint satisfaction helps real-world performance

**Dependencies**: C06
