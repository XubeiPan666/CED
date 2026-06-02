# Research Claims

## C01: Constraint-Aware Conditioning Improves Sample Efficiency

**Statement**: Integrating compositional constraints (contact points, functional points, target poses) as conditioning signals into the diffusion policy reduces the required demonstration data by 3x while maintaining equivalent performance.

**Status**: To be verified

**Falsification Criteria**: If LC-CA-DP trained with 50 demonstrations achieves lower success rate than vanilla DP trained with 150 demonstrations, the claim is falsified.

**Proof**: E01 (Sample Efficiency Comparison)

**Evidence Basis**: 
- Current Diffusion Policy achieves ~60% success rate with 150 demonstrations (baseline)
- Constraint information provides structured prior that should reduce learning complexity

**Interpretation**: Constraints encode task-relevant geometric and kinematic relationships that would otherwise need to be learned from data. By explicitly conditioning on these constraints, the policy can focus on learning the residual mapping from observations to actions.

**Dependencies**: None

**Tags**: sample_efficiency, constraints, core_contribution

---

## C02: Language Conditioning Enables Zero-Shot Task Generalization

**Statement**: A policy trained on a set of base tasks with language instructions can generalize to novel task compositions specified by unseen language instructions with >50% success rate.

**Status**: To be verified

**Falsification Criteria**: If zero-shot success rate on novel task compositions is below 50%, the claim is falsified.

**Proof**: E02 (Zero-Shot Generalization)

**Evidence Basis**:
- Language embeddings capture compositional semantics
- Constraint graph structure enables systematic generalization

**Interpretation**: Language provides a compositional interface for task specification. By learning to map language components to constraint configurations, the policy can recombine learned skills for novel tasks.

**Dependencies**: C01

**Tags**: generalization, language, zero_shot

---

## C03: CA-FiLM Modulation Outperforms Naive Conditioning

**Statement**: The proposed Constraint-Aware FiLM (CA-FiLM) modulation mechanism, which injects constraint features at multiple scales of the UNet, outperforms simple concatenation or single-point injection by >10% in success rate.

**Status**: To be verified

**Falsification Criteria**: If CA-FiLM does not outperform concatenation baseline by >10%, the claim is falsified.

**Proof**: E03 (Architecture Ablation)

**Evidence Basis**:
- FiLM modulation allows fine-grained feature control
- Multi-scale injection captures both local and global constraint information

**Interpretation**: Different constraint types (local grasp constraints vs. global task constraints) need to be processed at different scales of the UNet. CA-FiLM enables this hierarchical conditioning.

**Dependencies**: C01

**Tags**: architecture, FiLM, ablation

---

## C04: Multi-Agent Constraint Coordination Improves Success Rate

**Statement**: Explicitly modeling inter-agent constraints (e.g., collision avoidance, synchronized grasping) through a shared constraint representation improves multi-agent task success rate by >15% compared to independent per-agent policies.

**Status**: To be verified

**Falsification Criteria**: If multi-agent coordination does not improve success rate by >15%, the claim is falsified.

**Proof**: E04 (Multi-Agent Coordination)

**Evidence Basis**:
- Current per-agent independent training lacks coordination
- Shared constraint representation enables implicit communication

**Interpretation**: Multi-agent tasks require synchronized actions that satisfy joint constraints. A shared constraint representation allows agents to coordinate their actions implicitly.

**Dependencies**: C01

**Tags**: multi_agent, coordination, constraints

---

## C05: Constraint Prediction Auxiliary Task Improves Representation

**Statement**: Adding an auxiliary task to predict current constraints from observations improves the learned visual representation, leading to >5% improvement in overall success rate.

**Status**: To be verified

**Falsification Criteria**: If auxiliary constraint prediction does not improve success rate by >5%, the claim is falsified.

**Proof**: E05 (Auxiliary Task Ablation)

**Evidence Basis**:
- Multi-task learning often improves shared representations
- Constraint prediction forces the encoder to extract task-relevant features

**Interpretation**: Predicting constraints from observations encourages the visual encoder to focus on manipulation-relevant features (object geometry, contact points, agent positions).

**Dependencies**: C01

**Tags**: auxiliary_task, representation, ablation

---

## C06: LC-CA-DP Outperforms Existing Multi-Agent Policies

**Statement**: LC-CA-DP achieves state-of-the-art performance on the RoboFactory benchmark, outperforming vanilla Diffusion Policy by >20% in average success rate across all tasks.

**Status**: To be verified

**Falsification Criteria**: If LC-CA-DP does not outperform vanilla DP by >20%, the claim is falsified.

**Proof**: E06 (Benchmark Comparison)

**Evidence Basis**:
- Constraint and language conditioning provide complementary benefits
- Combined approach addresses multiple limitations simultaneously

**Interpretation**: LC-CA-DP provides a comprehensive solution to the identified gaps (G1, G2, G3), leading to significant performance improvements.

**Dependencies**: C01, C02, C03, C04

**Tags**: benchmark, sota, comprehensive

---

## C07: Language-Constraint Alignment Emerges from Training

**Statement**: The model learns to align language components with corresponding constraint features without explicit alignment supervision, as measured by attention pattern analysis.

**Status**: To be verified

**Falsification Criteria**: If no meaningful alignment patterns emerge, the claim is falsified.

**Proof**: E07 (Alignment Analysis)

**Evidence Basis**:
- End-to-end training encourages implicit alignment
- Attention mechanisms can capture semantic correspondences

**Interpretation**: The training objective (action prediction loss) implicitly supervises the model to align language semantics with constraint configurations, as this alignment is necessary for task success.

**Dependencies**: C02

**Tags**: language, alignment, analysis
