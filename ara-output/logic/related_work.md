# Related Work

## RW01: Diffusion Policy

**Paper**: Chi, C., et al. "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion." RSS 2023.

**DOI**: 10.48550/arXiv.2303.04137

**Type**: Foundation

**Delta**: 
- Extends diffusion models to robot policy learning
- Introduces Conditional UNet 1D for action generation
- Demonstrates superiority over BC and BC-Transformer

**Claims Affected**: C01, C03, C06

**Relevance**: LC-CA-DP builds directly on Diffusion Policy architecture, adding constraint and language conditioning.

---

## RW02: RoboFactory

**Paper**: MARS-EAI. "RoboFactory: Exploring Embodied Agent Collaboration with Compositional Constraints." arXiv 2025.

**DOI**: 10.48550/arXiv.2503.16408

**Type**: Platform

**Delta**:
- Introduces compositional constraints for multi-agent manipulation
- Provides benchmark with 11 tasks and 1-4 agent configurations
- Develops automated data collection via motion planning

**Claims Affected**: All claims

**Relevance**: LC-CA-DP is built on RoboFactory benchmark and leverages its constraint annotations.

---

## RW03: FiLM Conditioning

**Paper**: Perez, E., et al. "FiLM: Visual Reasoning with a General Conditioning Layer." AAAI 2018.

**DOI**: 10.48550/arXiv.1709.07871

**Type**: Method

**Delta**:
- Introduces Feature-wise Linear Modulation for conditioning
- Enables flexible feature manipulation via scale and bias
- Applied to visual reasoning and VQA

**Claims Affected**: C03

**Relevance**: CA-FiLM extends FiLM for multi-scale constraint conditioning in diffusion models.

---

## RW04: CLIP

**Paper**: Radford, A., et al. "Learning Transferable Visual Models From Natural Language Supervision." ICML 2021.

**DOI**: 10.48550/arXiv.2103.00020

**Type**: Foundation

**Delta**:
- Introduces contrastive vision-language pre-training
- Enables zero-shot visual recognition
- Provides strong visual and text encoders

**Claims Affected**: C02, C07

**Relevance**: LC-CA-DP uses CLIP text encoder for language conditioning.

---

## RW05: SayCan

**Paper**: Ahn, M., et al. "Do As I Can, Not As I Say: Grounding Language in Robotic Affordances." arXiv 2022.

**DOI**: 10.48550/arXiv.2204.01691

**Type**: Related

**Delta**:
- Grounds language instructions in robot capabilities
- Uses LLM for task planning, RL for low-level control
- Demonstrates language-conditioned robot control

**Claims Affected**: C02

**Relevance**: LC-CA-DP shares the goal of language-conditioned control but uses end-to-end training.

---

## RW06: RT-2

**Paper**: Brohan, A., et al. "RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control." CoRL 2023.

**DOI**: 10.48550/arXiv.2307.15818

**Type**: Related

**Delta**:
- Trains vision-language-action models on web data
- Demonstrates transfer of web knowledge to robotics
- Achieves strong generalization to novel objects and instructions

**Claims Affected**: C02, C06

**Relevance**: LC-CA-DP follows similar philosophy of leveraging pre-trained language models.

---

## RW07: Multi-Agent Diffusion Policy

**Paper**: No specific paper yet (emerging direction)

**Type**: Research Gap

**Delta**:
- Current multi-agent policies use independent training
- No explicit coordination mechanism in diffusion-based policies
- Limited work on multi-agent diffusion models for robotics

**Claims Affected**: C04

**Relevance**: LC-CA-DP addresses this gap with constraint-based coordination.

---

## RW08: Constraint-Based Grasping

**Paper**: Various works on grasp planning with constraints

**Type**: Background

**Delta**:
- Extensive literature on grasp quality metrics
- Constraint-aware grasp planning algorithms
- Contact point optimization

**Claims Affected**: C01

**Relevance**: LC-CA-DP integrates these constraint representations into learning.

---

## RW09: Graph Neural Networks for Multi-Agent

**Paper**: Various works on GNN-based multi-agent coordination

**Type**: Background

**Delta**:
- GNNs capture agent relationships
- Message passing enables coordination
- Scalable to many agents

**Claims Affected**: C04

**Relevance**: Constraint encoder uses attention-based aggregation similar to GNNs.

---

## RW10: Curriculum Learning

**Paper**: Bengio, Y., et al. "Curriculum Learning." ICML 2009.

**DOI**: 10.48550/arXiv.1206.6128

**Type**: Method

**Delta**:
- Training from easy to hard examples
- Improves convergence and final performance
- Applicable to various domains

**Claims Affected**: C01, C06

**Relevance**: LC-CA-DP can benefit from curriculum learning for training.

---

## RW11: Behavior Cloning Transformer

**Paper**: Various works on Transformer-based behavior cloning

**Type**: Baseline

**Delta**:
- Uses Transformer architecture for policy learning
- Captures long-range dependencies
- Alternative to diffusion-based policies

**Claims Affected**: C06

**Relevance**: Baseline comparison in benchmark experiments.

---

## RW12: 3D Diffusion Policy

**Paper**: Ze, Y., et al. "3D Diffusion Policy." arXiv 2024.

**DOI**: 10.48550/arXiv.2403.03954

**Type**: Related

**Delta**:
- Extends diffusion policy to 3D point cloud observations
- Demonstrates better spatial understanding
- Applicable to manipulation tasks

**Claims Affected**: C06

**Relevance**: Potential extension of LC-CA-DP to 3D observations.

---

## Dependency Graph

```
RW04 (CLIP) ──────────────────────────────────┐
                                               │
RW03 (FiLM) ───┐                              │
               │                              │
RW01 (Diffusion Policy) ──── RW02 (RoboFactory) ──── LC-CA-DP (Ours)
               │                              │
RW05 (SayCan) ─┘                              │
                                               │
RW06 (RT-2) ──────────────────────────────────┘
```
