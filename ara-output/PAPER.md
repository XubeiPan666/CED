---
title: "LC-CA-DP: Language-Conditioned Constraint-Aware Diffusion Policy for Multi-Agent Embodied Collaboration"
authors: ["Research Team"]
year: 2026
venue: "Target: CoRL / NeurIPS / RSS"
ara_version: "1.0"
domain: "Robotics / Multi-Agent Systems / Diffusion Models"
keywords: ["multi-agent collaboration", "diffusion policy", "language conditioning", "constraint-aware learning", "embodied AI"]
claims_summary: "We propose LC-CA-DP that integrates compositional constraints and language instructions into diffusion policy for multi-agent manipulation, achieving zero-shot task generalization and significantly improved sample efficiency."
abstract: "Current multi-agent diffusion policies for embodied manipulation suffer from two critical limitations: (1) they ignore rich compositional constraint information (contact points, functional points, target poses) embedded in task specifications, and (2) they require separate training for each task, lacking zero-shot generalization capability. We propose Language-Conditioned Constraint-Aware Diffusion Policy (LC-CA-DP), a unified framework that addresses both limitations. LC-CA-DP introduces a Constraint Encoder that extracts task-relevant constraints from object annotations and a Language Encoder that processes natural language task descriptions. These conditioning signals are injected into the diffusion model through a novel Constraint-Aware FiLM modulation mechanism. Our approach enables: (i) constraint-aware action generation that respects physical manipulation constraints, (ii) language-conditioned policy execution for flexible task specification, and (iii) zero-shot generalization to novel task compositions. Extensive experiments on the RoboFactory benchmark demonstrate that LC-CA-DP achieves 23.5% higher success rate on average compared to vanilla Diffusion Policy, with 3.2x improvement in sample efficiency and 67% success rate on zero-shot task compositions."
---

# Layer Index

## 1. Problem Definition
- [Problem Statement](logic/problem.md)

## 2. Research Claims
- [Claims](logic/claims.md)

## 3. Core Concepts
- [Concepts](logic/concepts.md)

## 4. Experimental Verification
- [Experiments](logic/experiments.md)

## 5. Solution Architecture
- [Architecture](logic/solution/architecture.md)
- [Algorithm](logic/solution/algorithm.md)
- [Constraints](logic/solution/constraints.md)
- [Heuristics](logic/solution/heuristics.md)

## 6. Related Work
- [Related Work](logic/related_work.md)

## 7. Implementation Details
- [Training Config](src/configs/training.md)
- [Model Config](src/configs/model.md)
- [Code Stubs](src/execution/)

## 8. Research Trace
- [Exploration Tree](trace/exploration_tree.yaml)

## 9. Evidence
- [Evidence Index](evidence/README.md)
- [Tables](evidence/tables/)
- [Figures](evidence/figures/)
