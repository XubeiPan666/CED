# Core Concepts

## Concept 1: Compositional Constraints

**Notation**: $\mathcal{C} = \{c_{cp}, c_{fp}, c_{tp}\}$

**Definition**: Compositional constraints are structured specifications that define how objects should be manipulated. They consist of three types:
- **Contact Point Constraints** ($c_{cp}$): Pre-annotated grasp poses on object surfaces, specified as 4x4 transformation matrices in object-local coordinates
- **Functional Point Constraints** ($c_{fp}$): Operation points that define how objects should be used (e.g., where to press, where to insert)
- **Target Pose Constraints** ($c_{tp}$): Goal poses for object placement

**Boundary Conditions**:
- Constraints are object-specific and defined in annotation JSON files
- Constraints assume rigid body objects with stable grasps
- Constraints may not capture all task-relevant information (e.g., force requirements)

**Related Concepts**: Task Specification, Grasp Planning, Motion Planning

---

## Concept 2: Constraint-Aware FiLM Modulation (CA-FiLM)

**Notation**: $\text{CA-FiLM}(x, c) = \gamma(c) \odot x + \beta(c)$

**Definition**: CA-FiLM is a conditioning mechanism that modulates intermediate features in the diffusion UNet using constraint features. For each residual block:
- Constraint features $c$ are projected to scale $\gamma$ and bias $\beta$ parameters
- These parameters modulate the feature maps $x$ element-wise
- Modulation is applied at multiple scales (down, mid, up) of the UNet

**Boundary Conditions**:
- Constraint features must be encoded to appropriate dimensions
- Modulation strength is learned, not fixed
- May cause training instability if constraint features are noisy

**Related Concepts**: FiLM conditioning, Feature-wise modulation, Conditional generation

---

## Concept 3: Language-Constraint Alignment

**Notation**: $\phi: \mathcal{L} \rightarrow \mathcal{C}$

**Definition**: Language-constraint alignment is the mapping from natural language task descriptions to constraint configurations. This mapping is learned implicitly through end-to-end training:
- Language encoder extracts semantic embeddings from instructions
- Constraint encoder extracts structural features from annotations
- The model learns to align these representations through the action prediction objective

**Boundary Conditions**:
- Requires paired (language, constraint) training data
- Alignment quality depends on language specificity
- May not capture fine-grained constraint details from vague instructions

**Related Concepts**: Vision-Language Models, Semantic Grounding, Cross-modal Learning

---

## Concept 4: Multi-Agent Constraint Coordination

**Notation**: $\mathcal{C}_{joint} = f(\{c_i\}_{i=1}^N, \{o_i\}_{i=1}^N)$

**Definition**: Multi-agent constraint coordination is the process of generating synchronized actions that satisfy both individual and joint constraints:
- Each agent has individual constraints (grasp points, local tasks)
- Joint constraints define inter-agent relationships (collision avoidance, synchronized grasping)
- A shared constraint representation enables implicit coordination

**Boundary Conditions**:
- Assumes centralized training with decentralized execution
- Coordination quality depends on communication bandwidth
- May not scale to very large agent numbers (>10)

**Related Concepts**: Multi-Agent Systems, Cooperative AI, Decentralized Execution

---

## Concept 5: Zero-Shot Task Composition

**Notation**: $\pi(o, c_{new}, l_{new})$ where $(c_{new}, l_{new}) \notin \mathcal{D}_{train}$

**Definition**: Zero-shot task composition is the ability to perform novel tasks specified by unseen combinations of language instructions and constraints:
- Base tasks provide skill primitives (grasp, place, lift, pass)
- Novel tasks are compositions of these primitives
- Language provides the compositional interface

**Boundary Conditions**:
- Novel tasks must be expressible as compositions of learned primitives
- Performance degrades for tasks requiring entirely new skills
- Compositionality is limited by the constraint representation

**Related Concepts**: Compositional Generalization, Transfer Learning, Meta-Learning

---

## Concept 6: Diffusion Policy

**Notation**: $\pi_\theta(a|o) = \int p_\theta(a^{(0:T)}|o) da^{(1:T)}$

**Definition**: Diffusion Policy is a generative policy that models action distributions through iterative denoising:
- Forward process: Add noise to action trajectories
- Reverse process: Denoise to generate clean actions
- Conditioning: Observation features guide the denoising process

**Boundary Conditions**:
- Requires many denoising steps for high-quality samples
- Computationally expensive at inference time
- Mode collapse possible with insufficient training data

**Related Concepts**: Diffusion Models, Score Matching, Generative Policies

---

## Concept 7: Hierarchical Conditioning

**Notation**: $h = [h_{obs}; h_{con}; h_{lang}]$

**Definition**: Hierarchical conditioning is the multi-level injection of different information types into the policy:
- Observation conditioning ($h_{obs}$): Visual and state features
- Constraint conditioning ($h_{con}$): Structural task constraints
- Language conditioning ($h_{lang}$): Semantic task descriptions

These are combined and injected at different scales of the UNet architecture.

**Boundary Conditions**:
- Different conditioning types may have different optimal injection points
- Feature fusion strategy affects performance
- Computational overhead increases with more conditioning sources

**Related Concepts**: Multi-modal Learning, Feature Fusion, Conditional Generation

---

## Concept 8: Sample Efficiency

**Notation**: $N_{50\%}$ = number of demonstrations to achieve 50% success rate

**Definition**: Sample efficiency measures how quickly a policy learns from demonstrations:
- Lower $N_{50\%}$ indicates better sample efficiency
- Constraint-aware policies should achieve lower $N_{50\%}$ by leveraging prior knowledge
- Measured by success rate vs. number of demonstrations curves

**Boundary Conditions**:
- Depends on task complexity and demonstration quality
- May trade off with final performance
- Different metrics may give different rankings

**Related Concepts**: Imitation Learning, Few-Shot Learning, Data Efficiency
