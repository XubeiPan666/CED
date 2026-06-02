# Algorithm

## Mathematical Formulation

### Problem Setup

Given:
- Observation space $\mathcal{O} = \mathcal{O}_{vis} \times \mathcal{O}_{state}$ (visual + state)
- Constraint space $\mathcal{C} = \mathcal{C}_{cp} \times \mathcal{C}_{fp} \times \mathcal{C}_{tp}$ (contact, functional, target)
- Language space $\mathcal{L}$ (natural language descriptions)
- Action space $\mathcal{A} = \mathbb{R}^{N \times T \times d_a}$ (N agents, T timesteps, d_a action dim)

Learn policy $\pi_\theta: \mathcal{O} \times \mathcal{C} \times \mathcal{L} \rightarrow \mathcal{A}$

### Diffusion Process

**Forward Process** (adding noise):
$$q(a^{(t)} | a^{(t-1)}) = \mathcal{N}(a^{(t)}; \sqrt{1-\beta_t} a^{(t-1)}, \beta_t \mathbf{I})$$

$$q(a^{(t)} | a^{(0)}) = \mathcal{N}(a^{(t)}; \sqrt{\bar{\alpha}_t} a^{(0)}, (1-\bar{\alpha}_t) \mathbf{I})$$

where $\alpha_t = 1 - \beta_t$, $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$

**Reverse Process** (denoising):
$$p_\theta(a^{(t-1)} | a^{(t)}, o, c, l) = \mathcal{N}(a^{(t-1)}; \mu_\theta(a^{(t)}, t, o, c, l), \sigma_t^2 \mathbf{I})$$

### Conditioning Mechanism

**Observation Encoding**:
$$h_{obs} = \text{ResNet18}(o_{vis}) \in \mathbb{R}^{B \times T_{obs} \times 512}$$

**Constraint Encoding**:
$$h_{con} = \text{ConstraintEncoder}(c) \in \mathbb{R}^{B \times 128}$$

$$h_{con} = \text{Agg}(\{\text{MLP}(c_i)\}_{i=1}^{N_c})$$

where Agg is attention-weighted aggregation:
$$h_{con} = \sum_{i=1}^{N_c} \alpha_i \cdot \text{MLP}(c_i)$$
$$\alpha_i = \text{softmax}(\text{MLP}_q(h_{obs}) \cdot \text{MLP}_k(c_i)^T / \sqrt{d})$$

**Language Encoding**:
$$h_{lang} = \text{Projection}(\text{CLIP}(l)) \in \mathbb{R}^{B \times 128}$$

**Feature Fusion**:
$$h_{fused} = \text{Linear}([h_{obs}^{pool}; h_{con}; h_{lang}]) \in \mathbb{R}^{B \times 768}$$

### CA-FiLM Modulation

For each residual block at scale $s$ in the UNet:
$$\gamma_s, \beta_s = \text{Split}(\text{Linear}_s(h_{fused}))$$
$$\text{CA-FiLM}(x_s) = \gamma_s \odot x_s + \beta_s$$

where:
- $\gamma_s \in \mathbb{R}^{C_s}$: scale parameters
- $\beta_s \in \mathbb{R}^{C_s}$: bias parameters
- $x_s \in \mathbb{R}^{B \times C_s \times T}$: intermediate features

### Training Objective

**Main Loss** (action prediction):
$$\mathcal{L}_{main} = \mathbb{E}_{t, a^{(0)}, \epsilon} \left[ \| \epsilon - \epsilon_\theta(a^{(t)}, t, o, c, l) \|^2 \right]$$

**Auxiliary Loss** (constraint prediction):
$$\mathcal{L}_{aux} = \text{MSE}(\hat{h}_{con}, h_{con}) + \lambda_{cls} \cdot \text{BCE}(\hat{c}_{type}, c_{type})$$

**Total Loss**:
$$\mathcal{L} = \mathcal{L}_{main} + \lambda_{aux} \mathcal{L}_{aux}$$

## Pseudocode

### Algorithm 1: LC-CA-DP Training

```
Algorithm 1: LC-CA-DP Training
Input: Dataset D = {(o_i, a_i, c_i, l_i)}_{i=1}^N
Output: Trained policy π_θ

1: Initialize:
   - Visual Encoder f_vis (ResNet18, pretrained)
   - Constraint Encoder f_con (MLP + Attention)
   - Language Encoder f_lang (CLIP, frozen)
   - Feature Fusion F_fuse (Linear)
   - Conditional UNet with CA-FiLM ε_θ
   - DDPM Scheduler S

2: for epoch = 1 to num_epochs do
3:   for batch in D do
4:     // Encode inputs
5:     h_vis = f_vis(batch.obs)                    // (B, T_obs, 512)
6:     h_con = f_con(batch.constraint, h_vis)      // (B, 128)
7:     h_lang = f_lang(batch.language)              // (B, 128)
8:     
9:     // Fuse features
10:    h_fused = F_fuse([h_vis.pool(), h_con, h_lang])  // (B, 768)
11:    
12:    // Sample noise and timestep
13:    ε ~ N(0, I)
14:    t ~ Uniform(1, T)
15:    
16:    // Forward diffusion
17:    a^(t) = √ᾱ_t · a^(0) + √(1-ᾱ_t) · ε
18:    
19:    // Predict noise with CA-FiLM conditioning
19:    ε̂ = ε_θ(a^(t), t, h_fused)  // CA-FiLM modulates intermediate features
20:    
21:    // Compute losses
22:    L_main = MSE(ε̂, ε)
23:    L_aux = AuxiliaryLoss(ĥ_con, h_con)
24:    L = L_main + λ_aux · L_aux
25:    
26:    // Update parameters
27:    θ ← θ - η · ∇_θ L
28:  end for
29: end for
30: return π_θ
```

### Algorithm 2: LC-CA-DP Inference

```
Algorithm 2: LC-CA-DP Inference
Input: Policy π_θ, observation o, constraint c, language l
Output: Action sequence a

1: // Encode inputs (same as training)
2: h_vis = f_vis(o)
3: h_con = f_con(c, h_vis)
4: h_lang = f_lang(l)
5: h_fused = F_fuse([h_vis.pool(), h_con, h_lang])

6: // Initialize with random noise
7: a^(T) ~ N(0, I)

8: // Iterative denoising
9: for t = T, T-1, ..., 1 do
10:   ε̂ = ε_θ(a^(t), t, h_fused)
11:   a^(t-1) = S.step(ε̂, t, a^(t))  // DDPM update
12: end for

13: // Extract actions for each agent
14: a = a^(0)
15: for i = 1 to N_agents do
16:   a_i = a[:, :, i*d_a:(i+1)*d_a]
17: end for

18: return {a_1, a_2, ..., a_N}
```

### Algorithm 3: Constraint Encoder

```
Algorithm 3: Constraint Encoder
Input: Constraint annotation c = {contact_points, functional_points, target_pose}
Output: Constraint feature h_con

1: // Encode each constraint type
2: h_cp = []
3: for each contact_point cp_i in contact_points do
4:   h_cp_i = MLP_cp(Flatten(cp_i))  // 4x4 → 16 → 64 → 128
5:   h_cp.append(h_cp_i)
6: end for

7: h_fp = []
8: for each functional_point fp_i in functional_points do
9:   h_fp_i = MLP_fp(Flatten(fp_i))
10:  h_fp.append(h_fp_i)
11: end for

12: h_tp = MLP_tp(Flatten(target_pose))

13: // Attention-weighted aggregation
14: h_all = Concat(h_cp, h_fp, h_tp)  // (N_total, 128)
15: 
16: // Use visual features as query for attention
17: q = MLP_q(h_vis_pool)  // (B, 128)
18: k = MLP_k(h_all)        // (N_total, 128)
19: v = h_all                // (N_total, 128)
20: 
21: α = softmax(q · k^T / √128)  // (B, N_total)
22: h_con = α · v                 // (B, 128)

23: return h_con
```

### Algorithm 4: Multi-Agent Constraint Coordination

```
Algorithm 4: Multi-Agent Constraint Coordination
Input: Per-agent constraints {c_1, ..., c_N}, observations {o_1, ..., o_N}
Output: Joint constraint representation C_joint

1: // Encode individual constraints
2: h_con_i = ConstraintEncoder(c_i, o_i) for each agent i

3: // Inter-agent attention for coordination
4: H = Stack(h_con_1, ..., h_con_N)  // (N, 128)
5: 
6: // Self-attention across agents
7: Q = Linear_Q(H)  // (N, 128)
8: K = Linear_K(H)  // (N, 128)
9: V = Linear_V(H)  // (N, 128)
10: 
11: A = softmax(Q · K^T / √128)  // (N, N)
12: H_coord = A · V + H           // (N, 128) with residual
13: 
14: // Aggregate to joint representation
15: C_joint = MeanPool(H_coord)  // (128,)

16: return C_joint
```

## Complexity Analysis

### Time Complexity
- **Visual Encoder**: O(B · T_obs · C · H · W) for ResNet18
- **Constraint Encoder**: O(B · N_c · d^2) for MLP + Attention
- **Language Encoder**: O(B · L · d^2) for CLIP
- **UNet + CA-FiLM**: O(B · T · d^2 · S) for S denoising steps
- **Total**: O(B · (T_obs · C · H · W + N_c · d^2 + T · d^2 · S))

### Space Complexity
- **Model Parameters**: ~50M (ResNet18) + 2M (Constraint Encoder) + 10M (CLIP) + 20M (UNet) ≈ 82M
- **Activations**: O(B · T · d) for UNet intermediate features
- **Total**: ~2GB GPU memory for batch_size=64

### Inference Time
- **Per-sample**: ~50ms (10 denoising steps × 5ms/step)
- **Batch of 64**: ~200ms (parallelized)
- **Real-time capable**: Yes (>10 Hz)
