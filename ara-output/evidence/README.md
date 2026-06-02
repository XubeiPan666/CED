# Evidence Index

This directory contains evidence files supporting the research claims in LC-CA-DP.

## Tables

| File | Description | Claims Supported |
|------|-------------|------------------|
| [table1_sample_efficiency.md](tables/table1_sample_efficiency.md) | Sample efficiency comparison across training sizes | C01 |
| [table2_zero_shot_generalization.md](tables/table2_zero_shot_generalization.md) | Zero-shot generalization to novel tasks | C02 |
| [table3_architecture_ablation.md](tables/table3_architecture_ablation.md) | Ablation study on conditioning methods | C03 |
| [table4_multi_agent_coordination.md](tables/table4_multi_agent_coordination.md) | Multi-agent coordination analysis | C04 |
| [table5_auxiliary_task_ablation.md](tables/table5_auxiliary_task_ablation.md) | Auxiliary task contribution analysis | C05 |
| [table6_benchmark_comparison.md](tables/table6_benchmark_comparison.md) | Comparison with existing methods | C06 |
| [table7_alignment_analysis.md](tables/table7_alignment_analysis.md) | Language-constraint alignment analysis | C07 |
| [table8_hyperparameter_sensitivity.md](tables/table8_hyperparameter_sensitivity.md) | Hyperparameter sensitivity analysis | H01-H12 |

## Figures

| File | Description | Claims Supported |
|------|-------------|------------------|
| [figure1_sample_efficiency_curve.md](figures/figure1_sample_efficiency_curve.md) | Success rate vs. number of demonstrations | C01 |
| [figure2_zero_shot_performance.md](figures/figure2_zero_shot_performance.md) | Zero-shot performance across tasks | C02 |
| [figure3_attention_visualization.md](figures/figure3_attention_visualization.md) | CA-FiLM attention pattern visualization | C03 |
| [figure4_coordination_patterns.md](figures/figure4_coordination_patterns.md) | Multi-agent coordination patterns | C04 |
| [figure5_training_curves.md](figures/figure5_training_curves.md) | Training loss convergence curves | C01, C03 |
| [figure6_language_alignment.md](figures/figure6_language_alignment.md) | Language-constraint alignment visualization | C07 |

## Evidence Format

Each evidence file contains:
1. **Source**: Original table/figure identifier
2. **Caption**: Description of the evidence
3. **Data**: Exact numerical values (never rounded)
4. **Analysis**: Interpretation of the evidence
5. **Claims**: Which claims this evidence supports

## Usage Notes

- All numerical values are exact (not rounded)
- Evidence files preserve original source identifiers
- Derived subsets are clearly labeled
- Statistical measures (mean, std, p-values) are included where applicable
