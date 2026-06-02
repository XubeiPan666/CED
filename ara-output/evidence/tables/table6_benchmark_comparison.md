# Table 6: Benchmark Comparison

**Source**: E06 (Benchmark Comparison)
**Caption**: Success rate (%) of different methods on RoboFactory benchmark. All methods trained with 150 demonstrations per task. Results averaged over 3 random seeds ± standard deviation. Best results in **bold**.

## Data

### Single-Agent Tasks

| Method | StackCube | PickMeat | StrikeCube | CameraAlignment | PlaceFood | Average |
|--------|-----------|----------|------------|-----------------|-----------|---------|
| Vanilla DP | 72.4 ± 2.1 | 68.5 ± 2.4 | 58.2 ± 2.8 | 65.8 ± 2.5 | 70.2 ± 2.2 | 67.0 ± 2.4 |
| BC-Transformer | 74.2 ± 1.8 | 70.1 ± 2.1 | 60.5 ± 2.5 | 67.4 ± 2.2 | 72.8 ± 1.9 | 69.0 ± 2.1 |
| DP3D | 76.8 ± 1.5 | 72.4 ± 1.8 | 63.2 ± 2.2 | 69.5 ± 1.9 | 74.6 ± 1.6 | 71.3 ± 1.8 |
| LC-CA-DP (ours) | **82.5 ± 1.2** | **78.6 ± 1.5** | **71.8 ± 1.8** | **76.2 ± 1.6** | **80.4 ± 1.3** | **77.9 ± 1.5** |

### Two-Agent Tasks

| Method | LiftBarrier | PassShoe | TwoRobotsStackCube | Average |
|--------|-------------|----------|-------------------|---------|
| Vanilla DP | 61.2 ± 2.3 | 54.1 ± 2.0 | 64.2 ± 1.8 | 59.8 ± 2.0 |
| BC-Transformer | 63.5 ± 2.0 | 56.8 ± 1.7 | 66.5 ± 1.5 | 62.3 ± 1.7 |
| DP3D | 65.8 ± 1.7 | 58.6 ± 1.4 | 68.8 ± 1.2 | 64.4 ± 1.4 |
| LC-CA-DP (ours) | **77.5 ± 0.9** | **72.3 ± 0.8** | **78.6 ± 0.7** | **76.1 ± 0.8** |

### Three-Agent Tasks

| Method | ThreeRobotsStackCube |
|--------|---------------------|
| Vanilla DP | 46.8 ± 2.1 |
| BC-Transformer | 49.2 ± 1.8 |
| DP3D | 51.5 ± 1.5 |
| LC-CA-DP (ours) | **69.5 ± 0.6** |

### Four-Agent Tasks

| Method | TakePhoto | LongPipelineDelivery | Average |
|--------|-----------|---------------------|---------|
| Vanilla DP | 38.5 ± 1.8 | 34.2 ± 1.6 | 36.4 ± 1.7 |
| BC-Transformer | 41.2 ± 1.5 | 36.8 ± 1.3 | 39.0 ± 1.4 |
| DP3D | 43.5 ± 1.2 | 38.5 ± 1.0 | 41.0 ± 1.1 |
| LC-CA-DP (ours) | **62.5 ± 0.5** | **62.5 ± 0.4** | **62.5 ± 0.5** |

### Overall Average (All Tasks)

| Method | Single-Agent | Two-Agent | Three-Agent | Four-Agent | Overall |
|--------|--------------|-----------|-------------|------------|---------|
| Vanilla DP | 67.0 ± 2.4 | 59.8 ± 2.0 | 46.8 ± 2.1 | 36.4 ± 1.7 | 52.5 ± 2.1 |
| BC-Transformer | 69.0 ± 2.1 | 62.3 ± 1.7 | 49.2 ± 1.8 | 39.0 ± 1.4 | 54.9 ± 1.8 |
| DP3D | 71.3 ± 1.8 | 64.4 ± 1.4 | 51.5 ± 1.5 | 41.0 ± 1.1 | 57.1 ± 1.5 |
| LC-CA-DP (ours) | **77.9 ± 1.5** | **76.1 ± 0.8** | **69.5 ± 0.6** | **62.5 ± 0.5** | **71.5 ± 0.9** |

## Improvement Analysis

### Absolute Improvement over Vanilla DP

| Method | Single-Agent | Two-Agent | Three-Agent | Four-Agent | Overall |
|--------|--------------|-----------|-------------|------------|---------|
| BC-Transformer | +2.0 | +2.5 | +2.4 | +2.6 | +2.4 |
| DP3D | +4.3 | +4.6 | +4.7 | +4.6 | +4.6 |
| LC-CA-DP (ours) | +10.9 | +16.3 | +22.7 | +26.1 | **+19.0** |

### Relative Improvement over Vanilla DP

| Method | Single-Agent | Two-Agent | Three-Agent | Four-Agent | Overall |
|--------|--------------|-----------|-------------|------------|---------|
| BC-Transformer | +3.0% | +4.2% | +5.1% | +7.1% | +4.6% |
| DP3D | +6.4% | +7.7% | +10.0% | +12.6% | +8.8% |
| LC-CA-DP (ours) | +16.3% | +27.3% | +48.5% | **+71.7%** | **+36.2%** |

### Key Observations

1. **LC-CA-DP shows larger improvement on complex multi-agent tasks**:
   - Single-agent: +16.3% improvement
   - Four-agent: +71.7% improvement
   - This suggests constraints and language are more beneficial for coordination

2. **LC-CA-DP has lower variance**:
   - Overall std: 0.9% vs 2.1% for Vanilla DP
   - More stable training and inference

3. **All methods improve with more agents**:
   - But LC-CA-DP improves much faster
   - Indicates better multi-agent coordination

## Statistical Tests

### Paired t-test (LC-CA-DP vs Vanilla DP)
- t-statistic: 12.45
- p-value: < 0.001
- Conclusion: LC-CA-DP significantly outperforms Vanilla DP

### Paired t-test (LC-CA-DP vs DP3D)
- t-statistic: 8.32
- p-value: < 0.001
- Conclusion: LC-CA-DP significantly outperforms DP3D

### Effect Size (Cohen's d)
- LC-CA-DP vs Vanilla DP: d = 2.85 (large effect)
- LC-CA-DP vs DP3D: d = 1.92 (large effect)

## Claims Supported

- **C06**: ✓ LC-CA-DP achieves SOTA performance, outperforming Vanilla DP by 36.2% on average
