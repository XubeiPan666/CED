# Environment Configuration

## Python Environment

### Python Version
- **Required**: Python 3.8+
- **Recommended**: Python 3.10
- **Tested**: Python 3.10.12

### Virtual Environment
```bash
# Create virtual environment
python -m venv lc_ca_dp_env
source lc_ca_dp_env/bin/activate  # Linux/Mac
# or
lc_ca_dp_env\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Dependencies

### Core Dependencies
```
torch>=2.0.0
torchvision>=0.15.0
diffusers>=0.21.0
transformers>=4.30.0
einops>=0.6.0
hydra-core>=1.3.0
omegaconf>=2.3.0
numpy>=1.24.0
scipy>=1.10.0
```

### Robotics Dependencies
```
mani_skill>=2.0.0
sapien>=3.0.0
mplib>=0.1.0
transforms3d>=0.4.1
trimesh>=3.20.0
```

### Language Model Dependencies
```
clip @ git+https://github.com/openai/CLIP.git
# or
open-clip-torch>=2.20.0
```

### Data Processing
```
zarr>=2.14.0
h5py>=3.8.0
numba>=0.57.0
opencv-python>=4.7.0
pillow>=9.5.0
```

### Training Utilities
```
wandb>=0.15.0
tensorboard>=2.13.0
tqdm>=4.65.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

### Development Dependencies
```
pytest>=7.3.0
black>=23.3.0
isort>=5.12.0
mypy>=1.3.0
flake8>=6.0.0
```

## Hardware Requirements

### Minimum Requirements
- **GPU**: NVIDIA GPU with 8GB VRAM (e.g., RTX 3070)
- **RAM**: 16GB
- **Storage**: 50GB free space

### Recommended Requirements
- **GPU**: NVIDIA A100 80GB or RTX 4090 24GB
- **RAM**: 32GB
- **Storage**: 100GB free space (SSD recommended)

### Multi-GPU Setup
- **Supported**: Yes, via PyTorch DDP
- **Recommended**: 2-4 GPUs for faster training
- **Configuration**: Set `CUDA_VISIBLE_DEVICES` environment variable

## Framework Versions

### PyTorch Configuration
```python
# Recommended PyTorch installation
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Verify installation
import torch
print(torch.__version__)  # Should be >= 2.0.0
print(torch.cuda.is_available())  # Should be True
print(torch.cuda.get_device_name(0))  # Should show GPU name
```

### Diffusers Configuration
```python
# Recommended diffusers version for DDPM scheduler
pip install diffusers==0.21.0

# Verify scheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
scheduler = DDPMScheduler(num_train_timesteps=100)
```

### CLIP Configuration
```python
# Install CLIP
pip install git+https://github.com/openai/CLIP.git

# Verify CLIP
import clip
model, preprocess = clip.load("ViT-B/32", device="cpu")
```

## RoboFactory Setup

### Repository Setup
```bash
# Clone RoboFactory
git clone https://github.com/MARS-EAI/RoboFactory.git
cd RoboFactory

# Install in development mode
pip install -e .
```

### Asset Download
```bash
# Download 3D assets
python robofactory/script/download_assets.py

# Verify assets
ls robofactory/assets/
```

### ManiSkill Setup
```bash
# Install ManiSkill
pip install mani_skill==2.5.0

# Verify installation
python -c "import mani_skill; print(mani_skill.__version__)"
```

## Random Seeds

### Training Seeds
```python
# Main training seed
SEED = 42

# Set seeds for reproducibility
import torch
import numpy as np
import random

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)

# For DataLoader workers
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

g = torch.Generator()
g.manual_seed(SEED)
```

### Evaluation Seeds
```python
# Evaluation seeds (100 different seeds)
EVAL_SEEDS = list(range(1000, 1100))  # 1000 to 1099

# Data collection seeds
DATA_SEEDS = list(range(0, 150))  # 0 to 149
```

## Environment Variables

### Required Environment Variables
```bash
# CUDA settings
export CUDA_VISIBLE_DEVICES=0  # or 0,1,2,3 for multi-GPU

# RoboFactory paths
export ROBOFACTORY_ROOT=/path/to/RoboFactory
export ROBOFACTORY_ASSETS=$ROBOFACTORY_ROOT/robofactory/assets

# Data paths
export DATA_ROOT=/path/to/data
export CHECKPOINT_ROOT=/path/to/checkpoints

# WandB (optional)
export WANDB_API_KEY=your_api_key
export WANDB_PROJECT=lc-ca-dp
```

### Optional Environment Variables
```bash
# Debugging
export DEBUG=1
export TORCH_LOGS="+dynamo"
export CUDA_LAUNCH_BLOCKING=1

# Performance
export TORCH_BACKENDS_CUDNN_BENCHMARK=1
export OMP_NUM_THREADS=4

# Logging
export LOG_LEVEL=INFO
export TENSORBOARD_LOG_DIR=/path/to/tensorboard
```

## Directory Structure

```
project_root/
├── robofactory/              # RoboFactory package
│   ├── tasks/                # Task environments
│   ├── planner/              # Motion planner
│   ├── policy/               # Policy implementations
│   │   └── Diffusion-Policy/ # Diffusion Policy code
│   └── utils/                # Utilities
├── src/                      # LC-CA-DP implementation
│   ├── execution/            # Core modules
│   ├── configs/              # Configuration files
│   └── tests/                # Unit tests
├── data/                     # Data directory
│   ├── zarr/                 # Zarr datasets
│   ├── pkl/                  # PKL intermediate files
│   └── h5/                   # H5 raw data
├── checkpoints/              # Model checkpoints
├── logs/                     # Training logs
└── configs/                  # Hydra configs
    ├── train.yaml            # Training config
    ├── eval.yaml             # Evaluation config
    └── task/                 # Task-specific configs
```

## Troubleshooting

### Common Issues

#### CUDA Out of Memory
```bash
# Reduce batch size
batch_size: 32  # or 16

# Enable gradient accumulation
gradient_accumulation: 2

# Use mixed precision
mixed_precision: true
```

#### CLIP Import Error
```bash
# Reinstall CLIP
pip uninstall clip
pip install git+https://github.com/openai/CLIP.git
```

#### ManiSkill Version Conflict
```bash
# Check ManiSkill version
pip show mani_skill

# Install specific version
pip install mani_skill==2.5.0
```

#### Diffusers Scheduler Error
```bash
# Check diffusers version
pip show diffusers

# Install compatible version
pip install diffusers==0.21.0
```

### Performance Optimization

#### GPU Memory Optimization
```python
# Enable gradient checkpointing
model.gradient_checkpointing_enable()

# Use mixed precision training
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()

# Clear cache periodically
torch.cuda.empty_cache()
```

#### Data Loading Optimization
```python
# Increase DataLoader workers
DataLoader(..., num_workers=4, pin_memory=True)

# Use persistent workers
DataLoader(..., persistent_workers=True)

# Prefetch next batch
DataLoader(..., prefetch_factor=2)
```
