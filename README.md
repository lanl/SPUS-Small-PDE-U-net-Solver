# SPUS: Small PDE U-Net Solver

SPUS is a lightweight residual U-Net foundation model for solving partial differential equations (PDEs), released by Los Alamos National Laboratory (LANL). It is designed as a compact unified neural operator that can be pretrained across PDE systems and then fine-tuned for a target PDE.

The released 36M-parameter checkpoint is available on [Hugging Face](https://huggingface.co/siddik-lanl/spus-pde-unet-36m).

- **Checkpoint:** [siddik-lanl/spus-pde-unet-36m](https://huggingface.co/siddik-lanl/spus-pde-unet-36m)

## Overview

Most PDE foundation models use large transformer architectures that have substantial parameter and computational requirements. SPUS instead uses a residual convolutional U-Net, providing a parameter-efficient alternative for PDE foundation modeling.

The model is pretrained autoregressively: given a field at one time step, it predicts the field at the next time step. This one-step formulation mirrors a numerical time integrator and supports autoregressive rollouts at inference time. The released 36M model was pretrained on Compressible Euler data from the [PDEgym benchmark](https://arxiv.org/pdf/2405.19101).

## Released model

| Model | Parameters | Pretraining data | Checkpoint |
| --- | ---: | --- | --- |
| SPUS 36M | 36.1M | Compressible Euler | [Hugging Face](https://huggingface.co/siddik-lanl/spus-pde-unet-36m) |

The model uses five input and five output channels. For use with another PDE system, fine-tune the pretrained model on data from the target system; see the [paper](https://arxiv.org/abs/2510.01370) for the downstream evaluation protocol.

## Architecture

The 36M checkpoint uses `Unet2D` from [`model.py`](model.py), a residual U-Net with strided-convolution downsampling, transposed-convolution upsampling, GELU activations, and skip connections.

| Hyperparameter | Value |
| --- | --- |
| `final_insize` | 5 |
| `final_out_dim` | 5 |
| `hidden_channels` | 32 |
| `n_blocks` | 2 |
| `ch_mults` | `(1, 2, 2, 4)` |
| `act_fn` | GELU |
| Total parameters | approximately 36M |

## Installation

Clone this repository and install PyTorch and the Hugging Face Hub client in your Python environment. Install the PyTorch build appropriate for your CPU or CUDA system from the [official PyTorch instructions](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/lanl/SPUS-Small-PDE-U-net-Solver.git
cd SPUS-Small-PDE-U-net-Solver
pip install huggingface_hub safetensors
```

## Load the pretrained checkpoint

The checkpoint weights are stored on Hugging Face, while this repository supplies the `Unet2D` implementation. Define a small wrapper that enables Hugging Face loading:

```python
import torch
from huggingface_hub import PyTorchModelHubMixin

from model import Unet2D


class SPUSUnet2D(Unet2D, PyTorchModelHubMixin):
    pass


model = SPUSUnet2D.from_pretrained("siddik-lanl/spus-pde-unet-36m")
model.eval()
```

## Run one prediction step

The model expects an input with shape `(batch, 1, channels, H, W)`. The singleton dimension is removed inside `Unet2D.forward()`. For the released model, `channels=5`; the output shape is `(batch, 5, H, W)`.

```python
x = torch.randn(1, 1, 5, 128, 128)

with torch.no_grad():
    next_state = model(x)

print(next_state.shape)  # torch.Size([1, 5, 128, 128])
```

To generate a rollout, feed the predicted state back to the model after restoring the singleton input dimension.

```python
state = x
rollout = []

with torch.no_grad():
    for _ in range(20):
        next_state = model(state)
        rollout.append(next_state)
        state = next_state.unsqueeze(1)
```

## Citation

If you use SPUS, please cite:

```bibtex
@article{siddik2025spus,
  title={SPUS: A Lightweight and Parameter-Efficient Foundation Model for PDEs},
  author={Siddik, Abu Bucker and Oyen, Diane and Most, Alexander and Kucer, Michal and Biswas, Ayan},
  journal={arXiv preprint arXiv:2510.01370},
  year={2025}
}

@inproceedings{siddik2026generalizable,
  title={Generalizable PDE Learning with Pretrained Convolutional U-Net Architecture},
  author={Siddik, Abu Bucker and Oyen, Diane and Most, Alexander and Kucer, Michal and DeBardeleben, Nathan A and Lawrence, Earl and Biswas, Ayan},
  booktitle={2026 25th International Conference on Machine Learning and Applications (ICMLA)},
  pages={1059--1064},
  year={2026},
  organization={IEEE}
}
```

## License and copyright

Released under the [BSD-3-Clause License](LICENSE).

Copyright 2026. Triad National Security, LLC. All rights reserved.

This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S. Department of Energy / National Nuclear Security Administration. All rights in the program are reserved by Triad National Security, LLC, and the U.S. Department of Energy / National Nuclear Security Administration.

The Government is granted for itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare derivative works, distribute copies to the public, perform publicly and display publicly, and to permit others to do so.

O# (O5089)

## Contact

For questions about the model or paper, contact Abu Bucker Siddik at [siddik@lanl.gov](mailto:siddik@lanl.gov).
