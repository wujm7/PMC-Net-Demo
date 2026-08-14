# PMC-Net Demo

This repository accompanies the manuscript *PMC-Net: Projection-Mediated Coupling of Wavelet and Complex-Polar Proposals for Accelerated MRI Reconstruction*.

## Current availability

The public demo contains the dataset interface, selected reusable support components, the runnable SwinIR-style RSTB trunk used by the wavelet branch (`models/swinir.py`), and the paper-level configuration needed to understand the experimental pipeline. The central PMC-Net architecture, its dual-proposal coupling code, the training and evaluation entry points, pretrained checkpoints, and experimental data are withheld while the manuscript is under review.

The complete source code and trained models will be released after the manuscript is accepted.

## Public SwinIR trunk

`models.swinir.SwinIR` is a self-contained residual Swin Transformer trunk. It uses the manuscript defaults of 36 channels, five RSTB layers, six attention heads, and an 8-by-8 window, while allowing these settings to be changed at initialization.

```python
import torch
from models import SwinIR

backbone = SwinIR(img_size=64, embed_dim=36, depth=5, num_heads=6, window_size=8)
features = backbone(torch.randn(1, 36, 64, 64))
```

The input height and width must be divisible by `window_size`. This public class is the transformer trunk only; it is not a standalone PMC-Net reconstruction model.

## Data

No MRI data or trained weights are distributed in this repository. Please obtain fastMRI, IXI, and SKM-TEA from their respective providers and comply with their terms of use.

## Paper configuration

The settings reported in the manuscript are recorded in `configs/pmc_net_paper_settings.yaml`. They are provided for reference only and cannot instantiate the withheld PMC-Net module.

## Contact

Please contact the corresponding authors through the manuscript for questions about the current demo release.
