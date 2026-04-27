# DK-SSN: Data-Curvature Driven K-Stage Semi-Smooth Newton Unrolling for Image Denoising
[paper IEEE](https://ieeexplore.ieee.org/document/11478992)
# Abstract
Image denoising under additive white Gaussian
noise (AWGN) is a classical inverse problem, in which the noise
variance directly determines the curvature of the data fidelity
term. However, most modern deep denoisers are trained without
explicitly modeling this noise–curvature relationship. As a result,
they must implicitly relearn it from the data, leading to large,
overparameterized, and less interpretable models. We propose
DK-SSN, a K-stage Semi-Smooth Newton (SSN) network for
AWGN denoising with explicit noise-level guidance. From a
variational model, we derive a noise-aware SSN update in which
the noise level directly controls the data terms and curvature
gating. This is achieved through a compact, unrolled design
with lightweight convolutions and spectral refinement. Despite
having only 0.38M parameters, DK-SSN achieves state-of-theart
performance among lightweight AWGN denoisers and stays
competitive with larger models such as DRUNet. The results
demonstrate that an SSN with explicit noise statistics provides
an efficient and interpretable alternative to heavy data-driven
models, supporting both known and estimated noise levels.

# DK-SNN Denoiser
<p align="center">
  <img src="figs/NET.jpg" width="500"/>
</p>

# Results
<p align="center">
  <img src="figs/psnr.png" width="300"/>
</p>

# Citation
```bibtex
@INPROCEEDINGS{11478992,
  author={Kumar, Koyyada Dinesh and Phogat, Sourav and Sahoo, Sujit Kumar},
  booktitle={2026 National Conference on Communications (NCC)}, 
  title={Dk-SSN: Data-Curvature Driven K-Stage Semi-Smooth Newton Unrolling for Image Denoising}, 
  year={2026},
  volume={},
  number={},
  pages={204-208},
  keywords={Feeds;Collaborative filtering;Filtering theory;Filters;Filtering;Protocols;HTTP;Plugs;Connectors;Convolutional neural networks;Image denoising;additive white Gaussian noise (AWGN);semi-smooth Newton;optimization unrolling;noise-level guidance},
  doi={10.1109/NCC68160.2026.11478992}}
```
