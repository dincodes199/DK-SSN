# DK-SSN: Data-Curvature Driven K-Stage Semi-Smooth Newton Unrolling for Image Denoising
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

# The DK-SNN Denoiser
<p align="center">
  <img src="figs/NET.jpg" width="500"/>
</p>

# Results
<p align="center">
  <img src="figs/psnr.png" width="300"/>
</p>
