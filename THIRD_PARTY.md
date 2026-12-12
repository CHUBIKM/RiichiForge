# Third-party software and data

The comparison uses [MahJax 0.3.4](https://github.com/nissymori/mahjax/tree/18fe6c787d5b29934683bdd7a48b627e1ed02e2f) by the MahJax authors. Its [Apache-2.0 license](https://github.com/nissymori/mahjax/blob/18fe6c787d5b29934683bdd7a48b627e1ed02e2f/LICENSE) applies to the upstream project. The [download script](bench/gpu/pin_mahjax.sh) checks the archive digest. Upstream sources, model weights, full game traces and CUDA libraries are excluded from this preview.

The [measurement files](bench/results/2026-12-12) contain timings, configuration, counts and verification digests from the paired experiments. A digest identifies the corresponding file or tensor. It does not reconstruct a game or a trained model.

The native extension builds with CMake, scikit-build-core and pybind11. Python uses NumPy, with PyTorch for training, Triton and NVIDIA CUDA for accelerated paths, and JAX for the upstream benchmark. These dependencies are installed separately under their respective licenses.

## Preview status

RiichiForge is a source preview. The project license and copyright notice are pending maintainer confirmation. Third-party licenses cover their respective projects.
