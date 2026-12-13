# Source preview and third-party material

## Project status

RiichiForge v0.6.0 is a **source preview**. The maintainer has not selected a project license. This release adds no new license grant. The licenses of dependencies apply to their respective projects. [Citation metadata](CITATION.cff) identifies the software version.

## Comparison software

The baseline uses [MahJax 0.3.4](https://github.com/nissymori/mahjax/tree/18fe6c787d5b29934683bdd7a48b627e1ed02e2f) by the MahJax authors, distributed under [Apache-2.0](https://github.com/nissymori/mahjax/blob/18fe6c787d5b29934683bdd7a48b627e1ed02e2f/LICENSE). The [setup script](bench/gpu/pin_mahjax.sh) verifies the upstream archive. JAX and Optax implement the reference learner in our benchmark harness. The comparisons and conclusions are ours.

The native extension builds with CMake, scikit-build-core and pybind11. Python uses NumPy. Training and GPU paths use PyTorch, Triton, and NVIDIA drivers and CUDA libraries. The [short Transformer kernels](docs/transformer-learner.md) follow the arithmetic order of PyTorch SDPA and LayerNorm on the tested GPU. See [CUTLASS](https://github.com/NVIDIA/cutlass) and [PyTorch](https://github.com/pytorch/pytorch) for the respective projects. The release does not bundle upstream runtimes, model weights or the MahJax checkout.

## Tenhou

The replay and policy studies use the [hhim8826/tenhou-houou-mjai dataset](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai), derived from Tenhou game logs. See the [source terms](https://tenhou.net/sc/raw/) and the [dataset notice](https://huggingface.co/datasets/hhim8826/tenhou-houou-mjai#source-and-terms) before obtaining or using any data. The original platform and data providers retain their rights.

The [public records](bench/results) contain aggregate counts, timing samples, configuration and verification digests. We exclude raw logs, game indices, player names, private wall and action tensors, and trained checkpoints. [Recomputing the tables](docs/performance.md) does not require access to these private materials. Rerunning GPU experiments does.
