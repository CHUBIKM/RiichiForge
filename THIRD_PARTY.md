# Third-party software and data

[MIT license](LICENSE) · [Notices for binary distributors](NOTICE) · [Tenhou data use / 天凤牌谱使用说明](docs/data-usage.md)

The MIT license covers RiichiForge's original software and accompanying documentation. Third-party code, fonts, datasets and external models retain their own terms. Project names identify the implementations and rules studied. The benchmarks and conclusions are those of RiichiForge.

## Comparisons and interoperability

| Project | Relationship to RiichiForge |
|---|---|
| [MahJax 0.3.4](https://github.com/nissymori/mahjax/tree/18fe6c787d5b29934683bdd7a48b627e1ed02e2f) · [Apache-2.0](https://github.com/nissymori/mahjax/blob/18fe6c787d5b29934683bdd7a48b627e1ed02e2f/LICENSE) | The [setup script](bench/gpu/pin_mahjax.sh) obtains and verifies a separate checkout. The benchmarks call MahJax, including a [runtime substitution of the random deal provider](bench/tenhou/upstream.py) for matched replay. The release excludes the checkout. |
| [JAX](https://github.com/jax-ml/jax/blob/main/LICENSE) and [Optax](https://github.com/google-deepmind/optax/blob/main/LICENSE) | External dependencies of the [reference PPO implementation](bench/rules/online.py) written for these comparisons. |
| [Mortal / libriichi](https://github.com/Equim-chan/Mortal/blob/0cff2b52982be5b1163aa9a62fb01f03ce91e0d2/libriichi/Cargo.toml) · [AGPL-3.0-or-later](https://github.com/Equim-chan/Mortal/blob/0cff2b52982be5b1163aa9a62fb01f03ce91e0d2/LICENSE) | The optional [MJAI adapter](python/mahjong/rl/mjai_linear.py) reads events and calls methods on externally supplied referee state. The engine runs without libriichi. This release includes neither the referee nor Mortal weights. Review the AGPL for any combined distribution or network deployment involving that software. |
| [CUTLASS FastF32](https://github.com/NVIDIA/cutlass/blob/v3.9.2/include/cutlass/gemm/warp/mma_tensor_op_fast_f32.h) and [PyTorch LayerNorm](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu) | Numerical references for [short Transformer kernels](python/mahjong/rl/models/short_ops.cu). The [experiment](docs/transformer-learner.md) describes the arithmetic and reduction order. The referenced source files are external. |

## Build and runtime

- [CMake](https://cmake.org/licensing/) and [scikit-build-core](https://github.com/scikit-build/scikit-build-core) build the package. The native extensions use [pybind11](https://github.com/pybind/pybind11) headers. Its BSD-3-Clause notice is reproduced in [NOTICE](NOTICE) and packaged with the extensions.
- [NumPy](https://numpy.org/doc/stable/license.html) supports the Python interface. The learning and GPU paths use [PyTorch](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE), [Triton](https://github.com/triton-lang/triton) and NVIDIA GPU drivers and [CUDA libraries](https://docs.nvidia.com/cuda/eula/), including NVRTC. The project does not ship these runtimes.
- The optional [log preparation script](bench/tenhou/prepare.py) reads local files with [PyArrow](https://arrow.apache.org/docs/python/) and optionally [orjson](https://github.com/ijl/orjson). [pytest](https://docs.pytest.org/) runs the Python tests.
- The [XeLaTeX sources](bench/rules/latex/style.tex) use [TeX Gyre](https://ctan.org/pkg/tex-gyre) and [Latin Modern](https://ctan.org/pkg/lm) under the GUST Font License, and [Fandol](https://ctan.org/pkg/fandol) under the GPL with its font embedding exception. Reports embed font subsets. No standalone fonts are bundled.

When redistributing a wheel or container, check the actual libraries and headers used in that build and include their applicable notices. The source archive and a locally assembled runtime may have different contents.

## Tenhou

The [synthetic self-play experiments](bench/open_bc/README.md) use simulated deals and newly fitted policies. Their [earlier control](bench/heuristic/README.md) calls the separately installed MahJax rule-based player.

The [data use statement](docs/data-usage.md) covers the source, replay cohort, behavioral cloning, held-out inference and online self-play. The project license grants no rights to Tenhou game records or third-party models.

## 中文说明

MIT 适用于 RiichiForge 的原创软件及配套文档。上表列出对照引擎、可选裁判适配器、数值参考和构建依赖。第三方软件、字体、牌谱和外部模型各自适用原条款。分发原生扩展时请保留 [pybind11 声明](NOTICE)。如整合或部署 libriichi，请另行核对其 AGPL 条款。有关人类牌谱的研究用途与发布范围，见[天凤牌谱使用说明](docs/data-usage.md)。
