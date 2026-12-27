<!--
SPDX-FileCopyrightText: 2024-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: Apache-2.0
-->

# Deep Learning Toolkit

<!-- NOTE: github badges work with private repos -->
<!--
[![CI](https://github.com/johannrudi/deep-learning-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/johannrudi/deep-learning-toolkit/actions/workflows/ci.yml)
-->
<!-- NOTE: shields.io badges work *only* with public repos -->
[![CI](https://img.shields.io/github/actions/workflow/status/johannrudi/deep-learning-toolkit/ci.yml?style=for-the-badge&label=CI)](https://github.com/johannrudi/deep-learning-toolkit/actions/workflows/ci.yml)

Reusable [PyTorch] building blocks for artificial intelligence & scientific machine learning: networks, losses, training loops, and utilities.

The *Deep Learning Toolkit* is a Python library of reusable [PyTorch] components for artificial intelligence and scientific machine learning. It is designed to be composed into research codes (not a standalone application) and accelerate development of such codes.

The package provides:

- **Network architectures**: multilayer perceptrons with residual and attention blocks, 1D and 2D convolutional networks, UNets, 1D transformers with patch embeddings, autoencoders, and more.
- **Training and optimization**: epoch- and batch-level training loops with checkpointing and validation hooks, distributed training, GAN training loops, and multi-stage learning rate schedulers.
- **Supporting components**: loss functions, evaluation metrics, plotting helpers, and configuration management.

Network modules share a consistent activation-aware parameter initialization scheme, and training routines return structured logs of per-epoch and per-batch loss statistics.

---

## Installing the `deep-learning-toolkit`

### Requirements

- Python version `>=3.11`

### Runtime dependencies

- `flow-matching` version `>=1.0.10,<2`
- `matplotlib` version `>=3,<4`
- `prettytable` version `>=3,<4`
- `pyyaml` version `>=6,<7`
- **`torch` version `>=2.11,<3`**
- `torch-kde` version `>=0.1.5`
- `tqdm` version `>=4,<5`
- `typer` version `>=0.27`

### Install commands using `pip`

```sh
pip install deep-learning-toolkit
```

---

## Importing and using `dlk`

To use the toolkit, import its modules in your Python code like this:

```py
from dlk.nets.mlp import MLPNet
from dlk.opt.train import train_epochs

# load your data
...

# create the model
net = MLPNet(input_size=784, output_size=10)

# train the model
train_epochs(n_epochs=100, net=net, dataloader=..., optimizer=..., loss_fn=...)

# evaluate on your data
...
```

---

## Architecture

### Neural network architectures &rarr; `src/dlk/nets/`

- `mlp.py`: Multilayer Perceptron (MLPNet, MLPNet_MultIn, MLPResNet with residual and attention blocks)
- `autoencoder.py`: Generic autoencoder wrapper for encoder/decoder pairs
- `conv1d.py`, `conv2d.py`: 1D/2D convolutional networks and UNet components (Downsample, Upsample)
- `unet.py`: Complete UNet implementations (older UNet1D/UNet2D and newer UNetXd_2025 architecture)
- `transformer1d.py`: 1D transformer networks with patch embeddings and multi-head attention
- `efficientnet1d.py`: EfficientNet architecture

#### Network initialization

All network modules follow a consistent pattern:

- Constructor calls `self.init_parameters()` at the end
- `init_parameters()` uses Xavier initialization with gain calculated from activation functions
- Utility functions `_get_gain()` and `_set_init_parameters()` handle activation-aware initialization

### Training and optimization &rarr; `src/dlk/opt/`

- `train.py`: Training loops (`train_epochs`, `train_batches`) with checkpointing and validation hooks
- `train_gan.py`: GAN-specific training loops
- `monitor.py`: Per-batch/per-epoch training log (`TrainLog`) construction, Welford mean/std, and cross-rank summary statistics
- `scheduler.py`: Learning rate schedulers (multi-stage: linear warmup, constant, cosine annealing)

#### Logging of the training progress

Training functions return a detailed logging dictionary (`TrainLog`, built by `src/dlk/opt/monitor.py`) containing:

- Per-epoch loss statistics (`loss_mean`, `loss_std`), and per-epoch `time_step_mean`/`time_step_std`, one value per epoch
- Raw per-epoch `time_step` tensors (one per epoch, from each epoch's batch-level log) collected in the `time_step` list, for pooling across epochs in `summary`
- Per-epoch wall-clock time in `time_epoch`, one value per epoch, covering the whole epoch body (checkpoint save, validation, batch training, LR-scheduler step, logging)
- Total training time in `time_train`
- A `summary` dictionary of cross-epoch, cross-rank combined statistics, built by `monitor.epoch_finalize` once at the end of training: `time_epoch_first` (a `{n, mean, std, median, min, max}` dictionary for the first epoch, across ranks), and, when `n_epochs > 1`, `time_epoch_rest`, `time_step`, and `samples_per_sec` (each the same kind of dictionary, pooling epochs `1..N-1`, since the first epoch carries one-time overhead such as dataloader worker spin-up, cudnn autotune, or `torch.compile` warm-up). These are distinct from the per-epoch `time_step_mean`/`time_step_std` arrays above, which keep their original per-epoch meaning. Under DDP, `median` is the mean of each rank's local median, an approximation noted in the training log; `mean`/`std`/`min`/`max` combine exactly across ranks.
- Checkpointing saves model and optimizer states at specified intervals

### Additional components of the package

- `src/dlk/mgmt/`: Management of configuration parameter loading/saving, logging, etc.
- `src/dlk/loss/`: Loss functions
- `src/dlk/metrics/`: Metrics for evaluating trained nets

---

## Development

### Set up a development environment

Obtain a clone of the [Deep Learning Toolkit git repository]. This project is managed with [uv]. The development dependencies are declared as a *dependency group*, so they are installed by `uv` instead of `pip`:

```sh
uv sync
```

This creates `.venv` from the pinned versions in `uv.lock` and installs the default `dev` group, which covers formatting, linting, and testing.

#### Select a PyTorch build

By default, `torch` resolves from PyPI, which serves CUDA-enabled wheels on Linux and CPU-only wheels on macOS and Windows. To choose a specific build, enable one of the accelerator dependency groups, for example the CPU-only one:

```sh
uv sync --group cpu
```

The available groups are `cpu`, `cu126`, `cu128`, `cu130`, `cu132`, and `xpu` (Intel GPUs). Each points `torch` at the matching [PyTorch index], and the default `dev` group is still installed alongside it.

The groups are declared as mutually exclusive, so enable at most one; combining them, including via `uv sync --all-groups`, is rejected. Dependency groups are not published in the package metadata, so `pip install deep-learning-toolkit` is unaffected by this configuration.

After changing dependencies in `pyproject.toml`, refresh and commit the lock file:

```sh
uv lock
```

Continuous integration runs with `UV_LOCKED=1`, so a stale `uv.lock` fails the build. It also syncs the `cpu` group, which keeps the CUDA wheels out of the runner.

### Commands for development

All make targets run their tools through `uv run --no-sync`:

- `make check`: run all code checks without modifying files; it runs three targets (`format-check`, `lint-check`, `type-check`)
- `make format-fix` and `make lint-fix`: format code and fix lint errors (where possible), respectively
- `make license-check`: run `reuse lint` to check the SPDX copyright and license headers of all files
- `make test`: run `pytest`
- `make testq`: run `pytest --quiet`
- `make testv`: run `pytest --verbose`
- `make testvv`: run `pytest --verbose --capture=no`

Select tests with `TESTS="<files or node ids>"` and pass extra `pytest` options with `PYTEST_FLAGS`, for example `make test TESTS=tests/test_mode.py PYTEST_FLAGS=-x`.

### Building a distribution

```sh
make build
```

### Style

This project uses the conventions of the [Google Python Style Guide].

---

## Releases

Every released version is listed in [`CHANGELOG.md`], each entry summarizing what changed. Those notes add the per-commit changelog and the changed files of the release.

## Citing

Citation metadata is provided in [`CITATION.cff`], which GitHub renders under "Cite this repository". Releases are archived on [Zenodo], which mints a DOI for each version.

## License

Licensed under the [Apache License 2.0]. Images are licensed under CC-BY-4.0. Examples adapted from other projects keep the license of their source. The license texts are in [`LICENSES/`].

Every file carries its copyright and license as an SPDX header, a `.license` file, or an entry in `REUSE.toml`, following the [REUSE specification].

<!-- REFERENCES -->

[Deep Learning Toolkit git repository]: https://github.com/johannrudi/deep-learning-toolkit/
[Apache License 2.0]: https://github.com/johannrudi/deep-learning-toolkit/blob/main/LICENSE
[`CHANGELOG.md`]: https://github.com/johannrudi/deep-learning-toolkit/blob/main/CHANGELOG.md
[`CITATION.cff`]: https://github.com/johannrudi/deep-learning-toolkit/blob/main/CITATION.cff
[`LICENSES/`]: https://github.com/johannrudi/deep-learning-toolkit/tree/main/LICENSES
 
[Google Python Style Guide]: https://google.github.io/styleguide/pyguide.html
[PyTorch]: https://pytorch.org/
[PyTorch index]: https://pytorch.org/get-started/locally/
[REUSE specification]: https://reuse.software/spec/
[uv]: https://docs.astral.sh/uv/
[Zenodo]: https://doi.org/10.5281/zenodo.21345884
