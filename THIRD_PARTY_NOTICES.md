# Third-party notices

This repository contains project-authored source and documentation. It does
not bundle pretrained weights, datasets, generated feature caches, model
checkpoints, or vendored third-party source.

The implementation uses third-party packages installed through the Python
dependency manifests. Their names and declared versions are in `pyproject.toml`
and `uv.lock`. Their licenses and notices remain governed by their respective
distributions. Direct dependencies include PyTorch, torchvision, NumPy,
SciPy, scikit-learn, Matplotlib, Pillow, tqdm, OpenCLIP, fvcore, and ipykernel.
Development tools include pytest, pytest-cov, Ruff, mypy, and typing stubs.

The dataset loaders can obtain CIFAR-10, CIFAR-100, EuroSAT, and CUB-200-2011
from their upstream providers. Model loaders can obtain pretrained weights
from the providers described in `code/model_provenance.json`. This project
does not redistribute those inputs. Users must review each provider's current
terms and obtain the data and weights from the provider.

No third-party source files or external datasets are copied into this source
tree. If a future change vendors material or adds a dependency with required
attribution text, add its complete applicable notice here before distribution.
