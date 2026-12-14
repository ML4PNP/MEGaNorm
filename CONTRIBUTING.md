# Contributing to MEGaNorm

Thank you for considering contributing to **MEGaNorm**. We welcome contributions from the community to improve and extend the package.

---

## Ways to Contribute

Contributions can take many forms, including:

* **Bug reports:** If you encounter a bug or unexpected behavior, please [open an issue](https://github.com/ML4PNP/MEGaNorm/issues).
* **Feature requests:** Suggestions for new functionality are welcome and can be proposed through the issue tracker.
* **Code contributions:** Fix bugs, improve existing functionality, or implement new features.
* **Documentation:** Improve or expand the documentation, examples, and tutorials.
* **Testing:** Help develop and improve the automated test suite.

---

## Code of Conduct

All contributors are expected to follow the project's [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Getting Started

1. **Fork the repository** and clone your fork:

   ```bash
   git clone https://github.com/your-username/MEGaNorm.git
   cd MEGaNorm
   ```

2. **Set up a development environment**:

   ```bash
   conda create --name meganorm-dev python=3.12
   conda activate meganorm-dev
   pip install -e ".[dev]"
   ```

3. **Create a new branch** for your contribution:

   ```bash
   git checkout -b feature/my-new-feature
   ```

4. **Make and commit your changes**:

   ```bash
   git add .
   git commit -m "Add feature: my new feature"
   ```

5. **Push the branch to your fork**:

   ```bash
   git push origin feature/my-new-feature
   ```

6. Open a [pull request](https://github.com/ML4PNP/MEGaNorm/pulls) describing the purpose of the changes and any relevant implementation details.

---

## Style Guide

When contributing Python code:

* Follow [PEP 8](https://peps.python.org/pep-0008/) conventions.

* Use [NumPy-style docstrings](https://numpydoc.readthedocs.io/en/latest/format.html).

* Format code using **Black** with the configuration defined in pyproject.toml:

  ```bash
  black .
  ```

* Sort imports using **isort**:

  ```bash
  isort .
  ```

---

## Internal module ownership

Keep user-facing classes and their documentation in `meganorm/API`. Supporting
code belongs to the corresponding private companion:

| Public module | Implementation owner |
| --- | --- |
| `datasets.py` | `_datasets.py`: participant identities and demographic joins |
| `pipeline.py` | `_pipeline.py`: participant processing, cohort aggregation and reports |
| `modeling.py` | `_modeling.py`: data preparation and native model adaptation |
| `executors.py` | `_executors/`: scheduler, checkpoint, extraction, modeling and worker modules |
| `sharing.py` | `meganorm/sharing/`: bundles, transports and publication |

`_provenance.py` owns scientific recipes and compatibility contracts shared by
these workflows. `results.py` keeps its self-contained result containers.
Create another helper module only when it has a distinct responsibility and
multiple consumers; keep single-use helpers beside their caller.

Within `_executors`, `checkpoint.py` owns filesystem state and serialization,
`scheduler.py` owns SLURM communication and participant scheduling, and
`worker.py` owns participant task execution. `extraction.py` and `modeling.py`
compose those services for their respective workflows. Shared infrastructure
must not import these workflow modules to obtain helpers. Constructor imports
used to reconstruct public API objects are separate from this dependency rule.

The small `_detached.py`, `_model_run.py`, `_worker.py` and `_slurm_layout.py`
files are launch bridges for previously saved job scripts. New code uses
`_executors` directly. Checkpoint loading resolves relocated internal types;
do not duplicate their old implementations or change run formats during moves.

Sharing's `_storage.py` owns bounded I/O, safe parser errors and publication
state. It depends only on the sharing errors, not bundle construction or provider
clients. Keep the separate `_hf_upload.py` process boundary and the independent
Hugging Face and Zenodo transports.

---

## Testing

Install MEGaNorm with its development dependencies and run the full test suite
before submitting a pull request:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Tests are organized by package area under `tests/`, with separate markers for
fast unit tests, integration tests, and slow tests. New functionality and bug
fixes should include focused tests where applicable. GitHub Actions runs the
suite excluding ``slow`` tests on pushes and pull requests. Manually dispatch
the Tests workflow to run the HBR workflow and IRASA decomposition checks as well.

Live sharing acceptance is optional and creates public synthetic releases. See
[the acceptance guide](docs/source/sharing_acceptance.rst) for designated
repositories, persistent retry state and separate sandbox opt-in. Ordinary tests
do not publish models.

Run tests from the repository checkout. On native Windows, tests that create
filenames forbidden by Windows or exercise POSIX FreeSurfer shell/executable
fixtures are skipped. Portable path-validation and source-localization unit
tests still run. Use Linux, macOS, or Python inside WSL for the FreeSurfer
shell integration tests.

---

## Building documentation

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs/source docs/build/html
```

---

## Reporting Issues

When reporting a bug, please include enough information to reproduce the problem where possible, including:

* MEGaNorm version
* Python version
* operating system or computing environment
* a minimal example reproducing the problem
* the complete error message or traceback

Please use the [GitHub issue tracker](https://github.com/ML4PNP/MEGaNorm/issues) for bug reports and feature requests.

---

## Thank You

Contributions help improve MEGaNorm and support open and reproducible research in electrophysiological neuroimaging.
