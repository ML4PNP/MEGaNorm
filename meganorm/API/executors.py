"""Public execution interfaces for inline and detached scientific workflows."""

import re
import shutil
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload
from uuid import uuid4

from ._executors.checkpoint import CoordinationError, SubmissionQuota, Unattempted

__all__ = [
    "Executor",
    "SlurmExecutor",
    "CoordinationError",
    "SubmissionQuota",
    "Unattempted",
]

if TYPE_CHECKING:
    from pandas import DataFrame
    from ._executors.extraction import DetachedRun
    from ._executors.modeling import ModelRun
    from .datasets import Dataset
    from .modeling import NormativeModel
    from .pipeline import Pipeline
    from .results import FeatureDataset


class Executor(ABC):
    """Supply participant results to the pipeline in cohort manifest order."""

    @abstractmethod
    def execute(
        self,
        records: Sequence[dict],
        *,
        worker: Callable,
        config_path: Path,
        temp_dir: Path,
    ) -> AbstractContextManager[Callable[[dict], Path | None]]:
        """Provide a callable that waits for a given manifest record's result.

        Each record identifies one participant and its prepared inputs. Invoke
        the worker with that record, participant_id, config_path and temp_dir.
        The callable returns None for files in temp_dir or an isolated
        attempt's absolute task path for validation and publication. The pipeline requests results in manifest order. Backends
        may run workers concurrently and must clean up outstanding work when
        the context exits early.
        """


class _SerialExecutor(Executor):
    @contextmanager
    def execute(self, records, *, worker, config_path, temp_dir):
        def result_for(info):
            worker(
                info,
                participant_id=info["participant_id"],
                config_path=config_path,
                temp_dir=temp_dir,
            )

        yield result_for


@dataclass(frozen=True)
class SlurmExecutor(Executor):
    """Run sensor-space resting-state participants on a shared SLURM cluster.

    Resources apply to each participant job. max_retries counts additional
    submissions after confirmed node failures, boot failures or preemptions.
    By default cohorts share a round-robin submission queue. Set dataset_wise
    to finish each cohort before submitting the next.
    Submit from a Python environment accessible on the compute nodes.
    """

    partition: str | None = None
    cpus_per_task: int = 1
    memory: str = "8G"
    time: str = "01:00:00"
    max_retries: int = 0
    account: str | None = None
    dataset_wise: bool = False

    def __post_init__(self):
        if type(self.dataset_wise) is not bool:
            raise ValueError("dataset_wise must be a boolean.")
        for name, minimum in (("cpus_per_task", 1), ("max_retries", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        for name, pattern in (
            ("memory", r"[1-9]\d*[KMGT]?"),
            ("time", r"(?:\d+-)?\d+(?::\d{1,2}){0,2}"),
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(pattern, value, re.I):
                raise ValueError(f"Invalid SLURM {name}.")
        for name in ("partition", "account"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str) or not re.fullmatch(r"[\w.,-]+", value)
            ):
                raise ValueError(f"Invalid SLURM {name}.")

    @overload
    def submit(
        self,
        pipeline: "Pipeline",
        datasets: "Dataset | Sequence[Dataset]",
        *,
        coordinator_time: str | None = None,
        overwrite: bool = False,
    ) -> "DetachedRun": ...

    @overload
    def submit(
        self,
        model: "NormativeModel",
        features: "FeatureDataset",
        *,
        responses: Sequence[str],
        batch_size: int = 1,
        test_data: "FeatureDataset | None" = None,
        train_fraction: float | None = 0.8,
        random_state: int = 42,
        verbosity: str = "normal",
        operation: Literal["fit"] = "fit",
    ) -> "ModelRun": ...

    @overload
    def submit(
        self,
        model: "NormativeModel",
        features: "FeatureDataset",
        *,
        operation: Literal["predict", "transfer", "extend"],
        output_dir: str | Path,
        batch_size: int = 1,
        n_synth_samples: int | None = None,
        verbosity: str = "normal",
    ) -> "ModelRun": ...

    @overload
    def submit(
        self,
        model: "NormativeModel",
        design: "DataFrame | None" = None,
        *,
        operation: Literal["simulate"],
        output_dir: str | Path,
        batch_size: int = 1,
        n: int | None = None,
        covariates: dict | None = None,
        batch_effects: dict | None = None,
        groups: Sequence[dict] | None = None,
        responses: Sequence[str] | str | None = None,
        random_state: int | None = None,
        verbosity: str = "normal",
    ) -> "ModelRun": ...

    def submit(self, *args, operation="fit", **kwargs):
        """Submit (pipeline, datasets) for extraction or (model, features) for HBR.

        Extraction accepts coordinator_time and overwrite=False. With overwrite,
        restart the complete extraction in its existing run directory using the
        supplied datasets, including previously completed participants. Inputs
        are validated first; active or unresolved jobs prevent replacement.
        Only managed extraction outputs are replaced, never the parent project.
        Without overwrite, an identical submission reconnects to its run and
        changed settings require open_run().resubmit(datasets=...) or a new
        output directory. Fitting requires responses and
        accepts batch_size, test_data, train_fraction, random_state and verbosity
        ("quiet", "normal", or "debug") for worker console output.
        For a fitted HBR model, operation="predict", "transfer", or "extend"
        accepts features and a new output_dir. All fitted responses are processed
        in batches of at most batch_size IDPs. Extension also accepts
        n_synth_samples. Collection returns PredictionResults for prediction,
        a NormativeModel for transfer/extension, or (model, results) for fitting.
        For simulation, pass operation="simulate", a new output_dir, and the same
        design or cohort arguments as model.simulate(). Collection returns a DataFrame.
        Validation precedes submission. Workers use a snapshot of the model and
        features; later edits to the caller's objects do not change the run.
        All handles can be reopened using the original run output directory.
        """
        from .modeling import NormativeModel
        from .pipeline import Pipeline

        target = args[0] if args else kwargs.get("pipeline", kwargs.get("model"))
        if isinstance(target, Pipeline):
            if operation != "fit":
                raise ValueError(
                    "operation applies only to NormativeModel submissions."
                )
            return self._submit_pipeline(*args, **kwargs)
        if isinstance(target, NormativeModel):
            if operation != "fit":
                from ._executors.modeling import submit_operation

                return submit_operation(self, *args, operation=operation, **kwargs)
            from ._executors.modeling import submit_fit

            return submit_fit(self, *args, **kwargs)
        raise TypeError(
            "submit() expects a Pipeline or NormativeModel as its first argument."
        )

    def _submit_pipeline(
        self, pipeline, datasets, *, coordinator_time=None, overwrite=False
    ):
        from ._executors.extraction import run_slurm

        if type(overwrite) is not bool:
            raise ValueError("overwrite must be a boolean.")
        deadline = (
            self.time
            if coordinator_time is None
            else replace(self, time=coordinator_time).time
        )
        return run_slurm(
            pipeline,
            pipeline._prepare_run(datasets),
            self,
            detached=True,
            coordinator_time=deadline,
            overwrite=overwrite,
        )

    @staticmethod
    def open_run(output_dir):
        """Reopen extraction, fitting, prediction, transfer or extension by directory."""
        from ._executors.extraction import DetachedRun

        root = Path(output_dir).expanduser().resolve()
        if (root / ".meganorm-fit").exists():
            if (root / ".meganorm-slurm" / "current.json").is_file():
                raise ValueError(
                    f"Ambiguous run directory contains both extraction and model checkpoints: {root}"
                )
            from ._executors.modeling import ModelRun

            return ModelRun.open(root)
        return DetachedRun.open(root)

    def check_environment(self):
        for name in ("sbatch", "sacct", "squeue", "scancel"):
            if not shutil.which(name):
                raise RuntimeError(f"SLURM command unavailable: {name}")

    @contextmanager
    def execute(self, records, *, worker, config_path, temp_dir):
        from ._executors.scheduler import _SlurmRun
        from .pipeline import _extract_participant

        if worker is not _extract_participant:
            raise ValueError("SLURM requires the resting-state participant worker.")
        self.check_environment()
        session = _SlurmRun(self, temp_dir.parent / "attempts" / uuid4().hex, False)
        with (
            session.manage_jobs(),
            session.execute(
                records, worker=worker, config_path=config_path, temp_dir=temp_dir
            ) as result_for,
        ):
            yield result_for
