"""Participant execution for the MEGaNorm pipeline."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path


class Executor(ABC):
    """Run participant workers for one preflighted cohort at a time."""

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
