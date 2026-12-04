"""Small result containers; mutating a table does not update saved files."""

from dataclasses import dataclass, field
import copy
from numbers import Real
from pathlib import Path
from typing import Any
import pandas as pd
from meganorm.sharing.versions import RuntimeVersions


@dataclass
class PredictionResults:
    """Aligned local predictions and z-scores, excluded from sharing bundles."""

    predictions: pd.DataFrame
    z_scores: pd.DataFrame
    participant_index: tuple[object, ...]


@dataclass
class FeatureDataset:
    """Extracted features, participant metadata, processing outcomes and paths."""

    data: pd.DataFrame
    feature_names: tuple[str, ...]
    manifest: pd.DataFrame
    processing: pd.DataFrame
    summary: dict
    output_dir: Path
    paths: dict[str, Path]
    _provenance: Any = field(default=None, repr=False)

    @property
    def recipe(self):
        """Immutable portable processing recipe, or None for local-only tables."""
        return self._provenance.recipe if self._provenance is not None else None

    @property
    def units(self):
        """Captured measurement units; generated IDPs are defined by the recipe."""
        return self._provenance.units_for(self.data.columns) if self._provenance else {}

    def to_dataframe(self):
        """Return an independent copy for analysis or filtering."""
        return self.data.copy(deep=True)

    def train_test_split(self, *, train_fraction=0.8, stratify=None, random_state=42):
        """Split extracted participants while retaining verified provenance.

        Return independent training and test FeatureDatasets in source row order.
        ``stratify`` names categorical columns, normally the fitted model's
        ``batch_effects``. Their joint groups must support the requested split.
        No rows are dropped and no transformations are learned. Repeated rows
        for the same known participant must be resolved before splitting.

        The subset tables and summaries describe selected participants; paths
        still refer to the original extraction files, which are not rewritten.
        """
        from sklearn.model_selection import train_test_split

        if (
            isinstance(train_fraction, bool)
            or not isinstance(train_fraction, Real)
            or not 0 < train_fraction < 1
        ):
            raise ValueError("train_fraction must be between zero and one.")
        if self._provenance is None:
            raise ValueError("Splitting requires captured pipeline provenance.")
        record = self._provenance
        # Validate before deriving a new provenance record or choosing rows.
        record.subset(self.data, self.feature_names, self.data.index)
        if len(record._participant_keys) != len(self.data):
            raise ValueError(
                "Splitting requires one row per known participant; resolve repeated recordings first."
            )
        if isinstance(stratify, str):
            raise ValueError("stratify must be a sequence of categorical column names.")
        columns = tuple(stratify) if stratify is not None else ()
        if any(not isinstance(c, str) or c not in self.data for c in columns) or len(
            set(columns)
        ) != len(columns):
            raise ValueError("stratify must name distinct existing columns.")
        labels = None
        if columns:
            values = self.data.loc[:, list(columns)]
            if (
                values.isna().any().any()
                or values.astype(str).apply(lambda s: s.str.strip().eq("")).any().any()
            ):
                raise ValueError("Stratification labels must be present and nonempty.")
            labels = pd.factorize(pd.MultiIndex.from_frame(values.astype(str)))[0]
        try:
            train, test = train_test_split(
                range(len(self.data)),
                train_size=float(train_fraction),
                stratify=labels,
                random_state=random_state,
            )
        except ValueError as error:
            raise ValueError(
                "Cannot split these participants with the requested fraction, strata and random_state; each stratum needs enough participants."
            ) from error
        train_data, test_data = (self.data.iloc[sorted(rows)] for rows in (train, test))
        for name in columns:
            if not set(test_data[name].astype(str)) <= set(
                train_data[name].astype(str)
            ):
                raise ValueError(
                    "Test batch labels must be represented in the training subset."
                )

        def subset(data, role):
            def rows(table):
                if table.empty:
                    return copy.deepcopy(table)
                ids = (
                    table["participant_id"]
                    if "participant_id" in table
                    else table.index
                )
                return table.loc[pd.Index(ids).isin(data.index)].map(copy.deepcopy)

            summary = dict(
                analysis_type=self.summary.get("analysis_type", "rest"),
                subset=role,
                participants=len(data),
                source_participants=len(self.data),
                train_fraction=float(train_fraction),
                stratify=list(columns),
                random_state=random_state,
                datasets=(
                    {str(k): int(v) for k, v in data.groupby("dataset").size().items()}
                    if "dataset" in data
                    else {}
                ),
            )
            return type(self)(
                data.copy(deep=True),
                self.feature_names,
                rows(self.manifest),
                rows(self.processing),
                summary,
                self.output_dir,
                copy.deepcopy(self.paths),
                record.subset(self.data, self.feature_names, data.index),
            )

        return subset(train_data, "train"), subset(test_data, "test")

    def load_erp(self, participant_id):
        """Load a participant's saved ERP without repeating processing.

        Parameters
        ----------
        participant_id : str
            Exact identifier in this result's participant manifest.

        Returns
        -------
        ERPResult
            Saved features, QC, averages and optional bootstrap summaries.
            Individual epochs are not stored and ``epochs`` is None.

        Raises
        ------
        ValueError
            If this is not an ERP run, the identifier is invalid, or saved
            metadata are inconsistent.
        KeyError
            If the identifier is absent from the manifest.
        FileNotFoundError
            If required files are absent, including when ``save_evokeds=False``
            or participant processing failed.
        """
        from meganorm.utils.erp import validate_erp_subject_id
        from meganorm.utils.erp_outputs import load_erp_result

        validate_erp_subject_id(participant_id)
        if self.summary.get("analysis_type") != "erp":
            raise ValueError("This result is not an ERP run.")
        if participant_id not in set(self.manifest.participant_id):
            raise KeyError(participant_id)
        if "participant_output_dir" in self.manifest:
            directory = self.manifest.loc[
                self.manifest.participant_id == participant_id, "participant_output_dir"
            ].iloc[0]
            return load_erp_result(directory)
        return load_erp_result(self.output_dir / "participants" / participant_id)

    def plot_erp(self, participant_id, *, channels=None, show=False):
        """Load and plot a participant's saved ERP and measurements.

        Parameters
        ----------
        participant_id : str
            Exact participant identifier in the manifest.
        channels : sequence of str or None, optional
            Unique sensor names in display order. By default use component
            sensors, falling back to sensors in the available averages.
        show : bool, default=False
            Display the figure through Matplotlib.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure owned by the caller; close it when finished.
        axes : numpy.ndarray
            One-dimensional array with one axis per requested sensor.

        Notes
        -----
        Uses saved original IDPs for annotations and saved bootstrap ranges
        for uncertainty shading. No measurements are recalculated. Requires
        saved evoked files; see :meth:`load_erp` for loading errors.
        """
        return self.load_erp(participant_id).plot(channels=channels, show=show)


@dataclass
class NormativeResults:
    """Fitted PCNtoolkit model and label-aligned held-out results."""

    model: Any
    train: Any
    test: Any
    responses: tuple[str, ...]
    predictions: pd.DataFrame | None
    z_scores: pd.DataFrame | None
    metrics: pd.DataFrame | None
    participants: pd.DataFrame
    output_dir: Path
    paths: dict[str, Path]
    summary: dict
    training_runtime: RuntimeVersions | None = None
    _provenance: Any = field(default=None, repr=False)

    @property
    def recipe(self):
        """Portable recipe retained from the fitted FeatureDataset, when present."""
        return self._provenance.recipe if self._provenance is not None else None
