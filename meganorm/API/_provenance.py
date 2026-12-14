"""Portable scientific recipes and separate, private consistency records.

This module captures provenance; it is not a bundle serializer or a privacy
certification for user-supplied scientific labels. Publication validates and
reviews the portable projection independently.
"""

from dataclasses import dataclass, field, replace
from hashlib import sha256
from importlib import metadata
import json
import logging
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from meganorm._version import __version__
from meganorm.utils.IO import Config, infer_device

# Explicit coverage separates local paths from portable scientific settings.
_LOCAL_OUTPUT = frozenset("""
extra_metadata_columns save_segmented_data save_preprocessed_data
take_screenshot_of_coregisteration bem_plot_orientations
save_transformation_FIF_file save_source_localized_epochs save_psds
specparam_res_save_path
""".split())
_INSTALLATION = frozenset({"freesurfer_home", "freesurfer_license"})
_RESOURCES = frozenset({"freesurfer_template_path", "parcellation_annot_fname"})
_SCIENTIFIC = frozenset("""
which_meg_session which_layout analysis_type erp which_sensor
drop_noisy_flat_channel remove_nonfinite_segment_threshold
apply_ica_elbow_detection ica_n_component ica_max_iter ica_method
cutoffFreqLow cutoffFreqHigh resampling_rate digital_filter notch_filter
apply_oversampled_temporal_projection apply_Head_movement_correction
Head_movement_limit_from_mean apply_chpi_filter muscle_activity_thr
muscle_activity_min_length_good muscle_activity_filter_freq
apply_environmental_noise_correction same_environmental_noise_removal
ctf_gradient_comp_level apply_environmental_noise_ssp_with_eroom
apply_environmental_noise_ica_with_ref_meg environmental_noise_ica_with_ref_meg_thr
ica_if_reject_by_annotation environmental_noise_ica_with_ref_meg_method
environmental_noise_ica_with_ref_meg_measure apply_ica auto_ica_corr_thr
rereference_method bad_segment_removal_method mag_var_threshold
grad_var_threshold eeg_var_threshold mag_flat_threshold grad_flat_threshold
eeg_flat_threshold zscore_std_thresh segments_tmin segments_tmax
segments_length segments_overlap autoreject_n_interpolates
autoreject_consensus_percs autoreject_cv autoreject_thresh_method
apply_source_localization apply_empty_room_recording apply_mri_QC
apply_mri_template coregisteration_scale_mode force_new_watershed_bem gcaatlas
SL_source_space SL_conductivity SL_inverse_operator bem_preflood_parameter_space
bem_preflood bem_gcaatlas bem_max_erosion_pct bem_suspect_erosion_pct
bem_max_fine_segmentation_iteration source_space_spacing
source_space_spacing_number source_space_add_dist coregisteration_final_n_iterations
coregisteration_final_nasion_weight covariance_method beamformer_pick_ori
beamformer_weight_norm beamforme_depth inverse_regularization_value apply_morphing
parcellation_parc parcellation_mode psd_method psd_n_overlap psd_n_fft psd_n_per_seg
psd_parametrization_method psd_parametrization_freq_range_low
psd_parametrization_freq_range_high psd_parametrization_peak_threshold
psd_parametrization_peak_width_limits psd_parametrization_min_peak_height
aperiodic_mode irasa_hset lowest_num_of_epochs freq_bands individualized_band_ranges
power_band_ratios_list min_r_squared feature_categories random_state
ica_l_freq ica_h_freq ica_resample_sfreq ica_mode ica_label_threshold
""".split())
_ERP_OUTPUT = frozenset({"save_evokeds", "save_report", "save_figures"})
_ERP_SCIENTIFIC = frozenset(
    {
        "tmin",
        "tmax",
        "baseline",
        "min_trials",
        "bootstrap",
        "bootstrap_n_repeats",
        "components",
    }
)
_COMPONENT_FIELDS = frozenset(
    {
        "conditions",
        "channels",
        "regions",
        "window",
        "polarity",
        "metrics",
        "sensor_type",
    }
)
_EVENT_FIELDS = frozenset(
    {
        "mode",
        "annotation_map",
        "event_id",
        "stim_channel",
        "consecutive",
        "shortest_event",
        "min_duration",
        "initial_event",
    }
)
_MONTAGE_FIELDS = frozenset({"template", "exclude_channels", "supplied_kind"})
_DATASET_OPTIONS = frozenset("""
empty_room_path surfaces_dir event_file_path trans_path pos_path annotation_path
layout_path empty_room_task empty_room_ending event_file_task event_file_ending
event_of_interest pos_file_ending annotaion_task_name annotation_ending
""".split())
_INPUT_KINDS = {
    "empty_room_path": "empty_room_recording",
    "surfaces_dir": "subject_anatomy",
    "event_file_path": "event_file",
    "trans_path": "subject_transform",
    "pos_path": "subject_positions",
    "annotation_path": "recording_annotations",
    "layout_path": "channel_layout",
}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _check_fields(actual, expected):
    if set(actual) != set(expected):
        raise ValueError(
            "Unclassified configuration fields; update the provenance field policy."
        )


@dataclass(frozen=True)
class PipelineRecipe:
    """Immutable portable snapshot; ``to_dict`` returns an independent view."""

    _json: str = field(repr=False)

    @property
    def sha256(self):
        """Digest of scientific definitions and producer runtime, never rows."""
        return sha256(self._json.encode()).hexdigest()

    def to_dict(self):
        """Return only portable settings, profiles, schemas and resource refs."""
        return json.loads(self._json)

    def __repr__(self):
        return f"PipelineRecipe(sha256={self.sha256!r})"


def _resource_identity(path):
    """Hash referenced content, without exposing its root or following links."""
    path = Path(path)
    try:
        if path.is_symlink() or any(
            parent.is_symlink() for parent in path.absolute().parents
        ):
            raise ValueError
        digest = sha256()
        if path.is_file():
            kind = "file"
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
        elif path.is_dir():
            kind = "directory"
            members = sorted(path.rglob("*"))
            if any(member.is_symlink() for member in members):
                raise ValueError
            for member in members:
                if member.is_dir():
                    continue
                if not member.is_file():
                    raise ValueError
                entry = _resource_identity(member)
                if entry["sha256"] is None:
                    raise ValueError
                digest.update(
                    _canonical(
                        [member.relative_to(path).as_posix(), entry["sha256"]]
                    ).encode()
                    + b"\n"
                )
        else:
            raise ValueError
        return {"kind": kind, "sha256": digest.hexdigest(), "status": "captured"}
    except (OSError, ValueError):
        # Do not break an established local workflow for an unverifiable asset.
        # Portable export requires every required resource to be resolved.
        return {"kind": "unresolved", "sha256": None, "status": "unverified"}


def _profile(dataset):
    if set(dataset.options) - _DATASET_OPTIONS:
        raise ValueError(
            "Unclassified dataset options; update the provenance field policy."
        )
    event = dataset.erp_events.model_dump(mode="json") if dataset.erp_events else None
    montage = (
        dataset.erp_montage.model_dump(mode="json") if dataset.erp_montage else None
    )
    if event is not None:
        _check_fields(event, _EVENT_FIELDS)
    if montage is not None:
        _check_fields(montage, _MONTAGE_FIELDS)
    return dict(
        device=dataset.device,
        line_freq=dataset.line_freq,
        erp_events=event,
        erp_montage=montage,
        event_of_interest=dataset.options.get("event_of_interest"),
        required_local_inputs=sorted(
            kind
            for key, kind in _INPUT_KINDS.items()
            if dataset.options.get(key) is not None
        ),
    )


def _runtime():
    versions = {"meganorm": __version__, "python": platform.python_version()}
    for name in (
        "pcntoolkit",
        "numpy",
        "pandas",
        "scipy",
        "mne",
        "specparam",
        "pyrasa",
        "pymc",
        "autoreject",
        "mne-icalabel",
        "dipy",
    ):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _column_digest(series):
    ordered = series.sort_index()
    return sha256(
        pd.util.hash_pandas_object(ordered, index=True).to_numpy().tobytes()
    ).hexdigest()


@dataclass(frozen=True, repr=False)
class _Provenance:
    recipe: PipelineRecipe
    _config_json: str
    _columns: tuple
    _feature_names: tuple
    _dataset_profiles: tuple = ()
    _dataset_roots: tuple = ()
    _participant_keys: frozenset = frozenset()
    _row_profiles: tuple = ()
    _dataset_units: tuple = ()

    def __repr__(self):
        return "<private pipeline provenance>"

    @property
    def config(self):
        """Independent local Config; private paths are not part of recipe."""
        return Config.model_validate_json(self._config_json)

    def validate(self, data, feature_names, columns):
        if tuple(feature_names) != self._feature_names:
            raise ValueError("Feature definitions changed since pipeline extraction.")
        if not data.index.is_unique or not data.columns.is_unique:
            raise ValueError("Pipeline data identity changed since extraction.")
        stored = dict(self._columns)
        for column in columns:
            if column not in data or column not in stored or stored[column] is None:
                raise ValueError("Model inputs lack verified pipeline provenance.")
            if _column_digest(data[column]) != stored[column]:
                raise ValueError(
                    "Model inputs changed since pipeline extraction; rerun the pipeline or fit a plain DataFrame locally."
                )

    def overlaps(self, other):
        """Detect known local participants independently of display ID format."""
        return bool(self._participant_keys & other._participant_keys)

    def subset(self, source, feature_names, index):
        """Derive membership only from verified, unchanged source rows."""
        if set(source.columns) != {name for name, _ in self._columns}:
            raise ValueError("Feature columns changed since pipeline extraction.")
        self.validate(source, feature_names, source.columns)
        data = source.loc[index]
        names = set(data.dataset) if "dataset" in data else dict(self._dataset_roots)
        roots = tuple(pair for pair in self._dataset_roots if pair[0] in names)
        members = {
            (
                row.get("dataset", next(iter(names)) if len(names) == 1 else None),
                str(row.get("source_participant_id", label)),
            )
            for label, row in data.iterrows()
        }
        return replace(
            self,
            _columns=tuple((name, _column_digest(data[name])) for name in data),
            _dataset_profiles=tuple(p for p in self._dataset_profiles if p[0] in names),
            _dataset_roots=roots,
            _participant_keys=_participant_keys(data, roots),
            _row_profiles=tuple(p for p in self._row_profiles if p[:2] in members),
            _dataset_units=tuple(p for p in self._dataset_units if p[0] in names),
        )

    def fitting_keys(self, data, participant_id, ids):
        """Retain only participants actually fitted, using verified physical identity."""
        identity = [
            name
            for name in ("dataset", "source_participant_id", participant_id)
            if name in data
        ]
        self.validate(data, self._feature_names, identity)
        labels = data[participant_id] if participant_id in data else data.index
        selected = data.loc[labels.astype(str).isin(ids)]
        return _participant_keys(selected, self._dataset_roots)

    def units_for(self, columns):
        """Resolve declarations across contributing cohorts without guessing units."""
        result = {}
        for column in columns:
            values = {dict(units).get(column) for _, units in self._dataset_units}
            if len(values) > 1:
                raise ValueError(
                    f"Dataset units are inconsistent or missing for {column!r}."
                )
            result[column] = next(iter(values), None)
        return result


def _participant_keys(data, roots):
    roots = dict(roots)
    keys = set()
    for index, row in data.iterrows():
        name = row.get("dataset", next(iter(roots)) if len(roots) == 1 else None)
        if name in roots:
            source_id = str(row.get("source_participant_id", index))
            keys.add(sha256(_canonical([roots[name], source_id]).encode()).hexdigest())
    return frozenset(keys)


@dataclass(frozen=True, repr=False)
class _FitProvenance:
    """Private source records and the observed, immutable model membership."""

    training: _Provenance | None
    evaluation: _Provenance | None
    roles: tuple
    fitting_keys: frozenset = frozenset()
    known_ids: frozenset = frozenset()
    fitting_ids: frozenset = frozenset()

    def __repr__(self):
        return "<private fit provenance>"


def _known_ids(data, participant_id):
    """Private identifiers used only for local disclosure checks, never export."""
    ids = set(data.index.astype(str))
    for name in (participant_id, "source_participant_id"):
        if name in data:
            ids.update(data[name].astype(str))
    return frozenset(ids)


def _scientific_config(config):
    _check_fields(
        type(config).model_fields,
        _SCIENTIFIC | _LOCAL_OUTPUT | _INSTALLATION | _RESOURCES,
    )
    local = config.model_dump(mode="json")
    scientific = {key: local[key] for key in sorted(_SCIENTIFIC)}
    if scientific["erp"] is not None:
        erp = scientific["erp"]
        _check_fields(erp, _ERP_OUTPUT | _ERP_SCIENTIFIC)
        for component in erp["components"].values():
            _check_fields(component, _COMPONENT_FIELDS)
        scientific["erp"] = {key: erp[key] for key in sorted(_ERP_SCIENTIFIC)}
    for ratio in scientific["power_band_ratios_list"]:
        _check_fields(ratio, {"numerator", "denominator"})
    return scientific


def capture_provenance(config, datasets, data, feature_names, *, manifest=None):
    """Capture scientific definitions separately from local consistency state."""
    local = config.model_dump(mode="json")
    scientific = _scientific_config(config)
    profiles, seen, bindings, row_profiles = [], {}, [], []
    for dataset in datasets:
        records = (
            manifest.loc[manifest.dataset == dataset.name].to_dict("records")
            if manifest is not None
            else [None]
        )
        for row in records:
            profile = _profile(dataset)
            if row is not None and config.which_sensor != "eeg":
                profile["device"] = infer_device(
                    str(row["selected_recording"]),
                    dataset.device,
                    config.which_sensor,
                    logging.getLogger(__name__),
                )
            key = _canonical(profile)
            if key not in seen:
                seen[key] = f"input_{len(profiles) + 1:03d}"
                profiles.append({"id": seen[key], **profile})
            binding = (dataset.name, seen[key])
            if binding not in bindings:
                bindings.append(binding)
            if row is not None:
                row_profiles.append(
                    (dataset.name, str(row["participant_id"]), seen[key])
                )
    resources = {}
    for key in sorted(_RESOURCES):
        active = config.apply_source_localization and (
            key != "freesurfer_template_path" or config.apply_mri_template
        )
        if active and local[key] is not None:
            resources[key] = _resource_identity(local[key])
    document = dict(
        recipe_version=1,
        config=scientific,
        input_profiles=profiles,
        resources=resources,
        feature_names=list(feature_names),
        runtime=_runtime(),
    )
    columns = []
    for name in data:
        try:
            digest = _column_digest(data[name])
        except (TypeError, ValueError):
            digest = None
        columns.append((name, digest))
    roots = tuple((dataset.name, str(dataset.root)) for dataset in datasets)
    return _Provenance(
        PipelineRecipe(_canonical(document)),
        _canonical(local),
        tuple(columns),
        tuple(feature_names),
        tuple(bindings),
        roots,
        _participant_keys(data, roots),
        tuple(row_profiles),
        tuple((d.name, tuple(sorted(d.units.items()))) for d in datasets),
    )


def finish_provenance(snapshot, data, feature_names):
    """Bind completed features to settings captured before processing began."""
    document = snapshot.recipe.to_dict()
    document["feature_names"] = list(feature_names)
    if "dataset" in data:
        if snapshot._row_profiles:
            present = {
                (row.dataset, str(row.get("source_participant_id", index)))
                for index, row in data.iterrows()
            }
            used = {
                profile
                for name, subject, profile in snapshot._row_profiles
                if (name, subject) in present
            }
        else:
            present = set(data.dataset)
            used = {
                profile
                for name, profile in snapshot._dataset_profiles
                if name in present
            }
        document["input_profiles"] = [
            profile for profile in document["input_profiles"] if profile["id"] in used
        ]
    local = json.loads(snapshot._config_json)
    for name, identity in document["resources"].items():
        if _resource_identity(local[name]) != identity:
            document["resources"][name] = dict(
                kind="unresolved", sha256=None, status="changed_during_run"
            )
    columns = []
    for name in data:
        try:
            digest = _column_digest(data[name])
        except (TypeError, ValueError):
            digest = None
        columns.append((name, digest))
    return _Provenance(
        PipelineRecipe(_canonical(document)),
        snapshot._config_json,
        tuple(columns),
        tuple(feature_names),
        snapshot._dataset_profiles,
        snapshot._dataset_roots,
        _participant_keys(data, snapshot._dataset_roots),
        snapshot._row_profiles,
        tuple(
            (name, units)
            for name, units in snapshot._dataset_units
            if "dataset" not in data or name in set(data.dataset)
        ),
    )


class _PipelineCompatibilityError(ValueError):
    """A reference contract failure is fatal even when processing continues."""


def _differences(expected, actual, prefix):
    if isinstance(expected, dict) and isinstance(actual, dict):
        result = []
        for key in sorted(expected.keys() | actual.keys()):
            label = f"{prefix}.{key}"
            if key not in expected or key not in actual:
                result.append(label + " (missing or unexpected)")
            else:
                result.extend(_differences(expected[key], actual[key], label))
        return result
    if expected == actual:
        return []
    if prefix.startswith("runtime."):
        return [f"{prefix} (expected {expected!r}, found {actual!r})"]
    return [prefix]


def _reject_differences(differences):
    if differences:
        raise _PipelineCompatibilityError(
            "Incompatible pipeline recipe: " + "; ".join(differences) + "."
        )


def require_compatible_recipes(expected, actual, *, features=True):
    """Compare scientific settings while allowing site-local mains frequency.

    Ignore only profile identity and line frequency when matching new datasets.
    Captured recipes retain the actual frequency; exact recipe hashes used for
    extraction recovery must still distinguish frequency changes.
    """
    a, b = expected.to_dict(), actual.to_dict()
    profiles = [
        {k: v for k, v in p.items() if k not in {"id", "line_freq"}}
        for p in a.pop("input_profiles")
    ]
    local_profiles = b.pop("input_profiles")
    if not features:
        a.pop("feature_names")
        b.pop("feature_names")
    differences = _differences(a, b, "recipe")
    differences = [d for d in differences if not d.startswith("recipe.runtime.")]
    differences.extend(_differences(a["runtime"], b["runtime"], "runtime"))
    for local in local_profiles:
        candidate = {k: v for k, v in local.items() if k not in {"id", "line_freq"}}
        if candidate not in profiles:
            options = [
                _differences(p, candidate, f"input_profile[{local['id']}]")
                for p in profiles
            ]
            differences.extend(min(options, key=len) if options else ["input_profiles"])
    _reject_differences(differences)


def validate_model_values(frame, numeric, categorical, *, required=None):
    """Check selected measurements without changing rows or encoding categories."""
    required = tuple(numeric) + tuple(categorical) if required is None else required
    if frame.empty or not frame.columns.is_unique or not set(required) <= set(frame):
        raise _PipelineCompatibilityError(
            "Supply unique columns and all covariates, batch labels and measured responses."
        )
    for name in numeric:
        series = frame[name]
        if (
            not pd.api.types.is_numeric_dtype(series)
            or pd.api.types.is_bool_dtype(series)
            or pd.api.types.is_complex_dtype(series)
            or not np.isfinite(series.to_numpy(dtype=float, na_value=np.nan)).all()
        ):
            raise _PipelineCompatibilityError(
                f"Model measurement {name!r} must contain finite real numbers."
            )
    for name in categorical:
        if frame[name].isna().any() or frame[name].astype(str).str.strip().eq("").any():
            raise _PipelineCompatibilityError(
                f"Model batch labels {name!r} must be nonempty."
            )


@dataclass(frozen=True, repr=False)
class _PipelineContract:
    """Model expectations only: no posterior, paths or participant records."""

    recipe: PipelineRecipe
    covariates: tuple
    responses: tuple
    batch_effects: tuple
    participant_id: str
    units: tuple

    def validate_settings(self, config):
        expected = self.recipe.to_dict()
        _reject_differences(
            _differences(expected["config"], _scientific_config(config), "config")
            + _differences(expected["runtime"], _runtime(), "runtime")
        )

    def _check_units(self, units):
        if units != dict(self.units):
            raise _PipelineCompatibilityError(
                "Dataset units must match the fitted measurement units: "
                + ", ".join(
                    name for name, value in self.units if units.get(name) != value
                )
                + "."
            )

    def preflight(self, snapshot, datasets, manifest):
        from ._datasets import attach_metadata, normalize_ids

        require_compatible_recipes(self.recipe, snapshot.recipe, features=False)
        derived = set(self.recipe.to_dict()["feature_names"])
        for dataset in datasets:
            self._check_units(
                {name: dataset.units.get(name) for name in self.covariates}
            )
            local = manifest.loc[manifest.dataset == dataset.name]
            frame, _ = attach_metadata(
                pd.DataFrame(index=local.participant_id), [dataset], local
            )
            frame = normalize_ids(frame, self.participant_id)
            validate_model_values(
                frame,
                [name for name in self.covariates if name not in derived],
                [name for name in self.batch_effects if name not in derived],
            )

    def validate_features(self, frame, names):
        expected = self.recipe.to_dict()["feature_names"]
        if tuple(names) != tuple(expected):
            raise _PipelineCompatibilityError(
                "Incompatible pipeline recipe: feature schema changed."
            )
        validate_model_values(
            frame,
            [name for name in (*self.covariates, *self.responses) if name in expected],
            [name for name in self.batch_effects if name in expected],
        )

    def validate_result(self, result):
        from ._datasets import normalize_ids

        require_compatible_recipes(self.recipe, result.recipe)
        self._check_units(result._provenance.units_for(self.covariates))
        columns = [*self.covariates, *self.responses, *self.batch_effects]
        if self.participant_id in result.data:
            columns.append(self.participant_id)
        result._provenance.validate(result.data, result.feature_names, columns)
        validate_model_values(
            normalize_ids(result.data, self.participant_id),
            (*self.covariates, *self.responses),
            self.batch_effects,
        )
