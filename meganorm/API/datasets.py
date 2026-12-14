"""Dataset descriptions for the local scientific workflow."""

from pathlib import Path
import glob
from collections.abc import Mapping
import pandas as pd
from meganorm.utils.IO import _participant_directories, merge_datasets_with_glob
from meganorm.utils.erp import ERPEventSpec, ERPMontageSettings
from ._metadata import DEFAULT_ID_COLUMN, resolve_id_column

_PATH_OPTIONS = {
    "empty_room_path",
    "surfaces_dir",
    "event_file_path",
    "trans_path",
    "pos_path",
    "annotation_path",
    "layout_path",
}
_OPTIONS = _PATH_OPTIONS | {
    "empty_room_task",
    "empty_room_ending",
    "event_file_task",
    "event_file_ending",
    "event_of_interest",
    "pos_file_ending",
    "annotaion_task_name",
    "annotation_ending",
}


def _path(value, root=None):
    path = Path(value).expanduser()
    if root is not None and not path.is_absolute():
        path = root / path
    path = path.resolve()
    if any(character in str(path) for character in "*?[]"):
        raise ValueError(
            "Paths containing glob characters '*', '?', '[' or ']' are incompatible with recording discovery."
        )
    return path


class _NoRecordingsFound(ValueError):
    """Discovery found no participants with matching recordings."""


class Dataset:
    """Describe one dataset; discovery retains every matching session candidate.

    Relative demographic and auxiliary paths are resolved against root. Device
    and line frequency follow the existing processing engine's inference rules.
    Participant-specific auxiliary directories use the exact recording folder IDs.
    participant_id_column names the demographics column containing participant
    identifiers (default "participant_id"); it is not an individual identifier.
    The former participant_id keyword is accepted with a deprecation warning
    for one release. Do not supply both column keywords.
    Optional units maps demographic measurement columns to unit labels (for
    example {"age": "years"}); generated IDPs require no manual declaration.
    """

    def __init__(
        self,
        *,
        name: str,
        root: str | Path,
        task: str,
        extension: str,
        demographics: str | Path | None = None,
        participant_id_column: str = DEFAULT_ID_COLUMN,
        device: str | None = None,
        line_freq: int | None = 50,
        options: Mapping[str, object] | None = None,
        erp_events: ERPEventSpec | Mapping | None = None,
        erp_montage: ERPMontageSettings | Mapping | None = None,
        units: Mapping[str, str] | None = None,
        participant_id: str | None = None,
    ):
        participant_id = resolve_id_column(participant_id_column, participant_id)
        for label, value in [
            ("name", name),
            ("task", task),
            ("extension", extension),
        ]:
            if (
                not isinstance(value, str)
                or not value.strip()
                or value != value.strip()
            ):
                raise ValueError(
                    f"{label} must be a nonempty string without surrounding whitespace."
                )
        if line_freq is not None and (
            isinstance(line_freq, bool)
            or not isinstance(line_freq, int)
            or line_freq <= 0
        ):
            raise ValueError("line_freq must be a positive integer or None.")
        if device is not None:
            if not isinstance(device, str) or device.upper() not in {
                "MEGIN",
                "CTF",
                "BTI",
                "ARTEMIS123",
            }:
                raise ValueError(f"Unsupported MEG device: {device}")
            device = device.upper()
        options = dict(options or {})
        if unknown := set(options) - _OPTIONS:
            raise ValueError(f"Unknown dataset options: {sorted(unknown)}")
        if units is not None and (
            not isinstance(units, Mapping)
            or any(
                not isinstance(key, str)
                or not key.strip()
                or key != key.strip()
                or not isinstance(value, str)
                or not value.strip()
                or value != value.strip()
                or any(ord(c) < 32 for c in key + value)
                for key, value in units.items()
            )
        ):
            raise ValueError(
                "units must map measurement column names to nonempty unit labels."
            )
        self.units = dict(units or {})
        self.name, self.task, self.extension = name, task, extension
        self.root = _path(root)
        self.demographics = (
            _path(demographics, self.root) if demographics is not None else None
        )
        self.participant_id, self.device, self.line_freq = (
            participant_id,
            device,
            line_freq,
        )
        self.erp_events = (
            ERPEventSpec.model_validate(erp_events).model_copy(deep=True)
            if erp_events is not None
            else None
        )
        self.erp_montage = (
            ERPMontageSettings.model_validate(erp_montage).model_copy(deep=True)
            if erp_montage is not None
            else None
        )
        self.options = {
            key: (
                _path(value, self.root)
                if key in _PATH_OPTIONS and value is not None
                else value
            )
            for key, value in options.items()
        }

    @property
    def participant_id_column(self):
        """Name of the demographics identifier column."""
        return self.participant_id

    @participant_id_column.setter
    def participant_id_column(self, value):
        self.participant_id = resolve_id_column(value, None)

    @classmethod
    def _from_snapshot(cls, settings):
        """Read the stable extraction checkpoint fields without API warnings."""
        settings = dict(settings)
        settings["participant_id_column"] = settings.pop("participant_id")
        return cls(**settings)

    @classmethod
    def from_dict(cls, name: str, settings: Mapping[str, object]) -> "Dataset":
        """Adapt legacy discovery settings without changing the legacy API."""
        settings = dict(settings)
        root = _path(settings.pop("base_dir"))
        demographics = settings.pop("demographic_path", root / "participants_bids.tsv")
        demographic_path = (
            _path(demographics, root) if demographics is not None else None
        )
        participant_id = "participant_id"
        if demographic_path is not None and demographic_path.exists():
            from meganorm.utils.IO import load_demographic_file

            table = load_demographic_file(str(demographic_path), index_col=None)
            participant_id = table.columns[0]
            if not isinstance(participant_id, str) or participant_id.startswith(
                "Unnamed:"
            ):
                raise ValueError(
                    "Name the demographic identifier column before using from_dict."
                )
        return cls(
            name=name,
            root=root,
            task=settings.pop("task"),
            extension=settings.pop("ending"),
            demographics=demographic_path,
            participant_id_column=participant_id,
            device=settings.pop("device_type", None),
            line_freq=settings.pop("line_freq", 50),
            erp_events=settings.pop("erp_events", None),
            erp_montage=settings.pop("erp_montage", None),
            units=settings.pop("units", None),
            options=settings,
        )

    def _settings(self):
        return dict(
            **(
                {"erp_montage": self.erp_montage.model_dump(mode="json")}
                if self.erp_montage is not None
                else {}
            ),
            **(
                {"erp_events": self.erp_events.model_dump(mode="json")}
                if self.erp_events is not None
                else {}
            ),
            base_dir=str(self.root),
            task=self.task,
            ending=self.extension,
            device_type=self.device,
            line_freq=self.line_freq,
            demographic_path=str(self.demographics) if self.demographics else None,
            **{
                k: str(v) if isinstance(v, Path) else v for k, v in self.options.items()
            },
        )

    def discover(self) -> pd.DataFrame:
        """Return a manifest; no recordings are loaded or processing files written."""
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")
        # Validate literal separators before the legacy helper encodes candidates.
        for folder in _participant_directories(self.root):
            _path(folder)
            for recording in glob.glob(
                str(folder / "**" / f"*{self.task}*{self.extension}"),
                recursive=True,
            ):
                _path(recording)
        subjects = merge_datasets_with_glob({self.name: self._settings()})
        if not subjects:
            raise _NoRecordingsFound(
                f"No recordings found in {self.root} for task={self.task!r}, extension={self.extension!r}."
            )
        rows = []
        for participant, info in subjects.items():
            if participant != participant.strip():
                raise ValueError(
                    f"Participant ID has surrounding whitespace: {participant!r}"
                )
            rows.append(
                dict(
                    info,
                    dataset=self.name,
                    participant_id=participant,
                    recording_paths=tuple(
                        _path(p) for p in info["rest_record"].split("*") if p
                    ),
                    line_freq=self.line_freq,
                )
            )
        if self.erp_events is not None:
            for row in rows:
                row["erp_events"] = self.erp_events.model_dump(mode="json")
        if self.erp_montage is not None:
            for row in rows:
                row["erp_montage"] = self.erp_montage.model_dump(mode="json")
        return pd.DataFrame(rows)

    def extract_erp(self, participant_id, *, config=None):
        """Extract one participant's ERP using this dataset's EEG metadata.

        Parameters
        ----------
        participant_id : str
            Exact participant identifier returned by :meth:`discover`.
            Leading zeros and prefixes are significant.
        config : Config or None, optional
            ERP configuration with component definitions. When None, use ERP
            defaults; components must still be supplied in a valid configuration
            for IDP extraction. ``which_meg_session`` selects a recording from
            the participant's sorted recording paths.

        Returns
        -------
        ERPResult
            Original features, QC, retained epochs and condition averages,
            with optional bootstrap summaries. No output files are written.

        Raises
        ------
        KeyError
            If the participant identifier is unknown or ambiguous.
        ValueError
            If the configuration, event specification, EEG metadata or selected
            session is invalid, or legacy dataset options are supplied.

        See Also
        --------
        Pipeline.run : Extract features for a whole dataset and save outputs.
        """
        from meganorm.src.erp import extract_recording, _validate_erp_config
        from meganorm.utils.erp import validate_erp_subject_id

        validate_erp_subject_id(participant_id)
        config = _validate_erp_config(config)
        if self.options or self.device is not None:
            raise ValueError(
                "ERP extraction requires local EEG sidecars without legacy options or MEG device."
            )
        if self.erp_events is None:
            raise ValueError("Dataset requires erp_events.")
        config.erp.validate_events(self.erp_events)
        matches = self.discover().query("participant_id == @participant_id")
        if len(matches) != 1:
            raise KeyError(
                f"Unknown or ambiguous participant identifier: {participant_id!r}"
            )
        try:
            path = matches.iloc[0].recording_paths[config.which_meg_session]
        except IndexError as error:
            raise ValueError(f"Invalid session index for {participant_id}.") from error
        return extract_recording(
            path,
            participant_id,
            config=config,
            event_spec=self.erp_events,
            montage_settings=self.erp_montage,
            line_freq=self.line_freq,
        )
