"""Validate and restore portable processing definitions without local bindings."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import PurePosixPath, PureWindowsPath

from .errors import PrivacyError
from .schema import _StrictModel, Label, SHA256
from .versions import SoftwareVersion
from pydantic import Field
from typing import Literal


class _Profile(_StrictModel):
    id: Label
    device: Literal["MEGIN", "CTF", "BTI", "ARTEMIS123"] | None
    line_freq: int | None
    erp_events: dict | None
    erp_montage: dict | None
    event_of_interest: str | int | None
    required_local_inputs: list[str]


class _Resource(_StrictModel):
    kind: Literal["file", "directory"]
    sha256: SHA256
    status: Literal["captured"]


class _Recipe(_StrictModel):
    recipe_version: Literal[1]
    config: dict
    input_profiles: list[_Profile] = Field(min_length=1)
    resources: dict[str, _Resource]
    feature_names: list[Label] = Field(min_length=1)
    runtime: dict[str, SoftwareVersion | None]


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def restore_config(document):
    from meganorm.utils.IO import Config

    return Config.model_validate_json(
        canonical(document["config"]), context={"unbound_pipeline_resources": True}
    )


def validate_recipe(document, manifest):
    """Reject undeclared fields and inconsistent recipe/schema/resource references."""
    from meganorm.API._provenance import (
        _SCIENTIFIC,
        _ERP_SCIENTIFIC,
        _RESOURCES,
        _INPUT_KINDS,
        _runtime,
    )
    from meganorm.utils.erp import ERPEventSpec, ERPMontageSettings

    if type(document.get("recipe_version")) is not int:
        raise PrivacyError("Unsupported recipe version.")
    recipe = _Recipe.model_validate(document)
    if set(document["config"]) != _SCIENTIFIC or set(document["runtime"]) != set(
        _runtime()
    ):
        raise PrivacyError(
            "Recipe contains unclassified configuration or runtime fields."
        )
    normalized = restore_config(document).model_dump(mode="json")
    scientific = {name: normalized[name] for name in sorted(_SCIENTIFIC)}
    if scientific["erp"] is not None:
        scientific["erp"] = {
            key: scientific["erp"][key] for key in sorted(_ERP_SCIENTIFIC)
        }
    if scientific != document["config"]:
        raise PrivacyError(
            "Recipe does not preserve validated scientific settings exactly."
        )
    names = recipe.feature_names
    if len(set(names)) != len(names) or not {r.name for r in manifest.responses} <= set(
        names
    ):
        raise PrivacyError(
            "Model responses disagree with captured feature definitions."
        )
    if any(
        response.unit != feature_unit(response.name, document)
        for response in manifest.responses
    ):
        raise PrivacyError(
            "Response units disagree with the captured extractor definition."
        )
    from meganorm.API.modeling import _validate_responses

    _validate_responses([r.name for r in manifest.responses])
    ids = {p.id for p in recipe.input_profiles}
    if len(ids) != len(recipe.input_profiles) or any(
        not p.id.startswith("input_") or not p.id[6:].isdecimal()
        for p in recipe.input_profiles
    ):
        raise PrivacyError("Invalid anonymous input profile identifiers.")
    for profile in recipe.input_profiles:
        if profile.line_freq is not None and profile.line_freq <= 0:
            raise PrivacyError("Invalid acquisition frequency.")
        if not set(profile.required_local_inputs) <= set(_INPUT_KINDS.values()):
            raise PrivacyError("Unclassified local input requirement.")
        if profile.erp_events is not None:
            ERPEventSpec.model_validate(profile.erp_events)
        if profile.erp_montage is not None:
            ERPMontageSettings.model_validate(profile.erp_montage)
    if any(not set(d.input_profiles) <= ids for d in manifest.metadata.datasets):
        raise PrivacyError("Dataset descriptions reference unknown input profiles.")
    if set(recipe.resources) - _RESOURCES or set(manifest.resources) != set(
        recipe.resources
    ):
        raise PrivacyError(
            "Every captured external resource requires a public descriptor."
        )
    config = document["config"]
    if config["apply_source_localization"]:
        required = set()
        if config["apply_mri_template"]:
            required.add("freesurfer_template_path")
        if config["parcellation_parc"] is None:
            required.add("parcellation_annot_fname")
        if not required <= set(recipe.resources):
            raise PrivacyError(
                "Required processing resources lack verified identities."
            )
    from urllib.parse import urlsplit

    for descriptor in manifest.resources.values():
        identifier = descriptor.identifier
        parsed = urlsplit(identifier)
        if (
            parsed.username
            or parsed.password
            or (
                "/" in identifier
                and not identifier.startswith(("https://", "http://", "doi:"))
            )
            or PurePosixPath(identifier).is_absolute()
            or PureWindowsPath(identifier).is_absolute()
            or identifier.startswith(("file:", "~"))
            or "\\" in identifier
        ):
            raise PrivacyError(
                "Resource descriptors must use public identifiers, not local paths."
            )
    if (
        sha256(canonical(document)).hexdigest() != manifest.recipe_sha256
        or recipe.runtime["meganorm"] != manifest.software.meganorm_version
        or recipe.runtime["pcntoolkit"] != manifest.adapter.pcntoolkit_version
    ):
        raise PrivacyError(
            "Recipe identity or producer versions do not match the manifest."
        )
    return document


@dataclass(frozen=True, repr=False)
class PortableProvenance:
    """Model recipe and optional local bindings, without invented feature rows."""

    recipe: object
    _config_json: str | None = None

    @property
    def config(self):
        if self._config_json is not None:
            from meganorm.utils.IO import Config

            return Config.model_validate_json(self._config_json)
        return restore_config(self.recipe.to_dict())


def feature_unit(name, document):
    """Use established extractor definitions only; never guess ambiguous power units."""
    category = name.split("__", 1)[0]
    if document["config"]["analysis_type"] == "rest":
        if category in {
            "Exponent",
            "Exponent_1",
            "Exponent_2",
            "Adjusted_Band_Ratio",
            "OriginalPSD_Band_Ratio",
            "Adjusted_Canonical_Relative_Power",
            "OriginalPSD_Canonical_Relative_Power",
            "Adjusted_Individualized_Relative_Power",
            "OriginalPSD_Individualized_Relative_Power",
        }:
            return "1"
        if category in {"Peak_Center", "Peak_Width", "Knee_Frequency"}:
            return "Hz"
    else:
        parts = name.split("__")
        if len(parts) == 5 and parts[0] == "ERP":
            component = document["config"]["erp"]["components"].get(parts[2])
            if component:
                for metric in component["metrics"]:
                    unit = (
                        "ms"
                        if metric == "peak_latency"
                        else {"eeg": "uV", "mag": "T", "grad": "T_per_m"}[
                            component["sensor_type"]
                        ]
                    )
                    if parts[3] == f"{metric}_{unit}":
                        return unit
    return None
