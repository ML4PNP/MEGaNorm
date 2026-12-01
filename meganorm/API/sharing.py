"""Local export and restoration of complete MEGaNorm pipeline models."""

import copy
import json
from collections.abc import Mapping
from pathlib import Path

from meganorm.sharing.bundle import (
    DEFAULT_LIMITS,
    _export_model,
    _load_bundle,
    validate_bundle,
)
from meganorm.sharing.errors import CompatibilityError, PrivacyError
from meganorm.sharing.schema import ModelBundle, FetchedModel, _key
from meganorm.sharing.versions import RuntimeVersions
from ._provenance import PipelineRecipe, _canonical, _resource_identity
from .modeling import NormativeModel


class Share:
    """Export a fitted NormativeModel and load the same public model type."""

    @staticmethod
    def export(
        model,
        *,
        output_dir,
        model_id=None,
        version=None,
        metadata=None,
        resources=None,
        metadata_reviewed=False,
        limits=None,
    ):
        """Create a portable model.zip from captured processing and fitted state.

        Scientific Config, input profiles, units and feature definitions come
        from the fitted pipeline. Supply reviewed public metadata and, for
        external resources, public identifier/version/citation descriptors.
        Resource bytes, local paths and participant records are never copied.
        A loaded model can be re-exported with its retained release metadata.
        """
        if metadata_reviewed is not True:
            raise PrivacyError(
                "Review public labels and descriptive metadata before export."
            )
        if not isinstance(model, NormativeModel) or not model.is_fitted:
            raise TypeError("Supply a fitted MEGaNorm NormativeModel.")
        if model.recipe is None or model._training_runtime is None:
            raise ValueError(
                "Share a model fitted from Pipeline features with captured provenance."
            )
        model._validate_fitted_contract()
        backend = model._backend
        from pcntoolkit import BLR, HBR

        profile = {HBR: "hbr-native", BLR: "blr-native"}.get(
            type(backend.template_regression_model)
        )
        if profile is None:
            raise CompatibilityError("Unsupported native model definition.")
        retained = model.manifest
        model_id = (
            model_id
            if model_id is not None
            else (retained.model_id if retained else None)
        )
        version = (
            version if version is not None else (retained.version if retained else None)
        )
        metadata = (
            metadata
            if metadata is not None
            else (retained.metadata.model_dump(mode="json") if retained else None)
        )
        resources = (
            resources
            if resources is not None
            else (
                {k: v.model_dump(mode="json") for k, v in retained.resources.items()}
                if retained
                else {}
            )
        )
        if not isinstance(metadata, Mapping):
            raise ValueError("Supply reviewed public model and dataset descriptions.")
        recipe = model.recipe.to_dict()
        if hasattr(model._provenance, "_config_json"):
            local = json.loads(model._provenance._config_json)
            if any(
                _resource_identity(local[name]) != identity
                for name, identity in recipe["resources"].items()
            ):
                raise PrivacyError(
                    "A required resource changed or is no longer verifiable; rerun the pipeline."
                )
        from meganorm.sharing.recipe import feature_unit

        runtime = model._training_runtime
        labels = (
            list(backend.response_vars)
            + list(backend.covariates)
            + list(backend.unique_batch_effects)
        )
        labels += [
            v for values in backend.unique_batch_effects.values() for v in values
        ]
        if model._fit_provenance is not None:
            participant_keys = {_key(index) for index, _ in model._fit_provenance.roles}
            if any(_key(str(label)) in participant_keys for label in labels):
                raise PrivacyError(
                    "Public model labels must not match known participant identifiers."
                )
        document = dict(
            format="meganorm-pipeline",
            schema_version=1,
            model_id=model_id,
            version=version,
            adapter=dict(
                name="pcntoolkit",
                format_version=1,
                pcntoolkit_version=runtime.pcntoolkit_version,
                profile=profile,
            ),
            software=dict(
                meganorm_version=runtime.meganorm_version,
                python_version=runtime.python_version,
            ),
            participant_id=model.participant_id,
            recipe_sha256=model.recipe.sha256,
            resources=copy.deepcopy(resources),
            responses=[
                dict(
                    name=name,
                    unit=feature_unit(name, recipe),
                    storage_key=f"response_{i:04d}",
                )
                for i, name in enumerate(backend.response_vars)
            ],
            covariates=[
                dict(name=name, kind="continuous", unit=model._units.get(name))
                for name in backend.covariates
            ],
            batch_effects=[
                dict(
                    name=name,
                    categories=[
                        dict(label=label, code=i) for i, label in enumerate(labels)
                    ],
                )
                for name, labels in backend.unique_batch_effects.items()
            ],
            metadata=copy.deepcopy(dict(metadata)),
            lineage=dict(operation="fit", parent=None),
            capabilities=["predict"],
        )
        if retained is not None:
            # Preserve validated response definitions and storage ordering.
            document["responses"] = [
                r.model_dump(mode="json") for r in retained.responses
            ]
        return _export_model(
            backend,
            metadata=document,
            recipe=recipe,
            output_dir=output_dir,
            metadata_reviewed=True,
            limits=DEFAULT_LIMITS if limits is None else limits,
        )

    @staticmethod
    def validate(value, *, expected_sha256=None, limits=DEFAULT_LIMITS):
        """Validate the archive, configuration and parameter payload without loading."""
        if isinstance(value, ModelBundle):
            expected_sha256 = (
                value.bundle_sha256 if expected_sha256 is None else expected_sha256
            )
            value = value.path
        return validate_bundle(value, expected_sha256=expected_sha256, limits=limits)

    @staticmethod
    def load(value, *, expected_sha256=None, limits=DEFAULT_LIMITS):
        """Restore an ordinary fitted NormativeModel from a validated local bundle."""
        from meganorm.sharing.recipe import PortableProvenance

        source = None
        if isinstance(value, FetchedModel):
            from meganorm.sharing.cache import verify_fetched

            verify_fetched(value, limits)
            source = value.source.model_copy(deep=True)
        if isinstance(value, (ModelBundle, FetchedModel)):
            expected_sha256 = (
                value.bundle_sha256 if expected_sha256 is None else expected_sha256
            )
            value = value.path
        backend, manifest, recipe, digest = _load_bundle(
            value, expected_sha256=expected_sha256, limits=limits
        )
        model = object.__new__(NormativeModel)
        model.estimator = copy.deepcopy(backend.template_regression_model)
        model.covariates = tuple(c.name for c in manifest.covariates)
        model.batch_effects = tuple(b.name for b in manifest.batch_effects)
        model.output_dir = None
        model.name = manifest.model_id
        model.participant_id = manifest.participant_id
        model.input_scaler, model.output_scaler = backend.inscaler, backend.outscaler
        model.evaluate = model.save_models = model.save_plots = False
        model.missing = "raise"
        model._fitted = True
        model._backend = backend
        model._provenance = PortableProvenance(PipelineRecipe(_canonical(recipe)))
        backend._meganorm_pipeline_recipe = model.recipe
        model._training_runtime = RuntimeVersions(
            manifest.software.meganorm_version,
            manifest.software.python_version,
            manifest.adapter.pcntoolkit_version,
        )
        model._fit_contract = json.dumps(
            dict(
                participant_id=model.participant_id,
                covariates=list(model.covariates),
                batch_effects=list(model.batch_effects),
                responses=list(backend.response_vars),
                input_scaler=backend.inscaler,
                output_scaler=backend.outscaler,
            )
        )
        model._units = {c.name: c.unit for c in manifest.covariates}
        model._fit_provenance = None
        model._manifest = manifest
        model._bundle_sha256 = digest
        model._source_reference = source
        return model

    @staticmethod
    def push(*args, **kwargs):
        """Publication of pipeline bundles is introduced in the transport stage."""
        raise NotImplementedError(
            "Pipeline-bundle publication is scheduled for Stage 5; export locally with Share.export."
        )

    @staticmethod
    def fetch(*args, **kwargs):
        """Fetching pipeline bundles is introduced in the transport stage."""
        raise NotImplementedError(
            "Pipeline-bundle fetching is scheduled for Stage 5; load a local archive with Share.load."
        )
