"""Export, publish and restore complete MEGaNorm pipeline models."""

import copy
import json
from collections.abc import Mapping

from meganorm.sharing.bundle import (
    DEFAULT_LIMITS,
    _export_model,
    _load_bundle,
    validate_bundle,
)
from meganorm.sharing.errors import CompatibilityError, PrivacyError
from meganorm.sharing.pcn_adapter import fitted_state_digest
from meganorm.sharing.schema import (
    ModelBundle,
    FetchedModel,
    ParentReference,
    SCHEMA_VERSION,
    _key,
)
from meganorm.sharing.versions import RuntimeVersions
from ._provenance import PipelineRecipe, _canonical, _resource_identity
from .modeling import NormativeModel


class Share:
    """Share fitted NormativeModels and restore the same public model type."""

    @staticmethod
    def export(
        model,
        *,
        output_dir,
        overwrite=True,
        model_id=None,
        version=None,
        metadata=None,
        resources=None,
        metadata_reviewed=False,
        limits=None,
    ):
        """Export a portable ZIP bundle beneath a reusable parent directory.

        ``output_dir`` contains ``namespace/name/name-version.zip``, derived
        from the validated ``model_id`` and ``version``. By default,
        ``overwrite=True`` atomically replaces only that local archive.
        Use ``overwrite=False`` to raise VersionConflictError with the target
        path if it already exists. Other models, versions and parent-directory
        contents are retained. The returned ModelBundle.path is the final path.

        Failed export or validation preserves an existing archive and the
        model's release metadata. Published versions remain immutable;
        this option applies only to local export.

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
                else model._resource_descriptions
            )
        )
        if not isinstance(metadata, Mapping):
            raise ValueError("Supply reviewed public model and dataset descriptions.")
        recipe = model.recipe.to_dict()
        if getattr(model._provenance, "_config_json", None) is not None:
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
            participant_keys = {
                _key(index) for index in model._fit_provenance.known_ids
            }
            participant_keys.update(
                _key(index) for index, _ in model._fit_provenance.roles
            )
            if any(_key(str(label)) in participant_keys for label in labels):
                raise PrivacyError(
                    "Public model labels must not match known participant identifiers."
                )
        lineage = json.loads(model._lineage_json)
        if lineage["operation"] != "fit" and lineage["parent"] is None:
            raise ValueError(
                "A shareable child requires an exact released parent. Export the reference first, then repeat the adaptation; a later export cannot establish the reference used earlier."
            )
        document = dict(
            format="meganorm-pipeline",
            schema_version=SCHEMA_VERSION,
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
                (
                    dict(
                        name=name,
                        kind="categorical",
                        unit=model._units.get(name),
                        categories=[
                            dict(label=str(value), code=i)
                            for i, value in enumerate(model._categorical_levels[name])
                        ],
                    )
                    if name in model._categorical_levels
                    else dict(name=name, kind="continuous", unit=model._units.get(name))
                )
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
            lineage=lineage,
            capabilities=list(model.capabilities),
        )
        if retained is not None:
            # Preserve validated response definitions and storage ordering.
            document["responses"] = [
                r.model_dump(mode="json") for r in retained.responses
            ]
        state_digest = fitted_state_digest(backend)
        bundle = _export_model(
            backend,
            metadata=document,
            recipe=recipe,
            output_dir=output_dir,
            overwrite=overwrite,
            metadata_reviewed=True,
            limits=DEFAULT_LIMITS if limits is None else limits,
        )
        model._release_json = ParentReference(
            model_id=bundle.model_id,
            version=bundle.version,
            bundle_sha256=bundle.bundle_sha256,
        ).model_dump_json()
        model._bundle_sha256 = bundle.bundle_sha256
        model._release_state_digest = state_digest
        model._resource_descriptions = document["resources"]
        return bundle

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
        model = NormativeModel._from_fitted(
            backend,
            provenance=PortableProvenance(PipelineRecipe(_canonical(recipe))),
            runtime=RuntimeVersions(
                manifest.software.meganorm_version,
                manifest.software.python_version,
                manifest.adapter.pcntoolkit_version,
            ),
            units={c.name: c.unit for c in manifest.covariates},
            participant_id=manifest.participant_id,
            name=manifest.model_id,
            categorical_levels={
                c.name: [float(v.label) for v in c.categories]
                for c in manifest.covariates
                if c.kind == "categorical"
            },
        )
        model._manifest = manifest
        model._bundle_sha256 = digest
        model._release_state_digest = fitted_state_digest(backend)
        model._source_reference = source
        model._release_json = ParentReference(
            model_id=manifest.model_id,
            version=manifest.version,
            bundle_sha256=digest,
            source=source,
        ).model_dump_json()
        model._lineage_json = manifest.lineage.model_dump_json()
        model._resource_descriptions = {
            key: value.model_dump(mode="json")
            for key, value in manifest.resources.items()
        }
        return model

    @staticmethod
    def push(
        bundle,
        *,
        create_repo=True,
        token=None,
        zenodo=None,
        metadata_reviewed=False,
        dry_run=False,
        previous=None,
        state_dir=None,
        draft_id=None,
        recover_reserved=False,
        limits=DEFAULT_LIMITS,
    ):
        """Publish an exported bundle to Hugging Face and optionally Zenodo.

        Publish to the exact model ID in a public, ungated Hub model repository.
        By default, create_repo=True creates it if missing; create_repo=False
        requires an existing repository. Existing visibility and gating settings
        are never changed. Publishing needs write access, and first-time creation
        also needs permission to create repositories in the destination namespace.

        token=None uses the SDK's usual credentials (existing login or HF_TOKEN).
        Supply a token string for this push only, for example via getpass() in a
        notebook. This call never prompts, logs in, switches accounts or saves
        credentials. The token is used only for Hugging Face, never Zenodo.

        Choose zenodo=None, "production" or "sandbox" before the first push of
        each version. Repeating the same request resumes or verifies that exact
        release. A new archived version of the same model uses its previous
        PublishedRelease; child-model ancestry is captured automatically.
        dry_run validates locally without provider calls or publication writes.
        """
        from meganorm.sharing.publication import push

        return push(
            bundle,
            create_repo=create_repo,
            token=token,
            zenodo=zenodo,
            metadata_reviewed=metadata_reviewed,
            dry_run=dry_run,
            previous=previous,
            state_dir=state_dir,
            draft_id=draft_id,
            recover_reserved=recover_reserved,
            limits=limits,
        )

    @staticmethod
    def fetch(
        reference, *, version=None, cache_dir=None, offline=False, limits=DEFAULT_LIMITS
    ):
        """Fetch and restore an ordinary fitted NormativeModel.

        Supply a repository ID and explicit release version, a PublishedRelease,
        or an exact Zenodo version DOI/reference. Offline mode verifies a saved
        cache entry without contacting either service. Use the returned Config
        with Pipeline, then the ordinary predict/transfer/extend methods.

        cache_dir selects a reusable parent directory (default
        ~/.cache/meganorm/models). New downloads are saved as
        owner/model-version.zip, for example
        downloaded_models/your-account/example-model-0.1.0.zip. Different models
        and versions coexist. Small verification records are kept in refs/;
        retain them for offline fetch. Existing bundles and caches stay readable.
        """
        from meganorm.sharing.cache import fetch

        return Share.load(
            fetch(
                reference,
                version=version,
                cache_dir=cache_dir,
                offline=offline,
                limits=limits,
            ),
            limits=limits,
        )
