"""Researcher-facing model export, publication and reuse."""

from collections.abc import Mapping
import copy
import hashlib
import json

from meganorm.sharing.bundle import DEFAULT_LIMITS, export_model, validate_bundle
from meganorm.sharing.errors import CompatibilityError, PrivacyError
from meganorm.sharing.schema import FetchedModel, ModelBundle, _key
from .pretrained import SharedNormativeModel
from .results import NormativeResults


class Share:
    """Prepare, publish and reuse validated models through one public entry point.

    Local export and load do not import network clients. SharedNormativeModel
    remains the loaded model type, with native prediction and adaptation.
    """

    @staticmethod
    def export(
        results,
        *,
        output_dir,
        model_id=None,
        version=None,
        units=None,
        preprocessing=None,
        metadata=None,
        metadata_reviewed=False,
        limits=None,
    ):
        """Build a validated bundle from MEGaNorm fit results or an adapted model.

        New fits supply model identity/version, physical units, preprocessing
        definitions and public descriptive metadata. Operational definitions and
        software versions come from the fitted model and its training record.
        Preprocessing must include its actual pipeline version and either a
        SHA-256 fingerprint or the JSON-compatible configuration to fingerprint.
        Only approved model state is exported; result tables are never copied.
        Re-export retains the loaded model's limits unless explicitly overridden.
        """
        if metadata_reviewed is not True:
            raise PrivacyError(
                "Review the public definitions and metadata before export."
            )
        if getattr(results, "recipe", None) is not None:
            raise NotImplementedError(
                "Stage 2 pipeline bundle export is not implemented yet; the old exporter cannot discard a captured pipeline recipe."
            )
        if isinstance(results, SharedNormativeModel):
            if any(
                v is not None
                for v in (model_id, version, units, preprocessing, metadata)
            ):
                raise ValueError(
                    "Adapted models retain their identity and lineage; supply new metadata during adaptation."
                )
            return results.export(
                output_dir=output_dir, metadata_reviewed=True, limits=limits
            )
        if not isinstance(results, NormativeResults):
            raise TypeError(
                "Supply MEGaNorm fit results or a loaded/adapted shared model."
            )
        runtime = results.training_runtime
        if runtime is None:
            raise ValueError(
                "Training software versions are missing; use fit results that recorded them or the explicit low-level exporter."
            )
        model = results.model
        from pcntoolkit import BLR, HBR, SHASHbLikelihood

        profiles = {HBR: "hbr-shashb-linear-site", BLR: "blr-default-site"}
        profile = profiles.get(type(model.template_regression_model))
        if profile is None:
            raise CompatibilityError(
                "This fitted model type has no supported sharing profile."
            )
        if (
            profile == "hbr-shashb-linear-site"
            and type(model.template_regression_model.likelihood) is not SHASHbLikelihood
        ):
            raise CompatibilityError(
                "Use the supported SHASHb HBR configuration for sharing."
            )
        responses = list(model.response_vars)
        covariates = list(model.covariates)
        batches = model.unique_batch_effects
        participant_keys = {_key(str(value)) for value in results.participants.index}
        public_labels = responses + covariates + list(batches)
        public_labels += [label for labels in batches.values() for label in labels]
        if any(_key(str(label)) in participant_keys for label in public_labels):
            raise PrivacyError(
                "Public model labels must not match known participant IDs."
            )
        if not isinstance(units, Mapping) or any(
            name not in units for name in responses + covariates
        ):
            raise ValueError("Declare units for every modeled response and covariate.")
        if not isinstance(preprocessing, Mapping) or not isinstance(metadata, Mapping):
            raise ValueError("Supply explicit preprocessing and publication metadata.")
        processing = copy.deepcopy(dict(preprocessing))
        if "config" in processing:
            if "config_sha256" in processing:
                raise ValueError("Supply a configuration or its fingerprint, not both.")
            try:
                encoded = json.dumps(
                    processing.pop("config"),
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            except (TypeError, ValueError):
                raise ValueError(
                    "Preprocessing configuration must be finite JSON-compatible data."
                ) from None
            processing["config_sha256"] = hashlib.sha256(encoded).hexdigest()
        document = dict(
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
            responses=[
                dict(name=name, unit=units[name], storage_key=f"response_{i:04d}")
                for i, name in enumerate(responses)
            ],
            covariates=[
                dict(name=name, kind="continuous", unit=units[name])
                for name in covariates
            ],
            batch_effects=[
                dict(
                    name=name,
                    categories=[
                        dict(label=label, code=i) for i, label in enumerate(labels)
                    ],
                )
                for name, labels in batches.items()
            ],
            preprocessing=processing,
            metadata=copy.deepcopy(dict(metadata)),
            lineage=dict(operation="fit", parent=None),
            capabilities=["predict", "calibrate", "extend"],
        )
        return export_model(
            model,
            metadata=document,
            output_dir=output_dir,
            metadata_reviewed=True,
            limits=DEFAULT_LIMITS if limits is None else limits,
        )

    @staticmethod
    def validate(path, *, expected_sha256=None, limits=DEFAULT_LIMITS):
        """Validate a local model archive without publishing it."""
        if isinstance(path, ModelBundle):
            expected_sha256 = (
                path.bundle_sha256 if expected_sha256 is None else expected_sha256
            )
            path = path.path
        return validate_bundle(path, expected_sha256=expected_sha256, limits=limits)

    @staticmethod
    def load(value, *, expected_sha256=None, limits=DEFAULT_LIMITS):
        """Load a local archive or verified bundle/fetch result for local use."""
        if isinstance(value, FetchedModel):
            from meganorm.sharing.cache import verify_fetched

            verify_fetched(value, limits)
        if isinstance(value, (ModelBundle, FetchedModel)):
            expected_sha256 = (
                value.bundle_sha256 if expected_sha256 is None else expected_sha256
            )
            path = value.path
        else:
            path = value
        model = SharedNormativeModel.load(
            path, expected_sha256=expected_sha256, limits=limits
        )
        if isinstance(value, FetchedModel):
            model._source_reference = value.source.model_copy(deep=True)
        return model

    @staticmethod
    def push(
        bundle,
        *,
        state_dir=None,
        zenodo_environment="sandbox",
        previous=None,
        draft_id=None,
        metadata_reviewed=False,
        dry_run=False,
        resume=True,
        recover_reserved=False,
        limits=DEFAULT_LIMITS,
    ):
        """Publish a prepared bundle to Hugging Face and Zenodo, or resume it.

        Sandbox is the default archival destination. Publication uses credentials
        configured locally for each provider. Set dry_run=True for a local preview.
        A lost journal before draft creation can be recovered with
        recover_reserved=True; uncertain creation requires the exact draft_id.
        """
        from meganorm.sharing.publication import push

        return push(
            bundle,
            state_dir=state_dir,
            zenodo_environment=zenodo_environment,
            previous=previous,
            draft_id=draft_id,
            metadata_reviewed=metadata_reviewed,
            dry_run=dry_run,
            resume=resume,
            recover_reserved=recover_reserved,
            limits=limits,
        )

    @staticmethod
    def fetch(
        reference, *, version=None, cache_dir=None, offline=False, limits=DEFAULT_LIMITS
    ):
        """Fetch a versioned repository, exact release receipt or Zenodo version DOI."""
        from meganorm.sharing.cache import fetch

        return fetch(
            reference,
            version=version,
            cache_dir=cache_dir,
            offline=offline,
            limits=limits,
        )
