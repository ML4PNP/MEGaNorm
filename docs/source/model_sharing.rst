Portable normative models
=========================

Use ``Share`` to prepare, publish, fetch and load portable normative models.
Fit through MEGaNorm's ``NormativeModel`` API, export a reviewed bundle, then
publish it to Hugging Face and Zenodo. Loaded models provide prediction,
calibration and extension. ``SharedNormativeModel`` remains supported as the
loaded model type.

For the complete HBR example, download the
:download:`model-sharing tutorial <../../notebooks/model_sharing_tutorial.ipynb>`.
It uses the package's ``make_cohort`` utility and runs locally by default.
Remote publication requires explicit opt-in. Local export/load/prediction do
not require network clients. Fetch and publication require ``meganorm[sharing]``.
Operational verification and outstanding live-provider acceptance gates are
recorded in :doc:`model_sharing_development`.

Supported models
----------------

The initial adapter supports PCNToolkit 1.4.0 models with one or more responses, one
continuous covariate, one site batch effect, and standard input/output scalers:

* ``hbr-shashb-linear-site``: SHASHb with a linear mean, a random site intercept,
  and the audited constant sigma, epsilon, and delta priors. Arbitrary SHASHb
  configurations are not interchangeable with this profile.
* ``blr-default-site``: default, unwarped BLR with linear basis functions.

The HBR profile uses Normal(0, 1) for the mean slope; default random-intercept
priors; Normal(0, 1) with softplus(0, 1) for sigma; Normal(0, 0.5) for epsilon;
and Normal(1, 0.5) with softplus(0, 1, 0.6) for delta. It uses MCMC with the
``pymc`` sampler and ``auto`` initialization. Sampling counts may vary.

Unsupported configurations are rejected explicitly. Calibration and extension of
these original fitted profiles produce exportable children with audited state.
Further adaptation of those children is not supported by this interface yet.
These are sharing-adapter restrictions, not limitations of PCNToolkit's modeling
capabilities.

Multiple IDPs in one bundle
---------------------------

Fit all your IDPs through the MEGaNorm API, then pass its ``NormativeResults``
to ``Share.export``. The exporter infers the fitted response collection; supply
units for every response and covariate. All fitted responses are included.
The advanced ``export_model`` interface still accepts explicit response
metadata, including separate scientific names and safe storage keys.

Each IDP retains its own native regression model and output scaler. The input
scalers and site configuration are shared. All IDPs must satisfy the same
supported adapter profile. Predictions still use PCNToolkit's ``model.predict``;
no separate model container or prediction implementation is introduced.

For ``p`` HBR responses, the archive holds one shared ``normative_model.json``,
``p`` per-response ``regression_model.json`` files (including output scalers),
and ``p`` posterior-only ``idata.nc`` files. Thus there are ``2p + 1`` model
payload files, plus the manifest, README, and license. BLR has no posterior
files and uses ``p + 1`` model payload files. All are packaged in one
``model.zip``; the individual files do not need separate repository entries.

Fit, prepare and load
---------------------

Start with a supported HBR template and fit through MEGaNorm:

.. code-block:: python

   from meganorm.API import NormativeModel, Share
   from meganorm.sharing import hbr_template

   results = NormativeModel(
       estimator=hbr_template(),
       covariates=["age"], batch_effects=["site"],
       output_dir="local_fit", save_models=False, save_plots=False,
       evaluate=False,
   ).fit(training_data, responses=["roi"], train_fraction=None)

Review convergence and scientific suitability independently of export validity.
The helper selects the supported SHASHb profile; a generic default ``HBR()`` may
use a different likelihood. Sampling counts can be configured explicitly.

``Share.export`` infers the operational model definitions and uses software
versions recorded at fit time. It cannot infer physical units, preprocessing
history, authorship or publication consent. Supply those explicitly:

.. code-block:: python

   bundle = Share.export(
       results,
       model_id="my-lab/reference-model", version="1.0.0",
       units={"age": "years", "roi": "V"},
       preprocessing={
           "modality": "EEG", "paradigm": "rest", "space": "sensor",
           "pipeline_version": "1.0.0",  # Actual feature-pipeline version.
           "config": processing_config,  # Actual finite JSON-compatible config.
           "description": "Describe the approved feature extraction settings.",
       },
       metadata={
           "title": "Reference model", "description": "Describe its intended use.",
           "authors": ["Researcher Name"], "license": "CC-BY-4.0",
       },
       output_dir="shared_model_v1", metadata_reviewed=True,
   )
   assert Share.validate(bundle).valid
   model = Share.load(bundle)

Supply either ``config`` (hashed automatically) or ``config_sha256``, not both.
The preprocessing pipeline version is independent of the fitting environment.
Older ``NormativeResults`` without recorded training versions require an
explicit provenance-aware export through ``export_model``; the facade does not
guess historical versions from the current environment.

The destination must be new and receives only ``model.zip``. Keep the digest
separately. An explicit ``limits`` budget is honored during export; re-export
without one retains the loaded model's budget. Hashes prove consistency with expected bytes, not publisher identity
or scientific validity. Model parameters and necessary aggregates are retained;
participant rows and analysis outputs are excluded. Inferred public labels
matching known participant IDs are rejected. Scientific response names are
retained with separate portable storage keys. Review free text and public
site labels before confirming ``metadata_reviewed=True``.

Publish, fetch and reuse offline
--------------------------------

Install ``meganorm[sharing]``, create a public ungated model repository matching
``model_id``, and authenticate locally with ``hf auth login``. Configure
``ZENODO_SANDBOX_TOKEN`` for sandbox testing, or ``ZENODO_TOKEN`` for deliberate
production publication. Never put credentials in notebooks or model metadata.

.. code-block:: python

   preview = Share.push(bundle, dry_run=True, metadata_reviewed=True)
   release = Share.push(
       bundle, state_dir="publication_state",
       zenodo_environment="sandbox", metadata_reviewed=True,
   )
   # Save release.model_dump_json() as the exact publication receipt.
   fetched = Share.fetch(release, cache_dir="model_cache")
   model = Share.load(fetched)
   cached = Share.fetch(release, cache_dir="model_cache", offline=True)

Hugging Face is a real public service even when Zenodo uses its sandbox.
Production publication uses ``zenodo_environment="production"``. Cite the
specific production version DOI and retain the bundle digest in analyses;
sandbox DOIs are test references. Only a completed two-provider verification
returns ``PublishedRelease``. Neither a payload upload nor a reserved DOI is
completed publication.

Alternatively, call ``Share.fetch("my-lab/reference-model", version="1.0.0")``
or pass an exact Zenodo version DOI. Moving ``latest`` references and repository
names without a version are rejected. A receipt pins exact commits and permits
fallback to the identical linked archive on availability failure. Authorization,
integrity and identity failures remain errors. Corrupt cached bytes are rejected;
offline mode never contacts either service. Loaded/fetched parents are not
modified by prediction or adaptation. Load the ``FetchedModel`` object through
``Share.load`` to retain its exact source in child lineage.

Retry an interrupted ``Share.push`` with the same bundle and ``state_dir``.
Keep the bundle and journal; refitting under the same version can produce a
conflicting digest. Uncertain mutations are reconciled without blind repetition.
Lost state can require explicit recovery with the existing ``draft_id``. If the
remote intent is still reserved and no draft was started, use
``recover_reserved=True`` to reclaim that exact reservation conditionally. For a
later version of the same model ID, provide ``previous=release.zenodo``. The
failure/recovery matrix is in :doc:`model_sharing_development`.

Predict with local measurements
-------------------------------

Use a model returned by ``Share.load`` for validated prediction from a DataFrame or an
existing ``FeatureDataset``. For the single-response example below:

.. code-block:: python

   from meganorm.API import Share

   model = Share.load(
       "shared_model_v1/model.zip",
       expected_sha256=bundle.bundle_sha256,
   )
   results = model.predict(
       local_data,
       units={"age": "years", "roi": "V"},
   )
   predictions = results.predictions
   z_scores = results.z_scores

``local_data`` must contain a ``participant_id`` column or named index, the
model's covariates, site labels, and measurements for every bundled response.
Use ``participant_id="your_id_column"`` for another identifier name. Input rows
are preserved, IDs are normalized to strings, and result columns follow the
manifest's response order. Column order in the input does not matter; unrelated
columns are ignored. The input table is not modified.

Declare the units your values actually use, for every response and continuous
covariate. They must match ``model.manifest`` exactly. Convert values before
calling ``predict`` when necessary; the interface does not infer or convert
units. Feature definitions and preprocessing must also match the shared model.
A matching unit declaration alone cannot verify how data were processed.

The method returns both predictions and z-scores, so it requires all measured
responses. Missing/nonfinite values, duplicate IDs/columns and unknown sites
are rejected; no participants are dropped or measurements imputed. New-site
calibration is available through ``calibrate`` below. In the audited PCNToolkit
1.4.0 build, HBR prediction on a single observation fails because native array
squeezing removes its observation dimension. This needs a PCNToolkit fix;
HBR cohort prediction is supported. BLR single-observation prediction works.

By default, results remain in memory and temporary working files are cleaned
up. To save participant-level outputs locally, pass a new directory:

.. code-block:: python

   results = model.predict(
       local_data,
       units={"age": "years", "roi": "V"},
       output_dir="local_predictions",
   )

This writes only ``predictions.csv`` and ``z_scores.csv``. Existing output
directories are rejected. These CSVs are local analysis results and are never
added to the shared model archive. Prediction does not refit the model or its
scalers, change the bundle, or contact a hosting service. The public
``capabilities`` property reports ``("predict", "calibrate", "extend")`` for
original fitted bundles and ``("predict",)`` for adapted children.

Calibrate or extend to new sites
--------------------------------

Use calibration measurements from participants who are separate from your
evaluation cohort. Both operations require all the original covariates and IDPs,
the same explicit units and preprocessing, and genuinely new site labels.
Existing site labels, including case/Unicode collisions, are rejected. Each new
site label is also checked against the known local participant IDs; matches are
rejected before fitting. Response names must be portable native model directory
names because PCNToolkit's adaptation methods use them when saving temporary
models. Path-like names are rejected even when the bundle has a safe storage key.
Each new
site needs at least two observations for the numerical operations; this minimum
does not establish an adequate scientific calibration sample size.

``calibrate`` calls PCNToolkit's native ``transfer``. Its child supports only the
new sites. ``extend`` calls native ``extend``, fitting a new model on the local
data combined with synthetic data generated from the parent. Its child supports
old and new sites, but its old-site predictions may change because it is refitted.
Neither operation changes the parent archive, backend or input table.

.. code-block:: python

   calibrated = model.calibrate(
       calibration_data,
       units={"age": "years", "roi": "V"},
       output_dir="calibrated_model_v1",
       model_id="my-lab/calibrated-model",
       version="1.0.0",
       metadata_reviewed=True,
   )
   results = calibrated.predict(
       heldout_data, units={"age": "years", "roi": "V"},
   )

   extended = model.extend(
       calibration_data,
       units={"age": "years", "roi": "V"},
       output_dir="extended_model_v1",
       model_id="my-lab/extended-model",
       version="1.0.0",
       n_synth_samples=1000,
       metadata_reviewed=True,
   )

Choose a scientifically appropriate synthesis count for your model. None uses
the parent's aggregate fitting count. HBR calibration additionally accepts a
finite positive ``freedom`` value (default 1.0), passed to native transfer's
prior-factorization routine. BLR accepts only the default. Other backend options
are rejected; sampling settings are inherited from the parent. Native fitting
and synthesis are stochastic; this interface does not add a separate random
seed implementation.

The child model ID/version pair must differ from its parent. Publication metadata
is inherited by default: review authorship, license, description and provenance
for the derived model. Supply a complete publication-metadata dictionary through
``metadata=...`` to replace those fields. ``metadata_reviewed=True`` affirms review
of these public fields and the new site labels, not scientific validation of the
child. Parent identity, bundle digest, original category mapping, adaptation
method/options and current software versions are recorded automatically.

The output directory must be new and outside the parent bundle directory. It
contains only ``model.zip``; native reports, predictions, calibration rows and
synthetic observations are temporary and removed. Necessary aggregate scalers,
site summaries, HBR learned prior parameters and BLR correction parameters are
retained under explicit validation. No remote publication occurs.

.. code-block:: python

   restored = Share.load("calibrated_model_v1/model.zip")
   copied_bundle = Share.export(
       restored,
       output_dir="calibrated_model_copy", metadata_reviewed=True,
   )

The returned child rejects prediction on identifiers present in its calibration
data. This check is local and lasts only while that object is retained: participant
identifiers are never included in the model archive, and a reloaded child cannot
identify overlap with its historical calibration cohort. Changed identifiers
cannot be recognized as the same person. Keep your calibration/evaluation split
locally and enforce it when reloading or sharing a model. Original training
identifiers are likewise unavailable from the parent bundle.

Advanced explicit manifest example
----------------------------------

The low-level ``export_model`` interface remains available when you need an
explicit manifest. Prefer ``Share.export`` for new MEGaNorm fits.
The following example describes one synthetic HBR model using the
``hbr-shashb-linear-site`` profile above. Replace the values
with the model's actual feature definitions, training provenance, preprocessing
fingerprint, and reviewed publication information. Category codes must match
the fitted model's encoding.

.. code-block:: python

   metadata = {
       "schema_version": 1,
       "model_id": "publisher/reference-model",
       "version": "1.0.0",
       "adapter": {
           "name": "pcntoolkit", "format_version": 1,
           "pcntoolkit_version": "1.4.0", "profile": "hbr-shashb-linear-site",
       },
       "software": {"meganorm_version": "0.2.2", "python_version": "3.12.14"},
       "responses": [{"name": "roi", "unit": "V", "storage_key": "roi"}],
       "covariates": [{"name": "age", "kind": "continuous", "unit": "years"}],
       "batch_effects": [{
           "name": "site",
           "categories": [{"label": "A", "code": 0}, {"label": "B", "code": 1}],
       }],
       "preprocessing": {
           "modality": "MEG", "paradigm": "rest", "space": "sensor",
           "pipeline_version": "0.2.2",
           "config_sha256": "a" * 64,  # Replace with the real configuration hash.
           "description": "Describe the approved feature extraction settings.",
       },
       "metadata": {
           "title": "Reference model", "description": "Describe the model.",
           "authors": ["Author name"], "license": "CC-BY-4.0",
           "datasets": ["Dataset name"], "sites": ["A", "B"],
       },
       "lineage": {"operation": "fit", "parent": None},
       "capabilities": ["predict", "calibrate", "extend"],
   }

The software versions above are example provenance, not recommended versions.
``capture_runtime_versions()`` can capture the environment at training time.
Do not replace an existing model's training provenance with the environment
used later to export it. Native PCNToolkit objects do not reliably retain all
historical environment information, so this metadata remains the publisher's
responsibility. Compatibility is checked separately against the adapter's
audited producer/runtime pairs.

Privacy and file contents
-------------------------

``metadata_reviewed=True`` affirms that the public descriptions, feature names,
and site/category labels contain no information identifying individual
participants. Automated validation cannot establish this for arbitrary text.
Dataset and site names are permitted provenance.

Export reconstructs only approved model state. It excludes participant identifiers,
measurements, observation-indexed variables, prediction outputs, diagnostic groups,
and source paths. It retains fitted scaler statistics and necessary aggregate
site counts and covariate ranges. Unknown serialized fields and unexpected
posterior variables, coordinates, or attributes are rejected. Known native local
analysis state is excluded rather than copied.

The archive contains ``manifest.json``, a generated ``README.md``, a ``LICENSE``
declaration, shared and per-response model JSON, and (for HBR) a posterior-only
NetCDF3 file per response. The license file records the publisher's declaration; it is not an automatically generated
copy of the license's full legal text. No pickles or arbitrary attachments are
accepted. Portable archives are not native PCNToolkit save directories: use
``load_backend`` to reconstruct the native representation.

Limits and failures
-------------------

``BundleLimits`` accepts positive limits for archive bytes, extracted bytes,
JSON bytes, member count, and total posterior array bytes across all IDPs.
Defaults are 20 GiB, 80 GiB, 32 MiB, 100,000 members, and 512 MiB respectively. The initial format
also requires a canonical, uncompressed ZIP32 archive; ZIP64, multipart,
compressed, linked, and manually repacked containers are not accepted. The
container's ZIP32 limits apply even when a larger byte budget is configured.

Validation checks actual bytes as well as declared sizes and hashes. It rejects
extra members and ignored trailing data. It does not promise a formal privacy
guarantee against inference from learned parameters or a fixed total process
memory ceiling; array budgets bound stored array sizes, while reconstruction
requires additional working memory.

``validate_bundle`` returns a sanitized ``ValidationReport``. Export and load
raise sharing exceptions on failure. Error messages do not include rejected
values or source paths.
