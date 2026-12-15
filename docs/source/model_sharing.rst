Share and adapt a MEGaNorm reference model
==============================================

A MEGaNorm reference model starts with local recordings and their participant
information. Describe the datasets, choose a scientific Config, extract
features through Pipeline, and fit a NormativeModel from the resulting
FeatureDataset. The fitted model retains the processing recipe automatically.

Use the same Dataset, Config, Pipeline and model APIs as :doc:`getting_started`.
The complete `model-sharing notebook <https://github.com/ML4PNP/MEGaNorm/blob/main/notebooks/model_sharing_tutorial.ipynb>`_
includes an independent recipient workflow and optional child publication.

Process the reference cohorts
-----------------------------

Define two Dataset objects as in the tutorial, including each dataset's local
recording root, participant table and acquisition settings. The participant
tables provide numeric age in years, sex and the actual site labels.

Choose the scientific processing settings through Config and pass both datasets
to the same Pipeline:

.. code-block:: python

   from meganorm.API import Pipeline

   features = Pipeline(
       config=config,
       output_dir="reference_features",
       on_error="continue",
   ).run([reference_a, reference_b])

   print(features.processing)
   print(features.summary["datasets"])
   print(features.data.groupby("dataset").size())

Confirm that both intended reference cohorts contributed usable features.
Individual recording failures are reported; incompatible feature schemas are
errors. Combined tables use dataset-qualified participant IDs, while worker
processing retains the original recording IDs. Explicit site labels remain
unchanged. Resolve known duplicate people before splitting participants.

Fit and retain the model
------------------------

Select the response from the extracted feature names, then fit through the
ordinary MEGaNorm model API:

.. code-block:: python

   from meganorm.API import NormativeModel
   from pcntoolkit import HBR

   model = NormativeModel(
       estimator=HBR(cores=1, chains=4, draws=1000, tune=1000),
       covariates=["age"],
       batch_effects=["sex", "site"],
       output_dir="reference_model",
       save_plots=False,
   )
   results = model.fit(
       features,
       responses=[response],
       train_fraction=0.8,
       random_state=42,
   )
   print(results.metrics)
   model.diagnostics()

Keep both objects: ``model`` owns the fitted state and processing recipe;
``results`` contains the fit and evaluation outputs. Inspect convergence,
evaluation metrics and participant roles before using the model scientifically.
Each sex/site label in the evaluation subset must also occur in training.
Sampling settings are a starting point, not a convergence guarantee.

``diagnostics()`` returns one row per response with ``chains``, ``draws``,
``r_hat_max``, ``ess_bulk_min``, ``ess_tail_min`` and ``divergences``. It uses
the retained HBR posterior without modifying or refitting the model, including
when ``save_models=False``. Undefined statistics remain missing. Shared bundles
omit sampler statistics, so a fetched model reports missing divergence counts,
not zero. The detailed file-based ``model_diagnostics`` helper remains available.
Review diagnostics alongside model specification, data coverage and held-out
performance; this summary does not certify scientific validity.

Inspect the captured configuration
----------------------------------

.. code-block:: python

   recipe = model.recipe.to_dict()
   print(recipe["config"])
   print(recipe["input_profiles"])
   print(recipe["feature_names"])

   config_for_local_processing = model.config

The recipe captures the actual scientific configuration, input profiles and
feature names used during extraction. Local paths and participant records
remain separate. Scientific labels still require review before publication.
The local Config may include local resource bindings; it is not itself public
metadata. Changing the returned Config copy does not alter the fitted model's
captured recipe.

Fit from the returned FeatureDataset to retain provenance checks. Editing
selected feature values, covariates, batch labels or participant identifiers
after extraction invalidates those checks. Rerun the pipeline after changing
scientific processing settings. Plain DataFrames remain usable for local
modeling but do not establish a captured MEGaNorm processing recipe.

Declare input measurement units with the dataset
------------------------------------------------

Optional units describe user-supplied demographic measurements. Declare them
once when describing each dataset, for example:

.. code-block:: python

   reference_a = Dataset(
       name="reference_a", root="/path/to/reference_a", task="rest",
       extension=".fif", demographics="participants.tsv", device="MEGIN",
       units={"age": "years"},
   )

Use the same declaration for age in the second reference dataset and evaluation
datasets. The Pipeline retains these declarations. There are no unit arguments
on fit, predict or export, and no manual declarations for generated IDPs.
If units are omitted they remain unspecified. Conflicting declarations, or a
missing declaration for a modeled variable with known training units, are
errors. MEGaNorm does not convert values between units automatically.

Export and load a complete model locally
----------------------------------------

Review public model labels, dataset descriptions and attribution before export.
Only descriptions supplied explicitly below become public dataset metadata;
participant tables and internal dataset names are not copied automatically.

.. code-block:: python

   from meganorm.API import Share

   print(model.recipe.to_dict()["input_profiles"])
   public_metadata = {
       "title": "Sensor MEG normative reference",
       "description": "HBR reference of a sensor-level aperiodic exponent.",
       "authors": ["Example Research Group"],
       "license": "CC-BY-4.0",
       "datasets": [
           {"name": "Reference A", "description": "First reference cohort.",
            "input_profiles": ["input_001"]},
           {"name": "Reference B", "description": "Second reference cohort.",
            "input_profiles": ["input_001"]},
       ],
   }
   bundle = Share.export(
       model, output_dir="bundles",
       model_id="your-account/sensor-meg-reference", version="0.1.0",
       metadata=public_metadata, metadata_reviewed=True,
   )
   print(bundle.path, bundle.bundle_sha256)
   assert Share.validate(bundle).valid
   loaded_model = Share.load(bundle)

Replace the illustrative metadata with reviewed information and check that each
cohort references its captured acquisition profile. Export automatically packs
the fitted model, scientific Config, feature definitions, input profiles and
fitted transformations into a ZIP archive. It excludes recordings, participant
records, membership hashes, predictions, logs and private resource paths.

Loading returns the same ``NormativeModel`` type. It does not need the producer's
analysis directory. To load a copied archive, use
``Share.load(path, expected_sha256=retained_digest)``. Embedded hashes check
internal consistency; an independently retained digest identifies the expected
archive.

``output_dir`` is a reusable parent directory. For ``model_id="your-account/example-model"``
and ``version="0.1.0"``, exporting to ``bundles`` returns
``bundles/your-account/example-model/example-model-0.1.0.zip``. Rerunning the export replaces only that
local archive by default. Pass ``overwrite=False`` to protect an existing
archive; the resulting ``VersionConflictError`` identifies its path. Changing
the version retains both archives, and different model IDs share the same parent.
Replacement is atomic: export or validation failure preserves the previous
archive. Parent directories and other files are retained. Previously exported
bundles remain loadable at their original paths.

Local replacement does not change publication rules. Hugging Face and Zenodo
still reject different content submitted for an already published version;
publish changed content under a new version.

Publish and fetch a released model
----------------------------------

Install the optional sharing dependencies:

.. code-block:: bash

   python -m pip install --upgrade 'meganorm[sharing]'

Sharing supports ``huggingface_hub>=2.5.0,<2.6.0``. This permits updates within
2.5 while keeping one supported SDK series. Local modeling, export and loading
do not require the Hub client. Restart an existing notebook kernel after
upgrading the environment.

The first push creates a public model repository matching the exported
``model_id`` by default. Existing public, ungated repositories are reused.
MEGaNorm checks repository identity, visibility, gating and write access;
existing private or gated repositories are rejected without changing their
settings. Pass ``create_repo=False`` to require an existing repository.

If already authenticated through ``hf auth login`` or ``HF_TOKEN``, publish
the exported archive with:

.. code-block:: python

   reference_release = Share.push(bundle, metadata_reviewed=True)

Alternatively, supply credentials for just this push from a notebook:

.. code-block:: python

   from getpass import getpass

   reference_release = Share.push(
       bundle,
       token=getpass("Hugging Face access token: "),
       metadata_reviewed=True,
   )

``Share.push`` is noninteractive. An explicit token is used for that push only;
it does not invoke SDK login, change the active account or write to a credential
cache or Git credential store. With ``token=None``, the SDK discovers credentials
normally. Detached jobs can use ``HF_TOKEN`` supplied by their environment.
Do not hard-code tokens or put them in model metadata. Hugging Face tokens are
never supplied to Zenodo.

The account and token need write permission for the destination model repository.
Creating it also requires permission to create model repositories in that account
or organization namespace. A token limited to writing an existing repository may
lack creation permission; create the repository manually and grant write access,
or use credentials with the required namespace permissions.

Bundle validation and ``metadata_reviewed=True`` precede repository creation.
``dry_run=True`` remains fully local, even with ``create_repo=True`` and a token.
Authentication, missing-revision and network errors do not trigger creation.
An interrupted first push can be retried with the same bundle and destination.

Fetch the published reference:

.. code-block:: python

   download_dir = "downloaded_models"
   loaded_model = Share.fetch(
       "your-account/sensor-meg-reference", version="0.1.0",
       cache_dir=download_dir,
   )

``Share.push`` accepts a ModelBundle or archive path. It validates a private
snapshot and publishes those exact bytes. Public dataset descriptions, the
scientific Config and fitted model state travel together; no pipeline or
preprocessing arguments are supplied to push. Retain the exported bundle and
returned release receipt for reproducible reuse and recovery.

``Share.fetch`` returns an ordinary fitted NormativeModel directly. Pass its
Config to Pipeline and use its usual prediction or HBR adaptation methods.
Recipients do not need the producer's output directory or participant data.
Model operations accept ``verbosity="normal"`` (concise progress), ``"quiet"``
(warnings and errors only), or ``"debug"`` (backend messages and configured
sampling progress bars). These controls work identically for newly fitted and
fetched models and do not change sampling parameters or the processing recipe.
PyMC's repeated ``Sampling: []`` lines are informational messages about which
random variables are resampled; an empty list does not mean empty predictions.
They are hidden at the default verbosity.
The name/version request resolves to exact source commits and a bundle digest.
To reuse a previously retained exact receipt, call ``Share.fetch(reference_release)``.
There is no implicit latest-version selection.

Optional Zenodo archiving
~~~~~~~~~~~~~~~~~~~~~~~~~

The same push can also archive the identical bundle on Zenodo. Select one of
these choices before the first publication of each model/version:

.. list-table:: Publication destinations
   :header-rows: 1
   :widths: 35 65

   * - Argument
     - Result
   * - ``zenodo=None`` (default)
     - Hugging Face alone; no Zenodo client or archive operation.
   * - ``zenodo="production"``
     - Hugging Face and a published Zenodo version record.
   * - ``zenodo="sandbox"``
     - Hugging Face and a Zenodo sandbox test record. Hugging Face still uses its real public service.

For example, replace the push above with:

.. code-block:: python

   reference_release = Share.push(
       bundle, zenodo="production", metadata_reviewed=True,
   )
   print(reference_release.zenodo.version_doi)

Configure ``ZENODO_TOKEN`` for production or ``ZENODO_SANDBOX_TOKEN`` for sandbox
outside the notebook. Use an account with deposit upload/publication permissions.
The two environments have separate credentials. Public record and model
read/download requests are anonymous.

The destination choice is fixed for that release version. A completed Hub-only
version cannot be changed in place to add Zenodo, and an interrupted dual-provider
operation cannot be downgraded to Hub-only. Export a new version to change the
choice. Repeating the same bundle and destination resumes or verifies that exact
release; conflicting bytes for an existing version are rejected.

A successful call returns a PublishedRelease containing the exact Hub references,
bundle digest and optional Zenodo version reference. Completion means all
selected destinations were verified. The bundle itself is not rewritten to
insert its own DOI or source commit.

To publish a later archived version of the same model, pass the previous completed
release so the archive stays in the same Zenodo version family:

.. code-block:: python

   next_release = Share.push(
       next_bundle, zenodo="production", previous=reference_release,
       metadata_reviewed=True,
   )

The previous release must have an archive in the selected environment and belong
to the same model. A child published under its own model ID begins its own family;
it does not use this argument. Its scientific parent is already captured by
transfer or extension.

Exact downloads and offline reuse
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fetch by repository/version, a PublishedRelease, or an exact Zenodo version DOI
or ZenodoReference. A concept DOI identifies a family rather than one version
and is not accepted. The cache verifies identity, inventory, size and digest
before loading the supported model state. Local paths are not part of public
source receipts.

Choose the download directory with ``cache_dir=`` as above. If omitted, the
default is ``~/.cache/meganorm/models``. It stores downloaded bundles and exact
source receipts, not local recordings or predictions. Repeated fetches verify
and reuse those files. Deleting them requires a new online download before
offline reuse. New archives use the layout
``downloaded_models/your-account/sensor-meg-reference-0.1.0.zip``: the account
is the only directory above the archive, and its filename includes model name
and version. Different models and versions coexist. The ``refs/`` directory
holds verification receipts and coordination locks; retain it for offline fetch.
Older cache layouts remain readable without another download. Conflicting
archive content is rejected, never silently overwritten.

.. code-block:: python

   loaded_from_receipt = Share.fetch(
       reference_release, cache_dir=download_dir,
   )
   offline_model = Share.fetch(
       reference_release, cache_dir=download_dir, offline=True,
   )

Offline fetch re-verifies saved receipts and bytes without constructing provider
clients. A missing, damaged or inconsistent entry raises an error. When a release
has a verified Zenodo reference, an availability failure on the Hub may fall
back to that exact archive. Access denial, changed bytes and incompatible models
remain errors. Hub-only releases have no archival fallback.

Preview and recover publication
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   preview = Share.push(bundle, zenodo=None, dry_run=True)
   print(preview)

Dry run validates locally and reports the intended identity, files, destinations
and metadata-review state. It makes no provider calls and writes no publication
journal. It cannot certify remote permissions or availability.

If a push is interrupted, keep the same exported archive and repeat the same
request. The default local journal is retained under the user's MEGaNorm cache;
``state_dir=`` can choose another private location. Cooperating publishers use
conditional remote state as well as a local lock. No unfinished reservation
expires automatically.

.. list-table:: Recovery behavior
   :header-rows: 1
   :widths: 35 65

   * - Situation
     - Action
   * - Same release already complete
     - Verify it and return its existing receipt.
   * - Permission denied
     - Correct access and retry the same bundle and destination.
   * - Remote archive create/publish result uncertain
     - Reconcile the existing operation; do not create or publish another record blindly.
   * - Local journal lost after a Zenodo draft was created
     - Recover the exact draft through ``draft_id=`` after inspecting the account.
   * - Local journal lost before a reservation started work
     - Use ``recover_reserved=True`` to reclaim the observed reservation conditionally.
   * - Verified Hub payload recorded, local journal lost
     - Repeat the Hub-only push to verify its payload and finish immutable release metadata.
   * - Another version is still being published
     - Finish that operation before starting the next version in the repository.

Publication across two services is not an atomic transaction. Already uploaded
model bytes can be public even when the coordinated release is incomplete.
MEGaNorm preserves recoverable state and reports the failure; it does not delete
published artifacts or report incomplete work as successful.


Predict through the same model API
----------------------------------

Prepare independent evaluation recordings through the ordinary Pipeline using
the loaded model's Config. Use sex/site categories
represented during training. Pass the returned FeatureDataset directly:

.. code-block:: python

   evaluation_features = Pipeline(
       config=loaded_model.config, output_dir="evaluation_features", on_error="continue",
   ).run([evaluation_a, evaluation_b])

   predictions = model.predict(evaluation_features)
   loaded_predictions = loaded_model.predict(evaluation_features)
   print(loaded_predictions.predictions.head())
   print(loaded_predictions.z_scores.head())

Both models use their fitted scalers, bases and category encodings. Responses
must be present to compute z-scores. The method preserves participant order and
returns predictions in the original response scale. It checks pipeline recipe,
feature integrity and captured measurement units. It never refits the model.
An optional new ``output_dir`` saves local prediction and z-score CSVs.

The Config from either the original or loaded model privately retains the
expected recipe, profiles, resource identities and model-input units. Pipeline
checks every dataset before preprocessing or replacing existing outputs.
Scientific settings and processing runtime must match; errors identify the
affected fields. Local output settings may be adjusted.

New site/group labels are allowed during extraction, while direct prediction
requires categories represented in training. Contract mismatches are fatal even
with ``on_error="continue"``. Ordinary recording failures remain visible in the
processing report. Confirm that all intended cohorts contributed usable rows.

Use ``model.config`` directly or copy it with ``model_copy(deep=True)``. A
settings-only JSON file does not retain these automatic checks; obtain the
Config from the fitted or loaded model.

The local bundle format supports PCNToolkit 1.4.0 ordinary HBR with Normal or
SHASHb likelihoods, scalar priors and transferred coefficient priors whose
vector sizes match the fitted basis, linear effects with fixed slopes and optional
random intercepts, and linear, polynomial or B-spline bases. Ordinary BLR is
supported too. Standardization and identity scalers (``"id"`` or ``"none"``) are accepted. Unsupported
custom definitions are rejected without substituting a different model.
Transfer and extension support HBR; BLR adaptation is not exposed by this
interface. The current pipeline bundle schema is 2.
Regenerate experimental schema-1 bundles from their fitted models; there is no
legacy schema or model-only archive compatibility layer.

Adapt the reference model to your local dataset
-----------------------------------------------

Describe one local cohort with Dataset, extract its features once using the
loaded model's Config, then split participants into adaptation and held-out
test subsets. The participant table provides actual site/sex labels and the
same age-unit declaration as the reference:

Set ``line_freq`` to the local site's actual mains frequency. It may differ
from every reference cohort's frequency when the remaining input profile
matches (for example, BTI/50 Hz locally and BTI/60 Hz in the reference).
Preprocessing and local feature provenance use that frequency without changing
the fitted recipe. Device, event settings, required inputs, scientific Config,
features and covariate units must still be compatible. Age must be numeric and
use the reference's declared units; frequency compatibility does not convert it.

When a participant table omits ``site``, ``Dataset.name`` supplies the site label.
Explicit ``site`` labels are preserved, including multiple sites within one
dataset. Matching acquisition profiles do not merge HBR site categories.

.. code-block:: python

   local_dataset = Dataset(
       name="local_cohort", root="/path/to/local_meg",
       demographics="participants.tsv", task="rest", extension=".fif",
       device="MEGIN", line_freq=50, units={"age": "years"},
   )
   local_features = Pipeline(
       config=loaded_model.config, output_dir="local_features", on_error="continue",
   ).run(local_dataset)
   print(local_features.processing)
   print(local_features.summary)
   local_train, local_test = local_features.train_test_split(
       train_fraction=0.8, stratify=loaded_model.batch_effects, random_state=42,
   )
   local_model = loaded_model.transfer(local_train, output_dir="local_model")
   local_model.diagnostics()
   predictions = local_model.predict(local_test)

The split preserves verified feature values, Config, units and provenance;
it does not learn transformations or rewrite extraction files. The two subsets
have disjoint participants. Joint batch-label strata must be large enough for
the requested fraction, and test categories must occur in training. Inadequate
strata or previously edited features raise errors. Resolve repeated recordings
of the same known participant before using this splitter. Keep test
participants out of fitting and model-setting decisions. See :doc:`pipeline_provenance`.

``transfer`` uses information from the reference posterior as informative priors
for a new local fit. It preserves the reference processing recipe, input/output
scalers and fitted basis transformations. The child supports the batch categories
present in the local adaptation data; do not assume it retains absent reference
sites. Include all local categories needed for evaluation in the transfer cohort.
The reference and input FeatureDataset remain unchanged. The same method works
on the original fitted model and one restored by Share.load.

All modeled responses are retained. Missing, edited or nonfinite model inputs
are rejected, even if the original fit used ``missing="drop"``. Use a new output
directory outside the parent model and input directories. The local analysis
summary distinguishes observed participants from generated samples, and the
participant CSV contains only real local participants. Native fit metrics
are in-sample; evaluate held-out participants through ``predict``.

Alternatively, extend the reference
-----------------------------------

.. code-block:: python

   extended_model = loaded_model.extend(
       local_train, output_dir="extended_model",
   )
   extended_model.diagnostics()
   extended_predictions = extended_model.predict(local_test)

``extend`` combines local observations with samples generated by the reference
model, then refits the native model, scalers and bases. The scientific processing
Config stays unchanged. The default synthetic count is the parent's fitted
observation count; ``n_synth_samples=`` can supply a positive integer. Its value
changes the balance of reference and local data and is recorded in lineage.
Extension requires at least one batch-effect column in the current native
backend. If synthetic sampling omits a required category or produces invalid
values, adaptation fails without leaving a partial child.

Transfer and extension above are alternative operations on the same reference.
Do not treat the same local rows as fresh data for a second update. Extended
references support subsequent extension or transfer. Transferred local models
support prediction, simulation and sharing; further adaptation is deliberately unavailable
through this interface. Inspect ``model.capabilities`` for supported operations.

Share a child and retain its direct parent
------------------------------------------

.. code-block:: python

   local_metadata = {
       "title": "Locally adapted sensor MEG reference",
       "description": "Reference adapted using one local reference cohort.",
       "authors": ["Example Research Group"], "license": "CC-BY-4.0",
       "datasets": [{"name": "Local reference cohort",
                     "description": "Local transfer participants.",
                     "input_profiles": ["input_001"]}],
   }
   local_bundle = Share.export(
       local_model, output_dir="bundles",
       model_id="your-account/sensor-meg-local", version="0.1.0",
       metadata=local_metadata, metadata_reviewed=True,
   )
   local_release = Share.push(local_bundle, metadata_reviewed=True)
   restored_local_model = Share.fetch(local_release, cache_dir=download_dir)
   restored_predictions = restored_local_model.predict(local_test)
   print(restored_local_model.manifest.lineage)

A child bundle records the operation, immediate parent ID/version and exact
bundle checksum, plus the synthetic count for extension. It carries its own
usable fitted state: loading and prediction do not fetch or require its parent.
Only the direct parent is recorded; no nested model archive or participant
history is included. Each new child release needs its own identity/version and
reviewed descriptions. The same export/push/fetch calls apply to extended models.
Use ``Share.load(local_bundle)`` for local reuse without publication. A fetched
parent's exact source reference is retained automatically in the child's lineage;
loading the child does not require contacting that source.

Export the original reference before producing a shareable child, as above.
Successful export retains a private release receipt, and loaded or fetched
references already have one. Adaptation snapshots that receipt; re-exporting the parent
later cannot change an existing child's ancestry. An unreleased reference can
still be adapted locally, but exporting it later cannot establish the exact
release used by that earlier child; export first and repeat the adaptation.

Local models reject known reuse of fitting participants when their private
provenance establishes overlap. Public bundles intentionally contain no
participant-membership records, so a loaded model cannot detect overlap with
the producer's participants. Resolve known overlap and keep evaluation separate.

External processing resources
-----------------------------

Source-space recipes retain content hashes for required templates and custom
atlases. Supply reviewed public descriptors using ``resources=``:

.. code-block:: python

   resources = {
       "freesurfer_template_path": {
           "identifier": "doi:10.example/template", "version": "1.0",
           "citations": ["Public template citation"],
       },
   }

Keys must match the captured resources. Descriptors cannot replace their
captured hashes. Resource bytes and local bindings are excluded. Export rejects
missing, changed or unverifiable resources. A loaded ``model.config`` preserves
scientific options with these paths unbound; bind the necessary local resources
before raw-recording processing:

.. code-block:: python

   local_config = loaded_model.config
   local_config.freesurfer_template_path = "/local/resources/reference_template"
   local_config.parcellation_annot_fname = "/local/resources/reference_atlas.annot"
   local_config.freesurfer_home = "/local/installation/freesurfer"
   local_config.freesurfer_license = "/local/installation/license.txt"

   local_features = Pipeline(
       config=local_config, output_dir="local_source_features", on_error="continue",
   ).run([local_a, local_b])

Set only the bindings required by that model and installation. Relocated
resources must match the captured content. Template replay creates a verified
working copy per dataset under its managed ``Features/resources`` directory.
Template preparation and participant derivatives use that copy, leaving the
verified input unchanged. Allow disk space for one template copy per dataset.
Changes to the input resource during a run invalidate the result. Resource
bindings remain explicit; they are not automatically discovered or downloaded.

Prediction from already compatible features
needs no producer resource folder. A loaded model can be re-exported locally
with ``Share.export(loaded_model, output_dir=..., metadata_reviewed=True)``.
