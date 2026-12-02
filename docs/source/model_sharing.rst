Share a MEGaNorm reference model locally
========================================

A MEGaNorm reference model starts with local recordings and their participant
information. Describe the datasets, choose a scientific Config, extract
features through Pipeline, and fit a NormativeModel from the resulting
FeatureDataset. The fitted model retains the processing recipe automatically.

Use the same Dataset, Config, Pipeline and model APIs as :doc:`getting_started`.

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
       estimator=HBR(cores=1, chains=2, draws=500, tune=500),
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

Keep both objects: ``model`` owns the fitted state and processing recipe;
``results`` contains the fit and evaluation outputs. Inspect convergence,
evaluation metrics and participant roles before using the model scientifically.
Each sex/site label in the evaluation subset must also occur in training.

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
       model, output_dir="reference_bundle",
       model_id="your-account/sensor-meg-reference", version="0.1.0",
       metadata=public_metadata, metadata_reviewed=True,
   )
   print(bundle.path, bundle.bundle_sha256)
   assert Share.validate(bundle).valid
   loaded_model = Share.load(bundle)

Replace the illustrative metadata with reviewed information and check that each
cohort references its captured acquisition profile. Export automatically packs
the fitted model, scientific Config, feature definitions, input profiles and
fitted transformations into ``model.zip``. It excludes recordings, participant
records, membership hashes, predictions, logs and private resource paths.

Loading returns the same ``NormativeModel`` type. It does not need the producer's
analysis directory. To load a copied archive, use
``Share.load(path, expected_sha256=retained_digest)``. Embedded hashes check
internal consistency; an independently retained digest identifies the expected
archive. Existing export destinations are never overwritten.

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

The local alpha format supports PCNToolkit 1.4.0 ordinary HBR with Normal or
SHASHb likelihoods, scalar priors and transferred coefficient priors whose
vector sizes match the fitted basis, linear effects with fixed slopes and optional
random intercepts, and linear, polynomial or B-spline bases. Ordinary BLR is
supported too. Standardization and identity scalers (``"id"`` or ``"none"``) are accepted. Unsupported
custom definitions are rejected without substituting a different model.
Transfer and extension support HBR; BLR adaptation and network publication are
not exposed by this local interface. The current pipeline bundle schema is 2.
Regenerate experimental schema-1 bundles from their fitted models; there is no
legacy schema or model-only archive compatibility layer.

Adapt the reference model to your local dataset
-----------------------------------------------

Describe one local reference cohort with Dataset and extract its features using
the loaded model's Config. Use a separate cohort of different participants from
the same local site for evaluation. Both tables provide the actual site and sex
labels and the same age-unit declaration as the reference:

.. code-block:: python

   local_dataset = Dataset(
       name="local_transfer", root="/path/to/local_transfer_meg",
       demographics="participants.tsv", task="rest", extension=".fif",
       device="MEGIN", line_freq=50, units={"age": "years"},
   )
   evaluation_dataset = Dataset(
       name="local_evaluation", root="/path/to/local_evaluation_meg",
       demographics="participants.tsv", task="rest", extension=".fif",
       device="MEGIN", line_freq=50, units={"age": "years"},
   )
   local_features = Pipeline(
       config=loaded_model.config, output_dir="local_features", on_error="continue",
   ).run(local_dataset)
   print(local_features.processing)
   print(local_features.summary)

   local_model = loaded_model.transfer(local_features, output_dir="local_model")
   evaluation_features = Pipeline(
       config=local_model.config, output_dir="local_evaluation", on_error="continue",
   ).run(evaluation_dataset)
   predictions = local_model.predict(evaluation_features)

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
participant CSV contains only real local participants. Native fit diagnostics
are in-sample; evaluate independently through ``predict``.

Alternatively, extend the reference
-----------------------------------

.. code-block:: python

   extended_model = loaded_model.extend(
       local_features, output_dir="extended_model",
   )
   extended_predictions = extended_model.predict(evaluation_features)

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
support prediction and sharing; further adaptation is deliberately unavailable
in this alpha interface. Inspect ``model.capabilities`` for supported operations.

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
       local_model, output_dir="local_bundle",
       model_id="your-account/sensor-meg-local", version="0.1.0",
       metadata=local_metadata, metadata_reviewed=True,
   )
   restored_local_model = Share.load(local_bundle)
   restored_predictions = restored_local_model.predict(evaluation_features)
   print(restored_local_model.manifest.lineage)

A child bundle records the operation, immediate parent ID/version and exact
bundle checksum, plus the synthetic count for extension. It carries its own
usable fitted state: loading and prediction do not fetch or require its parent.
Only the direct parent is recorded; no nested model archive or participant
history is included. Each new child release needs its own identity/version and
reviewed descriptions. The same export/load calls apply to extended models.

Export the original reference before producing a shareable child, as above.
Successful export retains a private release receipt, and loaded references
already have one. Adaptation snapshots that receipt; re-exporting the parent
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
