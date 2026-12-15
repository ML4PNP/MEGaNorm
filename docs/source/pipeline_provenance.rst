Pipeline provenance
===================

Pipeline captures scientific provenance and retains it on the fitted
``NormativeModel``. The ``fit`` method returns ``NormativeResults``. Processing
uses the ordinary ``Pipeline`` for every dataset. See :doc:`model_sharing` for
local model export, loading and reuse.

Two cohorts through one fit
---------------------------

Define the datasets and Config as in :doc:`getting_started`, then use:

.. code-block:: python

   from meganorm.API import Pipeline, NormativeModel
   from pcntoolkit import HBR

   features = Pipeline(
       config=config,
       output_dir="reference_features",
       on_error="continue",
   ).run([dataset, second_dataset])

   print(features.data.groupby("dataset").size())
   print(features.summary["datasets"])
   # Confirm usable rows from both intended reference cohorts before fitting.

   model = NormativeModel(
       estimator=HBR(cores=1, chains=2, draws=500, tune=500),
       covariates=["age"],
       batch_effects=["sex", "site"],
       output_dir="reference_model",
       save_plots=False,
   )
   results = model.fit(
       features, responses=[features.feature_names[0]],
       train_fraction=0.8, random_state=42,
   )
   model.recipe.to_dict()
   config_for_another_run = model.config

The sampling settings illustrate the API. Evaluate convergence and scientific
validity separately. Feature selection should follow the intended analysis.

What is captured
----------------

``features.recipe``, ``model.recipe`` and ``results.recipe`` expose the portable
snapshot. ``to_dict()`` returns a copy. The recipe contains scientific Config
settings, typed ERP definitions, acquisition/input profiles, feature names,
declared resource fingerprints and processing dependency versions. Profile IDs
are anonymous; internal dataset names, participant rows, local paths and private
consistency fingerprints are excluded. Scientific labels are not automatically
certified for publication: public metadata review remains necessary.

Only profiles contributing usable feature rows remain in a completed recipe.
MEG device inference uses the processing engine's rules on the selected
recordings. Dataset settings, discovery manifests and worker configurations
are captured before processing, so editing the original objects cannot change
later participants or cohorts in that run.

For a new dataset, ``Dataset.line_freq`` describes the local recording site's
mains frequency. A BTI/50 Hz cohort can reuse a BTI/60 Hz reference when the rest
of its input profile matches. Preprocessing uses the local frequency and records
it in feature provenance; the fitted recipe stays unchanged. Device, events,
required inputs, scientific settings, feature definitions and covariate units
are still checked. This applies to local and SLURM execution and to transfer.
Recovery of an existing extraction retains exact frequency checks: a changed
frequency cannot reuse that cohort's previous extraction results.

Local output flags and installation paths are excluded; shared atlases and
templates are represented by content digests rather than filesystem paths.
For an independently constructed Config, missing, changing or symlinked resources
are marked unverified without blocking an otherwise supported local processing
operation. They cannot establish a portable sharing contract. A Config obtained
from a fitted model rejects incompatible resources before replay. Subject anatomy and recording-specific resources
remain local inputs.

Private consistency checks detect changed selected model columns and known
participant overlap between training and explicit test runs, including a
single-dataset run compared with a combined run. The actual participant-ID
column is also checked when a custom identifier is used. Disjoint, verified
explicit training and test cohorts that reuse local IDs receive ``train::``
and ``test::`` prefixes before model preparation. The fitted wrapper retains
private source records and the observed train/test/excluded roles independently
of the editable results table. These checks do not identify
the same person under different source roots or identifiers. A plain DataFrame
can still be fitted locally; its model has no captured recipe and ``model.config``
raises an explanatory error.

Split extracted participants
----------------------------

Use ``features.train_test_split(train_fraction=0.8, stratify=model.batch_effects,
random_state=42)`` to obtain independent training and test FeatureDatasets.
The method validates the full source before deriving subset provenance, retains
unchanged values, recipe and measurement units, and restricts membership and
row metadata to each subset. Both subsets preserve source row order. Their
paths still identify the original extraction files; those files are unchanged.

Stratification uses joint categorical groups, reports insufficient group sizes,
and ensures every test batch label is represented in training. It is optional
for general splitting; model prediction still validates supported categories.
No imputation, scaling or other learned transformation runs during the split.
The method requires one row per known participant and rejects repeated
physical membership rather than splitting that person across subsets. It cannot
recognize a person recorded under unrelated roots or identifiers.

Only training rows should enter transfer or extension. Ordinary per-recording
processing may run before this split. Learned cross-participant preprocessing
requires a separate training-only fit and test application.
Manually slicing ``features.data`` does not update provenance and cannot replace
this method. A provenance-free table cannot be upgraded by splitting it.

Multi-dataset outputs
---------------------

Combined tables use dataset-qualified keys; ``source_participant_id`` retains
each recording's identifier. Cohort workers use separate directories, preserving
local anatomy and demographic lookups. A completely failed cohort is visible in
the combined processing report and per-dataset summary. If every cohort fails,
the pipeline raises. Incompatible feature schemas always raise.

For new local and SLURM resting-state runs, each dataset has a directory
under ``Features/``. Its ``participants/`` directory holds one feature CSV per
participant. All dataset directories are created after preflight. On SLURM,
the coordinator validates and publishes each completed participant on its
next scheduler poll. A later cohort can therefore have visible CSVs while
the first cohort is still running. Collection preserves the input dataset
order and each dataset's manifest order. Requested figures and saved data appear under ``plots/`` and
``derivatives/``. The combined manifest, processing table, configuration and
summary are at the extraction run root. Look up a participant in
``processing.csv`` for the published feature and log paths. Participant logs
are under ``logs/<dataset>/<participant>/``. Detached coordinator logs are
directly under ``logs/``. Dataset path components use the same encoding in
both trees. Reopening or repairing an older checkpoint retains its layout.

REST reruns retain the existing warning/replacement behavior. ERP runs use unique
run directories so prior outputs remain available. ``features.load_erp`` accepts
the qualified combined-table key and resolves the original participant output.
The returned single-participant ERP result retains its recording-level ID.
Combined ERP runs also retain QC, schema, dataset settings and optional report
paths. ERP child runs live inside the managed ``Features/cohorts`` directory; an
unrelated ``datasets`` directory is never a cleanup target.

Correct or replace a SLURM extraction
-------------------------------------

Reopening a run restores its saved Dataset settings. Editing a Dataset variable
in a notebook does not update that checkpoint. Supply the corrected Dataset
with the same name when resubmitting:

.. code-block:: python

   run = SlurmExecutor.open_run(pipeline.output_dir)
   local_dataset.line_freq = 50
   run.resubmit(datasets=[local_dataset])
   features = run.collect()

Changed recordings or processing settings invalidate the affected extractions,
including previously completed participants. Unchanged validated results are
reused. A plain ``run.resubmit()`` retries eligible failures using the saved
settings; it does not force successful participants to run again.

To force recomputation with unchanged settings, use ``overwrite=True``:

.. code-block:: python

   # Recompute every participant in this dataset; retain the other cohorts.
   run.resubmit(datasets=[local_dataset], overwrite=True)
   features = run.collect()

   # Alternatively, recompute every saved dataset.
   run.resubmit(overwrite=True)

To restart the entire extraction with a complete dataset list and the Pipeline
configuration supplied now, submit into the same run directory:

.. code-block:: python

   run = executor.submit(pipeline, datasets, overwrite=True)
   features = run.collect()

This full restart does not retain omitted cohorts in the combined result. Both
entry points default to ``overwrite=False``. Repeating an identical ``submit``
without overwrite reconnects to the existing run; changed settings require
explicit resubmission, overwrite, or a new output directory.

Overwrite validates inputs and the fitted-model contract before acceptance.
Active or unresolved coordinator/participant jobs block replacement, including
concurrent overwrite requests. Wait for completion or cancel and confirm the
jobs have stopped before retrying. Overwrite affects managed extraction outputs
in that run directory, never the parent project directory, raw recordings or
sibling model runs. Prior outputs remain until the replacement coordinator or
worker starts; overwrite is not a backup. A failed replacement participant is
reported as failed and cannot reuse its stale measurements. Recover eligible
failures with a plain ``run.resubmit()``.

Replay a captured recipe
------------------------

Pass ``config=model.config`` or ``config=loaded_model.config`` to the ordinary
Pipeline. Both carry the same private immutable validation metadata, without
posterior or participant state. It survives supported Config copies and internal
Pipeline validation. It is not part of settings JSON; obtain it from the model.

Pipeline checks all cohorts before clearing outputs or starting workers. It
requires the captured scientific settings, runtime, supported input profiles,
resource identities and declared model-input units. Extraction-derived inputs
are checked after processing. New site/group labels can be extracted, while
direct prediction requires groups represented in the fitted model.

Local output settings and installation/resource paths may be changed. Required
resources must retain identical content. Source-template derivatives are written
to verified working copies, one per dataset, rather than into the input template.
Allow disk space for these copies. Changes to reference inputs during processing
invalidate the run.

Scientific contract failures always raise, including with ``on_error="continue"``.
When detected after processing starts, diagnostic reports mark the run rejected
and report zero usable collected rows. Ordinary recording failures retain the
existing reporting behavior. A successful FeatureDataset captures the actual
local run; model prediction checks its provenance again.

Provenance after transfer and extension
---------------------------------------

``model.transfer(features, output_dir=...)`` and ``model.extend(features,
output_dir=...)`` return independent fitted models. Each child inherits the
reference scientific recipe and preserves local resource bindings from the
compatible feature extraction. Its private fitting provenance separately records
the actual local FeatureDataset and fitting participants. Generated reference
observations used by extension are never represented as extracted recordings.

Known fitting membership is retained privately across local updates, allowing
overlap checks without treating unrelated cohorts with the same local numbering
as the same people. These records and identifiers are excluded from export.
After loading a public bundle, producer membership is unavailable.

Portable lineage contains only the immediate released parent's ID/version and
bundle checksum, the operation, and its essential settings. A new child must
capture that release before adaptation, and must use its own release identity.
The child remains usable without the parent's files. See :doc:`model_sharing`
for the complete extraction, adaptation, independent evaluation and sharing flow.
