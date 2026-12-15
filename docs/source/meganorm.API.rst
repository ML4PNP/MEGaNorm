Local scientific API
====================

The canonical import path is ``meganorm.API`` (uppercase ``API``). The existing
``Config`` is re-exported. Compatibility aliases
are also available at the package root. Local extraction is sequential and
continues after participant failures by default; use ``on_error="raise"`` to
stop at the first processing failure. See :doc:`getting_started` for
multi-dataset examples, result interpretation, and rerun cleanup behavior.
See :doc:`configuration` for processing settings and JSON configuration files,
and :doc:`erp_quickstart` for EEG ERP extraction.

SLURM participant jobs
----------------------

On a shared SLURM installation, use the same Python environment and absolute
paths on the submission host and compute nodes. The coordinator uses
``sbatch``, ``sacct``, ``squeue`` and ``scancel``. Keep the Python session alive
during each synchronous call.

.. code:: python

   from meganorm.API import Pipeline, SlurmExecutor

   executor = SlurmExecutor(partition="compute", memory="8G", time="01:00:00",
                            cpus_per_task=1, max_retries=2)
   pipeline = Pipeline(config=config, output_dir=output_dir)
   features = pipeline.run(datasets, executor=executor)

After preflight for every dataset, the executor offers one participant from each
cohort in turn to a shared submission window. SLURM schedules the accepted jobs.
A slow first cohort can still be running when later cohorts start. Results
retain dataset input order and participant manifest order. Set
``dataset_wise=True`` on the executor to finish and collect each cohort before
submitting the next. Recovery reuses the original scheduling mode, including
dataset-wise scheduling for runs created before this option was available.

Sensor-space
resting-state extraction is supported. A node failure, boot failure or
preemption can trigger up to ``max_retries`` additional submissions per
participant (default zero). After other failures, inspect ``processing.csv``
for the participant outcome, job ID and log paths. A SLURM accounting delay
can leave jobs unresolved. If a submission quota persists after backoff,
the coordinator records the deferred work. Recovery can submit that backlog
without duplicating jobs already accepted by SLURM.

Call ``pipeline.rerun()`` to reconcile outstanding jobs and give confirmed
failures one further attempt. It returns a combined feature dataset in
manifest order and preserves accepted participant files. Supply
``executor=SlurmExecutor(...)`` to request different resources. After a kernel
restart, reconstruct the pipeline with the original config and output
directory. Keep the private ``.meganorm-slurm`` directory alongside the
outputs because it holds the attempt history and the published files' targets.
See :doc:`getting_started` for a two-cohort example.

Detached submission from a notebook
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To close the notebook while jobs are queued or running, submit the pipeline
to a SLURM coordinator. Once ``submit()`` returns, SLURM owns the coordinator
job and the kernel can shut down immediately.

.. code-block:: python

   from pathlib import Path
   from meganorm.API import Pipeline, SlurmExecutor

   project_dir = Path("/shared/path/to/meg-project")

   pipeline = Pipeline(config=config, output_dir=project_dir / "features" / "reference")
   executor = SlurmExecutor(memory="8G", time="05:00:00")
   run = executor.submit(pipeline, datasets, coordinator_time="1-00:00:00")
   print(run.status())

The coordinator runs on a compute node and needs permission to submit and
monitor participant jobs from that node. It uses one CPU and the executor's
partition, account and memory. Choose a coordinator time limit that covers
participant queueing, processing, retries and final aggregation. The default
uses the executor's time limit. Use a fresh shared output directory for an
independent run. Repeating the same detached submission in its output directory
reconnects to the recorded run.

In a fresh kernel, supply just the output directory:

.. code-block:: python

   from pathlib import Path
   from meganorm.API import SlurmExecutor

   project_dir = Path("/shared/path/to/meg-project")

   run = SlurmExecutor.open_run(project_dir / "features" / "reference")
   print(run.status())
   features = run.collect()

In a notebook, ``run.status()`` displays the coordinator job ID and state above
a table of per-dataset counts and totals. ``print(run.status())`` gives a text
table. The Reused column counts validated participants carried forward.
Coordinator output is in ``<output_dir>/logs/coordinator.out`` and
``coordinator.err``. Each participant has one log directory, for example
``<output_dir>/logs/Aston1/sub-ast1_001/``. Previous logs stay readable while
a replacement is queued. Starting that job replaces its logs. A completed
coordinator can have participant
failures. Inspect ``features.processing`` for individual outcomes.
Interrupting ``collect()`` stops the wait and you can collect again later.
Use ``run.cancel()`` to stop further submissions and request cancellation of
the coordinator and its active participant jobs. Completed outputs remain on
disk. If accounting has yet to confirm an in-flight submission, cancellation
reports its unique job name. Call ``cancel()`` again after SLURM records it.
After cancellation, ``status()`` checks outstanding participant jobs against
SLURM. A job still active after the request is sent appears as Cancelling.
A confirmed cancellation appears as Cancelled. Missing accounting records
appear as Unknown. Participants never submitted remain Not Submitted.
If the coordinator fails, inspect the reported state and coordinator
error log. For a recoverable failure, recreate the original pipeline and call
``pipeline.rerun()`` to reconcile accepted jobs and recover eligible work.

Selective detached resubmission
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reopen the original output directory and choose one of the following calls.
A plain retry uses the saved settings and retries eligible failures. Cancelled
jobs stay cancelled. Supplying datasets limits new participant jobs to those
cohorts. Use the original dataset name to correct its settings, or a new name
to append a cohort.

.. code-block:: python

   run = SlurmExecutor.open_run(project_dir / "features" / "reference")
   run.resubmit()  # retry eligible participants using the latest accepted settings
   print(run.status())
   features = run.collect()

To correct a cohort, use ``run.resubmit(datasets=[aston_updated])``. Passing the
full dataset list checks all supplied cohorts. An unchanged, validated
participant keeps its features and logs. A changed rest block invalidates
features for the affected participants. Missing previously registered
participants stop the update. A new cohort is appended to the combined result.

Once submission returns, you can close the kernel. Reopen the **same output
directory** to monitor or collect. Both ``run`` and ``retry = run.resubmit()``
refer to the current run. Repeating an active repair reconnects to its
coordinator. After it finishes, the same request retries remaining eligible
failures. A fully successful, unchanged run needs no scheduler jobs.

For an older run, open the original directory. MEGaNorm follows the recorded
parent-child relationships to the latest unambiguous revision and uses its
accepted settings. Keep the legacy directories on disk because validated
outputs can still reference them. If several branches compete, the error lists
their output directories so you can select the intended scientific state.

Detached HBR fitting
--------------------

Keep extraction and model runs under one project directory. Pass the pipeline
and datasets to ``submit()`` for extraction, or the model and collected features
for fitting. Choose an empty directory for a new fit. All response
batches use the same participant split and scientific settings. In the
:download:`parallel execution tutorial <../../notebooks/parallel_execution_tutorial.ipynb>`,
the model includes every IDP returned by extraction.

.. code-block:: python

   from pcntoolkit import HBR
   from meganorm.API import NormativeModel, SlurmExecutor

   model_dir = project_dir / "models" / "reference"
   model = NormativeModel(
       estimator=HBR(chains=4, cores=2), covariates=["age"],
       batch_effects=["sex", "site"], output_dir=model_dir, save_plots=False,
   )
   fit = SlurmExecutor(cpus_per_task=2).submit(
       model, features, responses=list(features.feature_names), batch_size=2,
   )

After submission returns you can close the kernel. In a fresh kernel, import
``SlurmExecutor`` and reopen the same directory with ``fit = SlurmExecutor.open_run(model_dir)``.
Inspect ``fit.status()`` for each batch's responses, scheduler state, job ID
and stderr path. Call ``model, results = fit.collect()`` to wait and validate
the entire fit. Interrupting collection leaves active jobs running.
``fit.resubmit()`` retries eligible failures and retains completed batches.
``fit.cancel()`` requests cancellation of active jobs. Python checkpoints
contain local training data. Only reopen your own trusted run directory.
Use ``Share.export`` to create the portable model bundle.

Local and SLURM fit outputs
---------------------------

In the fit directory, ``model/`` contains the PCNtoolkit model definition and
one folder per fitted IDP when model saving is enabled. ``analysis_summary.json``
records the fit settings and split sizes. Under ``results/``, ``participants.csv``
records split membership and exclusions. For each available split, MEGaNorm
writes predictions and z-scores, for example ``predictions_train.csv`` and
``z_scores_test.csv``. With evaluation enabled, ``metrics_train.csv`` describes
in-sample performance and ``metrics_test.csv`` describes held-out performance.
A training-only fit produces only training tables.

Use ``results.paths["z_scores_train"]`` or ``results.paths["z_scores_test"]``
for the corresponding CSV. The existing ``results.z_scores``,
``results.predictions``, ``results.metrics`` and their unsuffixed path keys
still refer to the held-out split when present.

Centiles and log probabilities are available on ``results.train`` and
``results.test`` when that split exists. Set ``save_native_results=True`` on
``NormativeModel`` to also export the native PCNtoolkit CSVs in
``results/native/``. This option applies equally to local and detached fits.
Existing detached fits reopen from their original run directory and retain
their original paths, including after a retry.

Detached prediction, transfer and extension
-------------------------------------------

For a fitted HBR model, select ``operation="predict"``, ``"transfer"`` or
``"extend"`` and supply a new ``output_dir``. Omitting ``operation`` retains
the existing fitting behavior. All fitted IDPs are processed in response
batches; each job contains at most ``batch_size`` IDPs. Input validation happens
before submission. The saved model and feature snapshots remain unchanged by
later edits to notebook variables.

Extract local features using ``reference_model.config``, then split them into
training and test participants from the same acquisition sites:

.. code-block:: python

   local_train, local_test = local_features.train_test_split(
       stratify=reference_model.batch_effects, random_state=42,
   )
   transfer = executor.submit(
       reference_model, local_train, operation="transfer",
       output_dir=project_dir / "models" / "transferred", batch_size=2,
       verbosity="normal",
   )

.. code-block:: python

   transfer = SlurmExecutor.open_run(project_dir / "models" / "transferred")
   local_model = transfer.collect()
   prediction = executor.submit(
       local_model, local_test, operation="predict",
       output_dir=project_dir / "predictions" / "local", batch_size=2,
   )

.. code-block:: python

   prediction = SlurmExecutor.open_run(project_dir / "predictions" / "local")
   predictions = prediction.collect()

Prediction returns ``PredictionResults`` with predictions and z-scores in the
original participant and response order. Unknown site or other batch categories
require transfer or extension first. Transfer and extension return a complete
``NormativeModel`` supporting the same sharing API as inline models. Export or
fetch the reference before submitting adaptation if the child will be shared;
its parent release identity is captured at submission. No partial model is
returned while a response batch is incomplete.

To extend instead, submit the original reference with ``operation="extend"``
and a separate model output directory. Extension retains reference and local
batch categories. Its optional ``n_synth_samples`` defaults to the reference's
fitted observation count. Native covariate and batch sampling prepares a shared
synthetic design once; workers synthesize the IDP values and fit the extended
models. The reference recipe and parent release identity are retained.

All model operations support ``status()``, ``resubmit()``, ``cancel()`` and
``SlurmExecutor.open_run(output_dir)``. Retry uses saved scientific inputs and
retains validated successes; an optional replacement executor can change job
resources. Confirmed cancellations remain cancelled. Collection can be repeated
without launching jobs. ``verbosity="quiet"``, ``"normal"`` or ``"debug"``
controls worker messages while preserving warnings and errors. Existing inline
``model.predict()``, ``model.transfer()`` and ``model.extend()`` remain available.

Simulating fitted IDPs
----------------------

A fitted or fetched model can generate a synthetic cohort without recordings.
Inspect ``model.simulation_inputs`` for the covariates and batch labels.
``model.response_table`` lists fitted IDPs in order with available spatial
annotations. An omitted response selection includes every fitted IDP.
For a regional model, for example, use
``model.select_responses(feature="Exponent", regions=["frontal"])`` with
the exact labels in the table. Use ``channels`` for channel-level fits.
A whole-head average has no individual channel or region to select.

.. code:: python

   samples = model.simulate(
       n=50, covariates={"age": (20, 30), "sex": [0, 1]}, random_state=42
   )

This example assumes sex was fitted as a numeric covariate. For sex fitted
as a batch effect, pass the fitted labels in ``batch_effects`` instead.
A tuple draws uniformly over a continuous interval, a list selects discrete
values, and a scalar fixes a value. The total is 50 participants. By default,
each batch or discrete covariate includes every eligible level when the
cohort is large enough. Additional batch draws use fitted marginal counts.
Additional categorical covariate draws use equal probabilities. Continuous
defaults use the intersection of fitted ranges for the assigned batch labels.

Declare encoded categorical predictors at fit time using
``categorical_covariates=["sex", ...]``. By default a numeric covariate named
sex is treated as categorical. Existing bundles without this declaration
need an explicit set of codes for a sex covariate. Batch levels are recorded
separately. Batch dimensions are sampled independently, so specify an explicit
design when joint frequencies or particular combinations matter.

Pass a DataFrame containing exactly the fitted covariate and batch columns to
simulate a fixed design. Alternatively supply ``groups`` with an ``n`` in
each group and optional covariate or batch overrides, for example
``groups=[{"n": 20, "covariates": {"age": 25}}, {"n": 30, "covariates": {"age": 45}}]``.
The result is a pandas DataFrame indexed by synthetic IDs, with one row per
design row and one column per selected response in its original units.
Each IDP has its own conditional draw. Cross-IDP residual covariance is
outside the fitted univariate models.

For detached simulation pass the same design settings to
``executor.submit(model, operation="simulate", output_dir=..., batch_size=...)``.
Reopen the run directory with ``SlurmExecutor.open_run()``. A retry uses
the original design and seed. Collection writes ``simulation.csv`` and
``simulation.json`` there. The latter records the seed, model identity,
available release identity and bundle digest, and the ordered responses.

.. automodule:: meganorm.API.datasets
   :members: Dataset

.. automodule:: meganorm.API.pipeline
   :members: Pipeline

.. automodule:: meganorm.API.modeling
   :members: NormativeModel

.. automodule:: meganorm.API.sharing
   :members: Share

.. autofunction:: meganorm.utils.synthetic.make_cohort

.. automodule:: meganorm.API.results
   :members: FeatureDataset, NormativeResults, PredictionResults

ERP results and plotting
------------------------

``ERPResult``, ``load_erp_result`` and ``extract_recording`` are available from
``meganorm.API``. A cohort ``FeatureDataset`` provides ``load_erp`` and
``plot_erp`` for saved participant responses:

.. code:: python

   import matplotlib.pyplot as plt
   from meganorm.API import ERPResult, extract_recording, load_erp_result

   participant = result.load_erp("sub-001")
   fig, axes = participant.plot(channels=("Cz", "Pz"), show=False)
   plt.show()
   # Or: fig, axes = result.plot_erp("sub-001", channels=("Cz", "Pz"), show=True)

``Dataset.extract_erp("sub-001", config=config)`` returns an ``ERPResult``
with in-memory epochs using dataset discovery, session selection and metadata.
It writes no files. Participant IDs must be exact strings from discovery;
numeric IDs are not converted to folder names.

``ERPResult.save(directory, report=True, figures=False, overwrite=False)``
exports condition averages, stored features/QC and component metadata, with
optional HTML reports and figures. ``load_erp_result(directory)`` reopens
these outputs without recalculating measurements. Reloaded ``epochs`` is
``None`` because FIF saves averages, not trials. See :doc:`erp_quickstart`
for output flags, report locations and standalone examples.

``ERPResult.features`` contains the original IDPs; ``qc`` explains trial
counts and unavailable measurements. With ``config.erp.bootstrap=True``,
``ERPResult.bootstrap`` holds ``idps``, ``waveforms`` and ``provenance``;
it is otherwise ``None``. The top-level ``config.random_state`` controls
sampling. Saved summaries reload with the participant and appear in plots
and reports. Their median/p05/p95 are descriptive bootstrap summaries and
never replace original feature values. A cohort ``FeatureDataset`` exposes
these through ``load_erp(participant_id).bootstrap``.

.. autoclass:: meganorm.src.erp.ERPResult
   :members: plot, save

.. autofunction:: meganorm.API.load_erp_result

.. autofunction:: meganorm.API.extract_recording

Advanced dataset options
------------------------

``Dataset(options=...)`` accepts the existing discovery inputs:
``empty_room_task``, ``empty_room_path``, ``empty_room_ending``, ``surfaces_dir``,
``event_file_path``, ``event_file_task``, ``event_file_ending``,
``event_of_interest``, ``trans_path``, ``pos_path``, ``pos_file_ending``,
``annotation_path``, ``annotaion_task_name`` (legacy spelling),
``annotation_ending``, and ``layout_path``. Other keys are rejected.

These remain acquisition-specific compatibility settings; the first local
example needs none of them. Optional paths resolve against the dataset root.

Configured auxiliary inputs must include the complete option group and match
every participant; missing matches fail before processing. Omit unused groups.
Literal glob characters (``*``, ``?``, ``[``, ``]``) in paths are unsupported and
rejected to prevent incorrect participant associations.

Annotation files are looked up under ``annotation_path/<participant_id>/``
using an exact folder-name match, so ``sub-1`` cannot inherit ``sub-10`` files.

Response column names must be portable directory names, unique ignoring case.
Avoid path separators, control characters, Windows reserved names, and trailing
dots or spaces. ``normative_model.json`` is reserved for saved model metadata.
Scientific labels with spaces, brackets, and units remain supported.
