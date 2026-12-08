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

   from meganorm.API import Pipeline, SlurmExecutor

   pipeline = Pipeline(config=config, output_dir=work / "reference_features")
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

   from meganorm.API import SlurmExecutor

   run = SlurmExecutor.open_run(work / "reference_features")
   print(run.status())
   features = run.collect()

In a notebook, ``run.status()`` displays the coordinator job ID and state above
a table of per-dataset counts and totals. ``print(run.status())`` gives a text
table. Use ``run.log_dir`` to find the logs. New runs keep coordinator output
and participant logs under ``<output_dir>/logs/<run-id>/``, with separate
dataset, participant and attempt folders. Existing runs use their original
log locations. A completed coordinator can have participant
failures. Inspect ``features.processing`` for individual outcomes.
Interrupting ``collect()`` stops the wait and you can collect again later.
Use ``run.cancel()`` to stop further submissions and request cancellation of
the coordinator and its active participant jobs. Completed outputs remain on
disk. If accounting has yet to confirm an in-flight submission, cancellation
reports its unique job name. Call ``cancel()`` again after SLURM records it.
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

   run = SlurmExecutor.open_run(work / "reference_features")
   retry = run.resubmit()  # retry using saved settings
   # Or, to correct only Aston1:
   # retry = run.resubmit(datasets=[aston_updated])
   print(retry.output_dir)  # save this path before closing the kernel

Once the call returns, SLURM owns the revision. In a fresh kernel, pass the
printed path to ``SlurmExecutor.open_run()`` and call ``collect()``. The original
output directory still opens the original run. Repeating an identical request
on the same parent reconnects to its revision. To retry failures from that
revision, call ``retry.resubmit()``.

The combined result keeps original cohort order and appends new cohorts in
the order supplied. An updated cohort is rediscovered. A changed rest block
requires new features for its participants, and a changed recording requires
new features for its participant. Missing previously recorded participants
stop submission. Keep the parent run directories and shared inputs available.
Revisions reference the validated participant outputs in those directories.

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
