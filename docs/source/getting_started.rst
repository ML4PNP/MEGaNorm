Getting Started
===============

This guide shows how to extract features from a cohort of MEG recordings and
fit a normative model. Each participant has a folder containing their
recording, and a participant table supplies their age and other information.
Use a cohort large enough for model training and evaluation.

Use Python 3.12 and install MEGaNorm:

.. code-block:: bash

   pip install meganorm

Your dataset can contain many participants, for example::

   dataset/
       participants.tsv
       sub-001/sub-001_task-rest_meg.fif
       sub-002/sub-002_task-rest_meg.fif
       sub-003/sub-003_task-rest_meg.fif
       ...
       sub-100/sub-100_task-rest_meg.fif

The participant table uses the same identifiers as the participant folders::

   participant_id    age    sex
   sub-001           24     F
   sub-002           31     M
   sub-003           45     F
   ...               ...   ...
   sub-100           67     M

The dots illustrate additional participants; they should not appear as rows
in the actual table. Store ``participants.tsv`` as a tab-separated file.

1. Describe your dataset
----------------------------

.. code-block:: python

   from pathlib import Path
   from meganorm.API import Config, Dataset, Pipeline, NormativeModel
   from pcntoolkit import HBR

   output_dir = Path("./meganorm_results")
   dataset = Dataset(
       name="my_cohort",
       root="/path/to/dataset",
       demographics="participants.tsv",
       participant_id="participant_id",
       task="rest",
       extension=".fif",
       device="MEGIN",
       line_freq=50,
   )

Replace ``root`` with your dataset directory. Set the task, file extension,
device, and line frequency to match your recordings. The example uses MEGIN
recordings with a 50 Hz line frequency. The participant table path is relative
to the dataset directory. Choose an output directory outside your dataset.

2. Choose processing settings
---------------------------------

.. code-block:: python

   config = Config(
       which_sensor="meg",
       which_layout="all",
       apply_source_localization=False,
   )

This example extracts sensor-level features averaged across channels. The
default settings include preprocessing such as ICA.
Choose settings appropriate for your recordings. If a participant has several
matching recordings, ``which_meg_session`` selects one; the default is the first.
See :doc:`configuration` to adjust settings or load them from a JSON file.

3. Extract features for the cohort
--------------------------------------

By default, participants are processed sequentially. For sensor-space
resting-state data, you can select SLURM to submit one job per participant.
Start the notebook or script on a host that can submit jobs, keep it running,
and use paths and a Python environment accessible on all compute nodes.

.. code-block:: python

   executor = None  # Process participants sequentially on this machine.
   # On SLURM, uncomment both lines and adjust resources for your cluster.
   # from meganorm.API import SlurmExecutor
   # executor = SlurmExecutor(partition="compute", memory="8G", time="01:00:00")

   pipeline = Pipeline(config=config, output_dir=output_dir)
   features = pipeline.run(dataset, executor=executor)
   print(features.data.head())
   print("Available features:", features.feature_names)
   print("Processing outcomes:")
   print(features.processing)

``features.data`` contains the extracted features and participant information.
Processing continues if an individual participant fails, and only successful
participants enter the feature table. Inspect ``features.processing`` for
failed participants and their log locations. If no participants succeed, the
pipeline raises an error. For serial execution, to stop at the first processing failure, use
``Pipeline(config=config, output_dir=output_dir, on_error="raise")``.

After a SLURM run, correct any participant failures and call
``features = pipeline.rerun()`` to recover them and retain successful results.

Starting a fresh serial extraction in the same output directory warns and replaces the
previous extraction results, including saved processing files. Use a different
output directory if you want to retain an earlier run.

4. Fit a normative model
----------------------------

Choose the feature you want to model. The first available feature is used below
only as an example.

.. code-block:: python

   response = features.feature_names[0]
   print("Modeling:", response)

   estimator = HBR(
       name="my_cohort_hbr",
       cores=1,
       chains=2,
       draws=500,
       tune=500,
       progressbar=True,
   )

   model = NormativeModel(
       estimator=estimator,
       covariates=["age"],
       batch_effects=["sex", "site"],
       output_dir=output_dir / "normative_model",
       name="my_cohort_model",
       save_plots=False,
   )
   results = model.fit(features, responses=[response], train_fraction=0.8, random_state=42)

   print(results.predictions.head())
   print(results.z_scores.head())
   print(results.metrics)

The example uses 80% of eligible participants for training and the remainder
for evaluation. Age must be numeric, and the selected model columns must have
no missing values. If your participant table has no ``site`` column, the dataset
name supplies it. Each sex/site label in the evaluation group must also occur
in the training group. Choose a supported split for your cohort.

``results.predictions`` contains predicted feature values for the evaluation
participants. ``results.z_scores`` describes their individual deviations from
the model, and ``results.metrics`` reports evaluation performance. Results are
saved under ``meganorm_results/normative_model/``.

The sampling settings are a starting example; check model diagnostics and
adjust them for your analysis. Fitting a new model into the same output directory
warns and replaces previous model results. Use a new directory to retain them.

Optional: combine several datasets
--------------------------------------

Describe each cohort separately and pass their list to the pipeline:

.. code-block:: python

   second_dataset = Dataset(
       name="second_cohort",
       root="/path/to/second_dataset",
       demographics="participants.tsv",
       participant_id="participant_id",
       task="rest",
       extension=".fif",
       device="MEGIN",
       line_freq=50,
   )

   combined_features = Pipeline(
       config=config,
       output_dir=Path("./combined_results"),
   ).run([dataset, second_dataset], executor=executor)

   print(combined_features.data.groupby("dataset").size())

Dataset names must be unique. Local participant identifiers may overlap:
combined tables use keys such as ``my_cohort::sub-001`` and
``second_cohort::sub-001``, with the original identifier in
``source_participant_id``. Reserved characters in the two key components are
percent-encoded. Recording workers and subject-specific anatomy retain the
original identifiers, with separate output directories for each dataset.
Single-dataset runs retain their existing identifiers.

Site and dataset are separate: an explicit ``site`` column is preserved; only
a missing site column falls back to the dataset name. Resolve known duplicate
people across cohorts before splitting for training and evaluation. Repeated
recording paths are rejected; changed identifiers or copied recordings cannot
establish that two rows describe different people.

Use compatible recordings and the same processing settings so extracted
features match. A feature-schema mismatch fails even with ``on_error="continue"``.
Check both ``combined_features.data.groupby("dataset").size()`` and
``combined_features.summary["datasets"]``: an entirely failed cohort is reported
and contributes no training rows. Use ``combined_features`` in place of
``features`` when fitting the combined model. If cohorts need different
scientific settings, process them separately.

Inspect the captured processing recipe
--------------------------------------

The pipeline records its scientific settings before processing. Fitting a
FeatureDataset carries this immutable recipe into the fitted model and results:

.. code-block:: python

   features.recipe.to_dict()  # Portable settings; no local roots or participant rows.
   model.recipe.sha256
   config_for_another_run = model.config

``model.config`` is an independent local Config; editing it does not change the
fitted model's recipe. The original model retains local resource bindings for
reuse on this machine. These paths are excluded from the portable recipe.
Feature or selected-model-column edits invalidate captured provenance; rerun
the pipeline, or use ``features.to_dataframe()`` for a local fit without a
pipeline-sharing contract. Row reordering and the ordinary fit split/missing-row
options remain supported. See :doc:`pipeline_provenance` for captured configuration and provenance details.

Further examples
--------------------

The ``notebooks/getting_started.ipynb`` notebook follows this guide. For more
processing options, see :doc:`meganorm.API` and :doc:`configuration`.
For model choices and diagnostics, see the
`PCNtoolkit tutorials
<https://pcntoolkit.readthedocs.io/en/stable/pages/tutorials.html>`_.
