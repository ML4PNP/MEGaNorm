What's new
==========

Changes in v0.2.3
-----------------

EEG event-related potentials (early alpha)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ERP workflow supports local dataset-level EEG processing, configurable
component measurements, explicit QC, reusable saved averages and HTML reports.
Optional bootstrap summaries quantify variation across resampled retained
trials; the original IDPs always remain the modeling values. The existing
global random seed controls stochastic ERP processing and bootstrap sampling.

Conditions can pool trigger codes and measurements can use named scalp regions.
ERP peak IDPs use two-sided local extrema; windows without a qualifying peak
retain their means and report missing peak measurements with QC. Reports use
multiple waveform pages and retain the original saved measurements.

EEG referencing defaults to average reference and also supports explicitly
selected reference electrodes, including verified mastoids. Reference metadata
are saved and displayed in participant reports. ICA preserves the requested
final reference. Importing MEGaNorm no longer suppresses all Python warnings.
Specparam channel fitting now runs serially to avoid unsafe forks from threaded
applications; large channel sets may take longer, without changing fit settings.

See :doc:`erp_quickstart` for a complete workflow and :doc:`configuration` for
settings. ERP source localization, execution through the existing SLURM runner,
and automatic pooling of recordings are not supported. The cohort pipeline
saves condition averages and measurements, without raw signals or individual
epochs.

Compatibility and bug fixes
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Review these changes before combining results from different versions:

* Resting-state EEG requires embedded electrode positions, a user-supplied TSV
  in meters, or BIDS CapTrak electrode files with their coordinate-system JSON.
  A legacy montage CSV alone no longer suffices for resting-state EEG. ERP
  montage handling is described separately in :doc:`erp_quickstart`.
* Canonical absolute power and both terms of band-power ratios use a floor of
  ``1e-5`` before log transformation, including for small positive values.
  Check power units and recompute affected features consistently before pooling
  measurements across versions.
* The required PCNtoolkit version is ``1.4.0``, with ``pytensor>=3.0,<3.4``.
* The existing resting-state cluster workflow can process each recording
  separately with ``process_all_sessions=True``. The default selects one
  recording. ``prepare_nm_data`` keeps repeated recordings from each participant
  together in the training or test set and supports grouped outlier filtering.

Other fixes preserve participant identifiers and demographic joins, correct
Brainstorm bad-segment annotations, skip IRASA channels that remain unfittable,
and prevent concurrent recordings from overwriting source-model files. See the
`full changelog <https://github.com/ML4PNP/MEGaNorm/blob/main/CHANGELOG.md>`_
for the complete release history.

Changes in v0.2.2
-----------------

Local cohort workflow
~~~~~~~~~~~~~~~~~~~~~~

The Python API connects ``Dataset``, ``Config``, ``Pipeline``, ``FeatureDataset``,
``NormativeModel``, and ``NormativeResults``. It supports feature extraction for
one or more cohorts, explicit model fitting, and prediction and deviation tables
aligned with participant identifiers. See :doc:`getting_started`.

Extraction continues after a participant fails and records the outcome and log
path in ``features.processing``. Use ``on_error="raise"`` to stop at the first
failure. Only successful participants from the current run enter the results.

Reruns warn before replacing managed extraction or model outputs. Input checks
run before cleanup, and unrelated files are retained. Use separate output
directories to keep earlier analyses. Response names must be safe directory
names, because PCNtoolkit uses them when saving models.
Native train and test files use distinct names so that their participant
identities remain separate in the saved results.

The existing SLURM workflow remains available in the cluster notebook. The local
``Pipeline`` processes participants sequentially and does not submit SLURM jobs.

Processing and configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :doc:`configuration` guide covers JSON files, common settings, feature
families, and source-localization inputs. The configuration reference and
notebooks use the current field names and defaults.

Several defaults differ from earlier releases: the low-pass cutoff is 40 Hz,
the target sampling rate is 300 Hz, and epochs are 5 seconds long with 2 seconds
of overlap. Oversampled temporal projection and reference-channel environmental
ICA are off by default. The default spectral method is specparam with a fixed
aperiodic slope. Intermediate processing files are saved only when requested.

The spectral configuration uses ``psd_parametrization_*`` fields shared by
specparam and IRASA. Older ``fooof_*`` names and ``parametrization_method`` need
to be updated. GEDAI and its configuration fields are absent from the current
pipeline. Save a full configuration and check its settings when updating an
existing analysis.

Numerically failed IRASA aperiodic fits are retried per channel with power
scaling, while preserving original spectral units and the fit-quality threshold.
EEG fixed-threshold rejection uses a flatness limit below its rejection limit.
Invalid processing ranges and incomplete feature-family dictionaries now fail
when the configuration is created.

Additional fixes preserve annotation timing in cropped recordings, select
participant-specific annotation files by exact identifier, and create requested
intermediate-output folders. EEG ICA handles missing physiological channels
independently and records its ICLabel algorithm choice.

The legacy ``prepare_nm_data`` helper supports released PCNtoolkit schemas.
When splitting data, it estimates imputation donors and outlier bounds from
training rows and applies them to held-out rows. Age-centile limits use original
age units. Source-localization fixes handle a supplied transform without
digitization and keep scaled anatomy available beside its morph target.

Cluster jobs are tracked by their submitted IDs, including accounting delays
and terminal failures. Rerunning a driver no longer passes stale subject data
as an unsupported argument. MRI QC excludes failed and missing participants,
and collected participant IDs retain leading zeros. FreeSurfer scripts preserve
paths containing spaces and report reconstruction failures to the scheduler.

Release metadata and checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Package version information comes from ``meganorm/_version.py``. Repository
links and DOI information come from ``pyproject.toml``; the metadata helper
keeps README and software citation fields consistent. Tag builds check that
the release version and date match before publishing.

Tests cover the local API, real feature-extraction and model workflows, and
regressions in processing and cluster utilities. Python 3.12 is the supported
runtime for this release. Source localization still requires the relevant
FreeSurfer installation, license, anatomy, and acquisition-specific inputs.

Continuous integration builds documentation with warnings treated as errors.
Manual test-workflow runs include both slow HBR and IRASA integration checks.
Source distributions include the documentation, full test suite, and ERP
tutorial.
