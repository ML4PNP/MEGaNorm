EEG ERP analysis
================

EEG ERP analysis is an early alpha feature in v0.2.3. Use the local API to
process sensor-space EEG recordings and collect amplitude and latency IDPs
in one participant-by-feature table. For a runnable example
without a data download, open the :download:`ERP tutorial <../../notebooks/erp_idp_extraction_tutorial.ipynb>`.

1. Describe your recordings and events
--------------------------------------

Install MEGaNorm and its dependencies in a Python 3.12 environment. Put
recordings in participant folders under a dataset root, for example
``/data/oddball/sub-001/sub-001_oddball_eeg.vhdr``. Use unique
participant folder names and one intended recording per participant. The
``task`` text must appear in the filenames, and ``extension`` must match
the recording format.

.. code:: python

   from meganorm.API import (
       Config, Dataset, Pipeline, ERPEventSpec,
   )

   # Adapt paths and annotation descriptions to your study.
   dataset = Dataset(
       name="oddball", root="/data/oddball", task="oddball", extension=".vhdr",
       erp_events=ERPEventSpec(
           mode="annotations",
           annotation_map={"standard": "Stimulus/S  5", "target": "Stimulus/S  6"},
       ),
   )
   print(dataset.discover()[["participant_id", "recording_paths"]])

The map connects logical condition names on the left to exact recording
annotation descriptions on the right. Inspect a representative
recording’s ``raw.annotations.description`` to find the correct
descriptions.

If events are stored in a stimulus channel, use this instead:

.. code:: python

   erp_events = ERPEventSpec(
       mode="stim", stim_channel="STI 014",
       event_id={"standard": 5, "target": 6},
   )
   # Supply erp_events=erp_events when constructing Dataset.

Use the actual stimulus channel and codes. External BIDS ``events.tsv``
files are not read automatically.

2. Define your ERP analysis
---------------------------

Choose components, sensors, windows and preprocessing for your protocol.
The following values are illustrative starting settings, not a validated
protocol for every study. Time windows and baseline values are in
seconds; rejection thresholds are in volts.

.. code:: python

   config = Config(
       analysis_type="erp", which_sensor="eeg", random_state=42,
       cutoffFreqLow=0.1, cutoffFreqHigh=30, resampling_rate=250,
       rereference_method="average",
       ica_mode="auto", ica_l_freq=1, ica_h_freq=100, ica_resample_sfreq=250,
       auto_ica_corr_thr=0.8, ica_label_threshold=0.9,
       bad_segment_removal_method="fixed_thr", eeg_var_threshold=150e-6,
       erp={
           "tmin": -0.2, "tmax": 0.8, "baseline": (-0.2, 0.0),
           "min_trials": 10,
           "components": {
               "P300": {
                   "conditions": ["target"], "channels": ["Pz"],
                   "window": [0.25, 0.5], "polarity": "pos",
                   "metrics": ["peak_amplitude", "peak_latency", "mean_amplitude"],
               },
           },
       },
   )

Add components to the dictionary as needed. Each sensor is measured
separately; all components share epoch and baseline settings. Component
conditions must be present in the dataset event specification.

Ensure channel types, bad-channel markings and electrode positions are
correct. The worker uses embedded metadata or matching
``*_channels.tsv`` and supported position sidecars. Channel tables
require ``name`` and ``type``, with optional ``status=bad``. Montage
tables require ``Channel,X,Y,Z`` in head-frame metres.

``ica_mode="auto"`` uses usable EOG/ECG signals, otherwise ICLabel.
ICLabel requires average reference and valid sensor positions; its
training used a 1–100 Hz fit filter, so a different filter produces a QC
warning. Explicit ``physiological``, ``iclabel``, and ``none`` modes are
also available. ``none`` disables ICA only. Shared preprocessing options
live directly on ``Config``; ``erp`` contains only epoch timing,
baseline, minimum trial count, component definitions and ERP output flags.
Resting-state segmentation and spectral options do not control ERP analysis. Review
the chosen settings on representative recordings.

The example fits ICA on a separate 1–100 Hz copy and applies it to the
0.1–30 Hz analysis data. Both the original and ICA-fit sample rates must
exceed 200 Hz for that fit filter. ``ica_h_freq=None`` instead inherits the
analysis high cutoff; ``ica_resample_sfreq=None`` keeps the original rate
for fitting. See :doc:`configuration` for the full ICA and rejection settings.

Electrode positions
~~~~~~~~~~~~~~~~~~~

Valid embedded positions take priority, followed by adjacent BIDS
electrode files and then montage CSV files. If positions are absent,
select a template once in ``Dataset``; no preparation script or
generated sidecars are needed:

.. code:: python

   # Add this argument to Dataset(...).
   erp_montage={
       "template": "auto",  # 1005 template; does not infer the actual cap geometry.
       "exclude_channels": ["O9", "O10"],  # Only if these should be excluded.
   }

You can select an MNE built-in template name instead of ``auto``. Omit
this argument to use supplied positions only. Templates are
approximations, not participant measurements. Ear labels
``TP9 LEFT EAR`` and ``TP10 RIGHT EAR`` map to TP9 and TP10 while
preserving the original recording names. Unmatched channels produce an
error; explicit exclusions cannot include requested IDP channels. The
input files remain untouched.

Template use is announced and recorded in ``processing.log``,
``montage.json``, ``preprocessing.json``, and ``provenance.json``. If an
existing CSV came from a template, add ``"supplied_kind": "template"``;
use ``"measured"`` only for known measured positions. Otherwise, the
origin of supplied positions is recorded as unknown.

Adjacent BIDS ``*_electrodes.tsv`` and matching ``*_coordsystem.json``
support **CapTrak head coordinates** in ``m``, ``cm``, or ``mm``. Other
coordinate systems require an explicit transformation before loading;
full BIDS inheritance is not implemented. CSV files require
``Channel,X,Y,Z`` in head-frame metres. A recording-specific CSV takes
priority over a single unambiguous local CSV. Incomplete supplied
positions are never mixed with template coordinates.

3. Run and inspect
------------------

.. code:: python

   result = Pipeline(
       config=config, output_dir="results", on_error="continue",
   ).run(dataset)

   table = result.to_dataframe()
   features = table.loc[:, result.feature_names]  # IDPs only
   print(features)
   print(result.processing)
   print(result.summary)
   print("Saved results:", result.output_dir)

   import pandas as pd
   qc = pd.read_csv(result.paths["qc"])
   print(qc)

The pipeline processes participants and combines their results
automatically. For several datasets, use
``.run([dataset_a, dataset_b, ...])``. Their event codes may differ, but
logical conditions must match the shared component definitions and
participant IDs must be unique across datasets. Optional demographics
can be supplied through
``Dataset(demographics=..., participant_id=...)``.

EEG amplitudes are in µV and latencies in ms. A column such as
``ERP__target__P300__peak_amplitude_uV__Pz`` identifies the condition,
component, measurement and sensor. Amplitudes retain their sign. Peaks are
local extrema with support on both sides inside the inclusive component
window. ``pos`` selects the largest strictly positive local maximum, ``neg``
the most negative local minimum, and ``abs`` the strongest nonzero local
maximum of absolute amplitude. Flat tops use the midpoint sample (rounded
down); ties between peaks use the earlier peak. No extra smoothing or
prominence threshold is applied. Endpoints and monotonic or constant windows
cannot supply a peak. Both peak measurements are then ``NaN`` with
``no_local_peak_with_requested_polarity`` QC, while the window mean remains
available. QC and provenance record ``local_extremum_v1``. Previously saved
window-extremum measurements are loaded unchanged; recompute ERP peak IDPs
consistently before combining old and new results for modeling.
``min_trials`` applies to retained trials per condition after rejection.

Missing conditions/sensors and insufficient trials produce ``NaN`` with
a QC reason. Complete and partial participant rows enter the table;
failures are recorded in ``result.processing``. If no participant has
usable IDPs, the run raises an error. ``on_error="raise"`` stops at the
first failed participant. Inspect trial counts and QC status before interpreting
measurements. The legacy ``boundary_peak`` field is retained for old files;
new local peaks always have this flag set to False.

Outputs are saved automatically under ``results/erp/<run-id>/``, with a
fresh folder for each invocation. Each participant has feature/QC
tables, a ``preprocessing.json`` report and a processing log. By default,
it also has reusable condition averages in ``evoked-ave.fif``, their
``erp_result.json`` descriptor, and a self-contained ``report.html``. Earlier
runs are retained. Keep the output directory outside your input dataset
folder. QC is separate from ``result.feature_names``.

4. Open reports and plot saved responses
----------------------------------------

Open the cohort index at ``result.paths["report"]`` in a browser. It links
participant reports with annotated ERP curves, measurement tables, trial
counts and preprocessing QC. Reports show missing measurements and their
reasons as well as available IDPs.

.. code:: python

   print("Cohort report:", result.paths["report"])

   import matplotlib.pyplot as plt
   participant = result.load_erp("sub-001")
   fig, axes = participant.plot(channels=("Cz", "Pz"), show=False)
   plt.show()

   # Equivalent convenience method on the cohort result:
   fig, axes = result.plot_erp("sub-001", channels=("Cz", "Pz"), show=False)
   plt.show()

Use the exact participant folder name, including prefixes and leading
zeros. An integer such as ``1`` is not converted to ``"sub-001"``. Request
channels that exist in your recordings.

To reopen a participant later without running preprocessing again:

.. code:: python

   from meganorm.API import load_erp_result
   participant = load_erp_result(
       result.output_dir / "participants" / "sub-001",
   )
   print(participant.features)
   print(participant.qc)

The FIF contains condition averages, not single trials. Reloaded results
have ``epochs=None``; features and QC come from the stored tables and are
not recalculated. FIF waveform values can differ slightly due to floating
point storage precision. The descriptor preserves condition mappings,
missing conditions, component definitions and participant identity.

ERP output defaults are ``save_evokeds=True``, ``save_report=True`` and
``save_figures=False`` inside ``config.erp``. Set these when constructing
``Config(erp={...})``. Enable ``save_figures`` for separate PNG/SVG plots
under each participant's ``plots/`` folder. Disabling ``save_evokeds``
prevents later waveform reloading. These options do not change resting-state
outputs. Core feature/QC outputs are retained if report or figure generation
fails; inspect ``report_outputs.json`` for artifact status. Failure to save
requested evoked FIF data is a participant processing failure.

Optional bootstrap uncertainty
------------------------------

Bootstrap is disabled by default. Enable it on your existing ERP
configuration before running the dataset pipeline (or ``Dataset.extract_erp``):

.. code-block:: python

   config.random_state = 42
   config.erp.bootstrap = True
   config.erp.bootstrap_n_repeats = 100  # integer >= 2; default 100
   participant = dataset.extract_erp("sub-001", config=config)
   print(participant.bootstrap.idps[
       ["idp", "original", "median", "p05", "p95", "n_valid", "status"]
   ])
   fig, axes = participant.plot(channels=("Cz", "Pz"), show=False)
   plt.show()

Preprocessing, ICA and epoch rejection run once. Each repetition resamples
the retained trials within each condition, with replacement, keeping the
original trial count and using the same sampled trials for all sensors.
Participant and condition streams derive deterministically from the global
seed and exact identifiers, independent of worker or traversal order.
Changing the global seed can also affect stochastic preprocessing. Repeating
an experiment requires the same inputs, configuration and software versions.

The original averaged ERP and original IDPs remain the authoritative outputs,
including the values used for normative modeling. There is no option to
substitute a bootstrap estimate. ``ERPResult.bootstrap`` (for example,
``participant.bootstrap`` after loading a participant) is ``None`` when
disabled; otherwise it contains ``idps``, ``waveforms`` and ``provenance``
summaries.

Detailed preprocessing information remains in the saved metadata and logs.
With bootstrap enabled, measurement tables add the median, 5th and
95th percentiles, valid repetition counts and bootstrap status. Original ERP
curves gain pointwise 5th–95th percentile shading in both the report and
``participant.plot()``. These are descriptive central 90% bootstrap ranges, not
calibrated confidence intervals or simultaneous waveform confidence bands.
They quantify variation from resampling retained trials, conditional on the
preprocessing already applied; they do not quantify preprocessing uncertainty.

Invalid or nonfinite IDP repetitions are excluded from their quantiles and
their valid counts are reported. Peak summaries may therefore describe only
the repetitions with a valid local peak. Repetitions without one are excluded
from peak summaries but retain valid means. The legacy boundary-peak count
is zero for newly computed summaries. A condition needs at least ``max(2, min_trials)``
retained trials for bootstrap summaries. Missing/insufficient conditions and
unavailable or partial uncertainty are explicitly indicated.

Saved summaries use three files: ``bootstrap_summary.csv`` for IDPs,
``bootstrap_waveforms.npz`` for compressed numeric waveform arrays, and
``bootstrap.json`` for provenance and condition/channel metadata. They contain
summary statistics only, never individual repetitions or epochs. Final array
dimensions do not grow with the repetition count. Summaries are saved even
when ``save_evokeds=False``; convenient ``load_erp_result`` and plotting still
require the original saved evokeds. Old saved results load with
``bootstrap=None``.

Exact waveform percentiles are calculated using one temporary disk-backed
array per condition, reduced in bounded memory chunks. Temporary space is
approximately ``8 * repetitions * channels * time_samples`` bytes for the
largest condition, in addition to retained epochs and small IDP arrays in RAM.
The temporary file is removed on completion or failure. Increase repetitions
with this temporary disk requirement and computation time in mind; the final
saved files contain only summaries.

Optional AutoReject epoch cleaning
----------------------------------

Threshold rejection remains the default. To learn channel thresholds and
repair or reject epochs with AutoReject, update the ERP definition
before running:

.. code:: python

   options = config.model_dump()
   options.update(bad_segment_removal_method="autoreject", autoreject_cv=5)
   config = Config(**options)

AutoReject replaces ``eeg_var_threshold``; that fixed amplitude cutoff
is not applied first. BAD annotations, recording edges and any
``eeg_flat_threshold`` threshold still exclude epochs. It fits each
participant’s conditions together and preserves the existing epoch times
and baseline.

At least four usable EEG channels with valid distinct sensor positions
and ``max(5, cv)`` retained epochs are required. These are computational
minimums, not evidence that a small dataset is adequate for reliable
cleaning. Unmet requirements cause a participant failure; there is no
silent fallback. The two-channel synthetic tutorial therefore keeps
threshold rejection.

Inspect ``n_autoreject_rejected`` and ``n_interpolated_trials`` in QC.
The participant’s ``preprocessing.json`` also records learned settings,
channel thresholds and per-trial interpolation decisions. Interpolation
counts refer to retained trials. All-rejected recordings have
unavailable IDPs and are reported as failed. Validate cleaning and ERP
measurements on representative real recordings.

Optional standalone workflow
----------------------------

For a selected participant's in-memory epochs, run the same discovery and
metadata preparation used by the cohort:

.. code:: python

   participant = dataset.extract_erp("sub-001", config=config)
   fig, axes = participant.plot(channels=("Cz", "Pz"), show=False)
   plt.show()
   participant.save("participant-export", report=True, figures=False)

Extraction itself writes no output files. ``save`` writes reusable condition
averages and feature/QC tables, plus the requested report and figures;
``overwrite=False`` protects existing outputs by default. Dataset extraction
uses the configured session selection, events, montage and line frequency.
For a recording path supplied directly, pass the dataset metadata explicitly:

.. code:: python

   from meganorm.API import extract_recording
   participant = extract_recording(
       "/data/oddball/sub-001/sub-001_oddball_eeg.vhdr", "sub-001",
       config=config, event_spec=dataset.erp_events,
       montage_settings=dataset.erp_montage, line_freq=dataset.line_freq,
   )

For extraction from already-cleaned evoked responses, see the final sections
of the :download:`ERP tutorial <../../notebooks/erp_idp_extraction_tutorial.ipynb>`.
The cohort API does not currently save raw or epoch objects; keep its
raw/epoch saving flags disabled.

The local raw-data workflow supports EEG with threshold rejection or
AutoReject. Automatic continuous bad-channel detection, sensor-group
averages, condition contrasts, source reconstruction and ERP SLURM
execution are not yet supported. Multiple recordings are not
automatically combined into sessions. Prepared-evoked extraction can
also support MEG; this is separate from raw EEG cohort processing.

Optional single-participant command line
----------------------------------------

Save the same configuration and event specification:

.. code:: python

   from pathlib import Path
   config.save("erp_config.json")
   Path("erp_events.json").write_text(dataset.erp_events.model_dump_json(indent=2))

Then run:

.. code:: bash

   python -m meganorm.src.mainParallel \
     /data/oddball/sub-001/sub-001_oddball_eeg.vhdr results sub-001 erp_config.json \
     --erp_events erp_events.json

This uses the same participant worker as the local cohort API. For a
cohort, prefer ``Pipeline.run()`` so that discovery, collection and
processing reports are handled together.

Troubleshooting and progress
----------------------------

* No recordings found: check the root, exact participant folder names, task
  text and extension against ``dataset.discover()``. Multiple candidates are
  not concatenated automatically; select the intended session/recording.
* Missing condition: compare logical component conditions with the dataset
  map and actual annotation text or stimulus codes. External ``events.tsv``
  is not loaded automatically.
* Missing IDPs: inspect ``result.processing`` and the separate QC table.
  Check retained trials, bad/missing channels, polarity and window boundaries
  before changing a threshold or component definition.
* ICA or AutoReject failure: inspect ``preprocessing.json`` and
  ``processing.log`` for channel types, usable channels, positions, rank,
  sample rates and effective settings. Fix metadata or choose an appropriate
  explicit method; these methods do not silently fall back.
* Cannot reopen responses: confirm ``save_evokeds=True`` and use the exact
  participant ID or participant directory, not the cohort directory.
* Missing report/figure: inspect ``report_outputs.json``. Core features/QC
  survive optional rendering failures, but requested FIF saving failures
  fail participant processing.

During processing, follow ``participants/<id>/processing.log`` for stage
starts, completions, skips and failures. ``processing_events.jsonl`` provides
structured events and elapsed times; parent stages include their children,
so do not sum nested durations. A finished worker can still have a partial
or failed scientific outcome. Detailed settings and versions are retained
in ``provenance.json``. In-memory extraction does not write logs or outputs.


Pooling events and measuring scalp regions
------------------------------------------

A condition can pool several trigger codes. For the language-task example,
use these settings in ``Dataset(erp_events=...)``:

.. code-block:: python

   erp_events = {
       "mode": "stim",
       "stim_channel": "Status",
       "event_id": {
           "grammatical": [110, 210],
           "ungrammatical": [120, 220],
       },
       "consecutive": True,
       "shortest_event": 1,
   }

Annotation mode similarly accepts lists of exact descriptions in
``annotation_map``. Existing scalar mappings remain valid. Groups must be
nonempty and each code or description can belong to only one condition.
Events retain their original onset samples. Stimulus groups use their first
code internally; acquisition mappings remain in dataset settings and logs.
The explicit ``events``/``event_id`` low-level interface still expects one
integer code per logical condition; use ``event_spec`` for grouped acquisition
codes.

All retained trials in a pooled condition receive equal weight. This is not
an equal-weight average of SVO and VSO condition averages when their retained
trial counts differ. Minimum-trial checks and bootstrap resampling operate on
the pooled condition.

To use MEGaNorm's existing layout groups, pass a layout dictionary (or selected
entries) as a component's ``regions``:

.. code-block:: python

   from meganorm.layouts.layouts import load_specific_layout

   layout = load_specific_layout("BDF", "BDF_EEG_LOBE")
   if layout is None:
       raise ValueError("Requested EEG layout is unavailable")

   p600 = {
       "conditions": ["grammatical", "ungrammatical"],
       "regions": {name: layout[name] for name in
                   ("parietal_lh_", "parietal_rh_")},
       "window": (0.5, 0.8),
       "polarity": "pos",
       "metrics": ["mean_amplitude", "peak_amplitude", "peak_latency"],
   }
   # Use erp={..., "components": {"P600": p600}} in Config.
   # For every region in the layout, use "regions": layout instead.

Each region produces a separate summary ERP. Its available, non-bad EEG
channels are averaged before extracting IDPs. ``channels`` can be omitted
for regional analysis, or supplied alongside ``regions`` for additional
individual-sensor measurements. Custom mappings such as
``{"centroparietal": ["CP1", "CP2", "P3", "Pz", "P4"]}`` are also accepted.
Region names reused across components must have the same ordered membership.

These are scalp sensor groups, not source-localized anatomical lobes. Check
layout membership against the actual cap: the bundled BDF layout is not a
universal BioSemi montage. Missing, bad and non-EEG members are excluded;
``channels_used`` and ``channels_excluded`` record coverage in IDP QC and
reports. Even a single usable member is accepted, so inspect coverage before
comparing participants. Empty regions produce missing IDPs with status
``no_usable_region_channels``. No missing sensors are invented.

Regional waveforms are named ``ROI:<region>`` in feature columns, saved FIF
averages, bootstrap summaries and plots. This prefix is reserved for derived
waveforms. For example:

.. code-block:: python

   fig, axes = participant.plot(channels=("ROI:parietal_lh_",), show=False)

Preprocessing and epoch rejection use physical channels only. Original epochs
remain available unchanged in ``participant.epochs``. Bootstrap repetitions
resample trials jointly across sensors and form regional summary ERPs before
extracting IDPs; bands are computed from regional draws, never by averaging
sensor percentile bands. Only summaries are saved, and original IDPs remain
the authoritative values for normative modeling. Resting-state behavior and
``which_layout`` are unaffected by these ERP component selections.

EEG reference for P600 and other ERPs
----------------------------------------

Use the existing ``rereference_method`` setting. Average reference remains the
default; resting-state configuration and processing are unchanged::

    config = Config(
        analysis_type="erp", which_sensor="eeg",
        rereference_method="average",
    )

For an offline digital mastoid reference, replace BOTH placeholders below with
the recording's verified left and right mastoid labels::

    config = Config(
        analysis_type="erp", which_sensor="eeg",
        rereference_method=["REPLACE_WITH_LEFT_MASTOID", "REPLACE_WITH_RIGHT_MASTOID"],
    )

The arithmetic mean of the selected signals is subtracted from every scalp EEG
channel. This is not hardware linking or a bipolar left-minus-right derivation.
A single explicit reference or more than two electrodes can also be selected.
Names are exact and case-sensitive; montage aliases do not resolve reference
names. ``None`` retains the input reference and existing ICA restrictions.

Verify electrode placement from the acquisition log or channel metadata. Names
such as M1/M2, TP9/TP10 or EXG1/EXG2 alone do not establish mastoid placement.
Selected channels must be recorded voltage electrodes, in volts after loading,
with the same acquisition reference as scalp EEG. Missing, duplicated, marked-bad,
flat, nonfinite or unsuitable channels cause an error; there is no fallback.

Selecting exact EEG or ``misc`` channels explicitly assigns their reference-only
role. Only selected EEG electrodes are retyped to ``misc`` before montage
preparation; no EXG naming rule is used. EOG, ECG, stim and other channel types
are rejected. If acquisition metadata incorrectly label verified mastoids as
EOG/ECG, correct only those labels in ``channels.tsv`` or explicitly call
``raw.set_channel_types({"VERIFIED_LABEL": "misc"})`` before the raw pipeline.
Do not retype genuine physiological signals or all EXG channels. Reference-only
channels need no scalp montage positions and are removed from the working copy
after subtraction, excluding them from scalp regions, topographies and IDPs.
The input recording file is not modified.

With explicit references and ICA enabled, the ICA fit copy and application copy
both use average-referenced scalp EEG. ICLabel retains its existing location,
filter and algorithm requirements. Rank is estimated without pending projections
and capped at the scalp channel count minus one. After ICA application, the
filtered scalp-mean-minus-selected-reference offset is restored before epoching.
This preserves the requested final reference; the common-mode offset itself is
not ICA-cleaned, so clean reference electrodes remain essential. No extra
average-reference projector is left pending. Existing pending average-reference
projectors are removed; active or other projectors are rejected for explicit
references. Reload unprojected data in that case.

The requested setting, resolved labels, applied reference and ICA basis are saved
under ``reference`` in ``preprocessing.json`` and shown in the participant report.
``load_erp_result()`` preserves these details when plotting or reporting saved
ERPs; loading does not re-reference the saved waveforms. Older results without
this provenance are reported as unavailable, never assumed to use average
reference. Feature extraction directly from independently prepared evokeds
cannot recover an undocumented reference.
