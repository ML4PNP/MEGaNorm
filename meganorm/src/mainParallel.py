import argparse
import json
import numpy as np
import os
import sys
import mne
import logging
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import glob
from datetime import datetime
from meganorm.src.source_localization import source_localization, numpy_to_mne_epoch
from meganorm.utils.erp import require_rest_runner
from meganorm.utils.IO import (
    Config,
    load_recording,
    select_session_path,
    infer_device,
    parse_run_key,
    load_demographic_file,
)
from meganorm.src.preprocess import (
    preprocess,
    segment_epoch,
    drop_noisy_meg_channels,
    prepare_eeg_data,
    auto_reject_segmentation,
)
from meganorm.src.psdParameterize import parameterize_psds
from meganorm.src.featureExtraction import feature_extract
from meganorm.plots.plots import psd_stage_report


def main_argparser(args=None):
    """
    Build and parse command-line arguments for the feature extraction script.

    Defines the positional and optional arguments needed to run a single
    subject through the preprocessing, source localization, and spectral
    feature extraction pipeline, and parses them into a namespace.

    Parameters
    ----------
    args : list of str or None, optional
        List of argument strings to parse. If None, arguments are read
        from `sys.argv` (default behavior for command-line invocation).

    Returns
    -------
    argparse.Namespace
        Namespace containing the parsed arguments:

        dir : str
            Path to the subject's raw data. May contain a glob pattern
            (using "*" as a separator) when multiple recordings/sessions
            are present; the session used is selected via
            `configs.which_meg_session`.
        save_dir : str
            Directory where extracted features (and, depending on config,
            logs, PSDs, and source-localized epochs) will be saved.
        subject : str
            Subject/participant identifier, used for file naming, logging,
            and locating subject-specific FreeSurfer data.
        configs : str
            Path to a JSON file (loadable via `Config.load`) specifying
            preprocessing, segmentation, source localization, PSD, and
            feature extraction parameters.
        line_freq : int or str, default=60
            Power line frequency (Hz) used for notch filtering if it cannot
            be auto-detected from the recording. Pass the string "None" to
            disable an explicit override.
        surfaces_dir : str or None, default=None
            Path to the FreeSurfer `subjects` directory, required when
            `apply_source_localization` is enabled in the config (unless
            an MRI template is used).
        empty_room_recording_path : str or None, default=None
            Path to the subject's empty-room recording, used for noise
            pre-whitening. May contain a glob pattern. Particularly
            relevant when source localization is applied to recordings
            with both magnetometers and gradiometers.
        event_record : str or None, default=None
            Path to the event file for this subject, resolved via glob if
            a pattern is provided. Used together with `event_of_interest`
            to extract epochs around specific events.
        event_of_interest : str or None, default=None
            Event ID to extract epochs around (e.g. "16"). Only used if
            `event_record` is also provided.
        device_type: Device type.
            For MEG, only BTI, CTF, ARTEMIS123 and MEGIN are supported.

    Notes
    -----
    Several optional arguments accept the literal string "None" as a way
    to explicitly disable a default from the command line; `main` converts
    these strings to Python `None` after parsing.
    """
    parser = argparse.ArgumentParser()

    # Positional Arguments
    parser.add_argument("dir", type=str, help="Address to your data")
    parser.add_argument("save_dir", type=str, help="Where to save extracted features")
    parser.add_argument(
        "subject",
        type=str,
        help="Participant ID, or run name '<participant>_RunXX_<eyes>_<number>' "
        "when process_all_sessions is True. Used to name all output files.",
    )
    parser.add_argument("configs", type=str)
    # Optional arguments
    parser.add_argument(
        "--line_freq",
        default=60,
        help="The line power frequency; This will be used for notch filter."
        " If None is passed, 60 Hz will be used.",
    )
    parser.add_argument(
        "--surfaces_dir",
        type=str,
        default=None,
        help="If you need to apply source localization, set this to the"
        "directory in which freesurfer results are saved",
    )
    parser.add_argument(
        "--empty_room_recording_path",
        type=str,
        default=None,
        help="This the path to subjetc's empty room recording. Although not"
        " it can be helpful for pre-whitennin the data. Note that empty room"
        " room recordings are necessary for applying source localization"
        " to recordings with both magnetometer and gradiometer.",
    )
    parser.add_argument(
        "--event_record",
        type=str,
        default=None,
        help="Path to the event file for this subject (glob-resolved).",
    )
    parser.add_argument(
        "--event_of_interest",
        type=str,
        default=None,
        help="Event ID of interest for epoch extraction (e.g., '16').",
    )
    parser.add_argument(
        "--device_type",
        type=str,
        default=None,
        help="MEG device type (e.g., MEGIN, CTF, BTI). Overrides inference "
        "from the file path when provided.",
    )
    parser.add_argument(
        "--pos_file",
        type=str,
        default=None,
        help="Path to the subject's .pos headshape file (glob-resolved). "
        "Used for ARTEMIS123 recordings during source localization.",
    )
    parser.add_argument(
        "--trans_file",
        type=str,
        default=None,
        help="Path to a precomputed -trans.fif coregistration file "
        "(glob-resolved), used for source localization.",
    )
    parser.add_argument(
        "--annotation_path",
        type=str,
        default=None,
        help="Path to a subject's annotation file (glob-resolved), used to "
        "mark bad segments/events during preprocessing.",
    )
    parser.add_argument(
        "--layout_path",
        type=str,
        default=None,
        help="Path to a subject's layout file, used to " "summarize features.",
    )
    parser.add_argument(
        "--demographic_path",
        type=str,
        default=None,
        help="Path to this dataset's participants/demographic table. The file "
        "need not be named 'participants_bids.tsv' nor live inside the dataset "
        "directory. Used for template-MRI age matching.",
    )
    parser.add_argument(
        "--erp_events",
        type=str,
        default=None,
        help="Path to an ERPEventSpec JSON file for ERP analysis.",
    )
    parser.add_argument(
        "--montage_path",
        type=str,
        default=None,
        help="Path to the resting-state EEG montage TSV file.",
    )

    parser.add_argument(
        "--defer_demographics",
        action="store_true",
        help="Leave demographics to the pipeline join, retaining the file for MRI matching.",
    )
    return parser.parse_args(args)


def set_logger(args, pakcages_to_silent):
    """
    Configure a per-subject file logger and silence noisy dependencies.

    Removes any existing root logging handlers, then configures logging to
    write INFO-level (and above) messages to a subject-specific log file,
    while restricting specified third-party packages to WARNING level to
    reduce log verbosity from dependencies like MNE.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (as returned by `main_argparser`), of which this
        function uses:

        save_dir : str
            Base output directory. The log file is written to
            `<parent of save_dir>/Saved_outputs/log_summary/`.
        subject : str
            Subject identifier, used to name the log file as
            `subject_<subject>_report.log`.
    pakcages_to_silent : list of str
        Names of logging namespaces (typically third-party package names,
        e.g. "mne", "numexpr", "dipy") whose log level should be raised to
        WARNING so their INFO/DEBUG messages are suppressed.

    Returns
    -------
    logging.Logger
        A logger for the current module (`__name__`), writing to the
        configured subject-specific log file in write mode (overwriting
        any prior log for the same subject).

    Notes
    -----
    The log directory is created if it does not already exist. Because
    root handlers are cleared before reconfiguration, calling this
    function more than once per process will reset logging for the whole
    run, not just for this module.
    """
    save_dir = os.path.join(Path(args.save_dir).parent, "Saved_outputs", "log_summary")

    os.makedirs(save_dir, exist_ok=True)

    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    # set the logger
    logging.basicConfig(
        level=logging.INFO,
        filename=os.path.join(save_dir, f"subject_{args.subject}_report.log"),
        filemode="w",
        format="%(name)s - %(levelname)s - %(funcName)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    for package in pakcages_to_silent:
        logging.getLogger(package).setLevel(logging.WARNING)

    return logger


def main(args):
    """
    Run the full spectral feature extraction pipeline for one subject.

    Loads raw MEG/EEG/OPM data and processes it end-to-end: channel
    cleanup, filtering, ICA and environmental noise correction,
    head-movement correction, segmentation with optional Autoreject
    bad-segment removal, optional source localization, PSD computation
    with specparam/IRASA spectral parametrization, and band-power feature
    extraction. Extracted features are saved to a per-subject CSV.

    Parameters
    ----------
    args : list of str
        Raw command-line arguments (typically `sys.argv[1:]`), parsed
        via `main_argparser`. See that function for full argument details.

    Returns
    -------
    None

    Notes
    -----
    - Device is inferred from the file path/extension (BTI/4D, CTF, or
      MEGIN/fif); only one matched session is used even if the glob
      pattern resolves multiple recordings.
    - Line frequency comes from recording metadata, then `--line_freq`,
      defaulting to 60 Hz.
    """
    # parse the arguments
    args = main_argparser(args)
    configs = Config.load(args.configs)
    if configs.analysis_type == "erp":
        from uuid import uuid4
        from meganorm.src.erp import process_erp_recording
        from meganorm.utils.erp import (
            ERPEventSpec,
            erp_metadata_paths,
            validate_erp_subject_id,
            write_erp_json,
        )

        if not getattr(args, "erp_events", None):
            raise ValueError(
                "ERP analysis requires --erp_events pointing to an event specification JSON file."
            )
        if configs.save_preprocessed_data or configs.save_segmented_data:
            raise ValueError(
                "ERP raw/epoch saving is not supported by this runner yet."
            )
        for option in (
            "empty_room_recording_path",
            "surfaces_dir",
            "event_record",
            "event_of_interest",
            "device_type",
            "pos_file",
            "trans_file",
            "annotation_path",
            "layout_path",
            "demographic_path",
            "montage_path",
        ):
            if getattr(args, option, None) not in (None, "None"):
                raise ValueError(
                    f"--{option} is unsupported for the ERP participant runner."
                )
        spec = ERPEventSpec.model_validate_json(Path(args.erp_events).read_text())
        configs.erp.validate_events(spec)
        validate_erp_subject_id(args.subject)
        path = Path(select_session_path(args.dir, configs.which_meg_session)).resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        erp_metadata_paths(path)
        parent = (Path(args.save_dir).expanduser() / "erp").resolve()
        if parent.is_relative_to(path.parent) or path.is_relative_to(parent):
            raise ValueError(
                "ERP output directory must be separate from the recording directory."
            )
        root = parent / uuid4().hex
        root.mkdir(parents=True, exist_ok=False)
        write_erp_json(root / "config.json", configs.model_dump(mode="json"))
        result = process_erp_recording(
            path,
            args.subject,
            config=configs,
            event_spec=spec,
            output_root=root,
            line_freq=(
                None if args.line_freq in (None, "None") else float(args.line_freq)
            ),
        )
        if not np.isfinite(result.features.to_numpy()).any():
            raise ValueError(f"No requested ERP IDP is usable; inspect {root}.")
        return result
    require_rest_runner(configs)
    if args.erp_events is not None:
        raise ValueError("--erp_events requires analysis_type='erp'.")
    os.makedirs(args.save_dir, exist_ok=True)
    logger = set_logger(args, ["mne", "numexpr", "dipy"])

    start_time = datetime.now()
    logger.info(f"Starting the process for the subject {args.subject} at {start_time}:")

    for attr in [
        "line_freq",
        "empty_room_recording_path",
        "surfaces_dir",
        "event_record",
        "event_of_interest",
        "device_type",
        "pos_file",
        "trans_file",
        "annotation_path",
        "layout_path",
        "demographic_path",
        "montage_path"
    ]:
        if getattr(args, attr) == "None":
            setattr(args, attr, None)

    participant_id, run, eye_condition = parse_run_key(args.subject)

    if configs.apply_source_localization and not configs.apply_mri_template:
        freesurfer_data_path = os.path.join(args.surfaces_dir, participant_id)
        if not os.path.isdir(freesurfer_data_path):
            error_msg = f"The Freesurfer file corresponding to this subject is not found in {freesurfer_data_path}."
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

    current = Path(args.save_dir)
    project_dir = current.parent

    session = 0 if configs.process_all_sessions else configs.which_meg_session

    path = select_session_path(args.dir, session)
    empty_room_recording_path = select_session_path(args.empty_room_recording_path, -1)
    event_record = select_session_path(args.event_record, session)
    pos_file = select_session_path(args.pos_file, -1)
    trans_file = select_session_path(args.trans_file, session)
    annotation_path = select_session_path(args.annotation_path, session)

    event_of_interest = int(args.event_of_interest) if event_record else None

    if configs.process_all_sessions:
        logger.info(f"Processing run {run} of {participant_id}: {path}")
    else:
        paths = [p for p in args.dir.split("*") if p]
        logger.warning(
            f"{len(paths)} recordings were detected for this subject. "
            f"Session {session} will be used in this analysis."
        )

    device = infer_device(path, args.device_type, configs.which_sensor, logger)
    # ------------------------------------------------------------ load data
    data, empty_room_recording = load_recording(
        device=device,
        path=path,
        empty_room_recording_path=empty_room_recording_path,
        configs=configs,
        logger=logger,
        pos_file=pos_file,
    )

    # Keep an untouched copy + native sampling rate for the "raw" PSD stage,
    # since `data` gets mutated in-place by the steps below.
    raw_data_for_psd = data.copy()
    raw_sampling_rate = int(round(raw_data_for_psd.info["sfreq"]))

    # ------------------------------------------------------------
    power_line_freq = data.info.get("line_freq")
    if not power_line_freq:
        if args.line_freq is not None:
            power_line_freq = int(args.line_freq)
        else:
            logger.warning(
                "Power line frequency could not be detected; defaulting to 60 Hz."
            )
            power_line_freq = 60

    # ------------------------------------------------------------
    if configs.which_sensor == "eeg":
        data = prepare_eeg_data(data, path, montage_path= args.montage_path)

    which_sensor_dict = dict.fromkeys(["meg", "mag", "grad", "eeg", "opm"], False)
    which_sensor_dict[configs.which_sensor] = True

    # ------------------------------------------------------------
    if (
        configs.which_sensor in ["meg", "grad", "mag"]
        and configs.drop_noisy_flat_channel
    ):
        data, empty_room_recording = drop_noisy_meg_channels(
            data=data,
            subID=args.subject,
            args=args,
            device=device,
            which_sensor=which_sensor_dict,
            empty_room_recording=empty_room_recording,
        )

    # ------------------------------------------------------------
    (
        filtered_data,
        channel_names,
        sampling_rate,
        empty_room_recording,
        _,
        segment_events,
    ) = preprocess(
        data=data,
        device=device,
        subject=args.subject,
        freesurfer_dir=args.surfaces_dir,
        annotation_path=annotation_path,
        n_component=configs.ica_n_component,
        ica_max_iter=configs.ica_max_iter,
        IcaMethod=configs.ica_method,
        cutoffFreqLow=configs.cutoffFreqLow,
        cutoffFreqHigh=configs.cutoffFreqHigh,
        which_sensor=which_sensor_dict,
        resampling_rate=configs.resampling_rate,
        digital_filter=configs.digital_filter,
        rereference_method=configs.rereference_method,
        apply_ica=configs.apply_ica,
        auto_ica_corr_thr=configs.auto_ica_corr_thr,
        power_line_freq=power_line_freq,
        empty_room_recording=empty_room_recording,
        muscle_activity_min_length_good=configs.muscle_activity_min_length_good,
        muscle_activity_filter_freq=configs.muscle_activity_filter_freq,
        muscle_activity_thr=configs.muscle_activity_thr,
        apply_ica_elbow_detection=configs.apply_ica_elbow_detection,
        apply_oversampled_temporal_projection=configs.apply_oversampled_temporal_projection,
        apply_Head_movement_correction=configs.apply_Head_movement_correction,
        Head_movement_limit_from_mean=configs.Head_movement_limit_from_mean,
        apply_chpi_filter=configs.apply_chpi_filter,
        apply_environmental_noise_correction=configs.apply_environmental_noise_correction,
        ctf_gradient_comp_level=configs.ctf_gradient_comp_level,
        apply_environmental_noise_ssp_with_eroom=configs.apply_environmental_noise_ssp_with_eroom,
        apply_environmental_noise_ica_with_ref_meg=configs.apply_environmental_noise_ica_with_ref_meg,
        environmental_noise_ica_with_ref_meg_thr=configs.environmental_noise_ica_with_ref_meg_thr,
        ica_if_reject_by_annotation=configs.ica_if_reject_by_annotation,
        environmental_noise_ica_with_ref_meg_method=configs.environmental_noise_ica_with_ref_meg_method,
        environmental_noise_ica_with_ref_meg_measure=configs.environmental_noise_ica_with_ref_meg_measure,
        conductivity=configs.SL_conductivity,
        source_space=configs.SL_source_space,
        source_space_spacing=configs.source_space_spacing,
        source_space_spacing_number=configs.source_space_spacing_number,
        event_record=event_record,
        event_of_interest=event_of_interest,
        segments_length=configs.segments_length,
        overlap=configs.segments_overlap,
        remove_nonfinite_segment_threshold=configs.remove_nonfinite_segment_threshold,
        random_state=configs.random_state,
    )

    if configs.save_preprocessed_data:
        save_prep_path = os.path.join(
            Path(args.save_dir).parent,
            "Saved_outputs",
            "Preprocessed_data",
            args.subject,
        )
        os.makedirs(os.path.dirname(save_prep_path), exist_ok=True)
        filtered_data.save(f"{save_prep_path}_preproc-raw.fif", overwrite=True)

    # ------------------------------------------------------------
    if configs.bad_segment_removal_method in [None, "fixed_thr"]:
        segments = segment_epoch(
            data=filtered_data,
            which_sensor=which_sensor_dict,
            sampling_rate=sampling_rate,
            tmin=configs.segments_tmin,
            tmax=configs.segments_tmax,
            segments_length=configs.segments_length,
            overlap=configs.segments_overlap,
            ica_if_reject_by_annotation=configs.ica_if_reject_by_annotation,
            bad_segment_removal_method=configs.bad_segment_removal_method,
            mag_var_threshold=configs.mag_var_threshold,
            grad_var_threshold=configs.grad_var_threshold,
            eeg_var_threshold=configs.eeg_var_threshold,
            mag_flat_threshold=configs.mag_flat_threshold,
            grad_flat_threshold=configs.grad_flat_threshold,
            eeg_flat_threshold=configs.eeg_flat_threshold,
            segment_events=segment_events,
        )

    elif configs.bad_segment_removal_method == "autoreject":
        segments, _ = auto_reject_segmentation(
            raw=filtered_data,
            project_dir=project_dir,
            subject=args.subject,
            sampling_rate=sampling_rate,
            tmin=configs.segments_tmin,
            tmax=configs.segments_tmax,
            segments_length=configs.segments_length,
            overlap=configs.segments_overlap,
            ica_if_reject_by_annotation=configs.ica_if_reject_by_annotation,
            n_interpolates=configs.autoreject_n_interpolates,
            consensus_percs=configs.autoreject_consensus_percs,
            cv=configs.autoreject_cv,
            thresh_method=configs.autoreject_thresh_method,
            random_state=configs.random_state,
            segment_events=segment_events,
        )

    # ------------------------------------------------------------
    if configs.save_segmented_data:
        save_segments_path = os.path.join(
            Path(args.save_dir).parent, "Saved_outputs", "Segments", args.subject
        )
        os.makedirs(save_segments_path, exist_ok=True)
        segments.save(
            f"{save_segments_path}/{args.subject}-segments-epo.fif", overwrite=True
        )

    rejected_segments = segments.copy()
    rejected_segments.drop_bad()  # no-op if rejection already ran
    n_kept = len(rejected_segments)

    if (
        configs.lowest_num_of_epochs is not None
        and n_kept < configs.lowest_num_of_epochs
    ):
        err_msg = (
            f"The number of extracted epochs {n_kept} is below the specified "
            f"minimum threshold of {configs.lowest_num_of_epochs}."
        )
        logger.error(err_msg)
        raise Exception(err_msg)

    # ------------------------------------------------------------
    sl_segments = None  # populated below if source localization runs
    if configs.apply_source_localization:
        logger.info("Starting the source localization")
        stc, labels = source_localization(
            recording_path=path,
            project_dir=project_dir,
            subject=participant_id,
            output_id=args.subject,
            subjects_dir=args.surfaces_dir,
            subject_to="fsaverage",
            data=filtered_data,
            segments=segments,
            empty_room_recording=empty_room_recording,
            source_space=configs.SL_source_space,
            conductivity=configs.SL_conductivity,
            inverse_operator=configs.SL_inverse_operator,
            figures_path=os.path.join(args.save_dir, "figures"),
            which_sensor_dict=which_sensor_dict,
            precomputed_trans_path=trans_file,
            demographic_path=args.demographic_path,
            plot_3d=False,
            **configs.model_dump(),
        )
        segments = numpy_to_mne_epoch(stc, labels, "mag", sampling_rate)
        channel_names = segments.info["ch_names"]
        sl_segments = segments

        if configs.save_source_localized_epochs:
            save_epoch_path = os.path.join(
                Path(args.save_dir).parent, "Saved_outputs", "Epochs", args.subject
            )
            os.makedirs(save_epoch_path, exist_ok=True)
            segments.save(
                f"{save_epoch_path}/{args.subject}-SL-epo.fif", overwrite=True
            )

    # ------------------------------------------------------------
    spectral_models, psds, freqs = parameterize_psds(
        segments=segments,
        sampling_rate=sampling_rate,
        # psd parameters
        psd_method=configs.psd_method,
        psd_n_overlap=configs.psd_n_overlap,
        psd_n_fft=configs.psd_n_fft,
        n_per_seg=configs.psd_n_per_seg,
        # parametrization (shared by specparam and IRASA)
        parametrization_method=configs.psd_parametrization_method,
        aperiodic_mode=configs.aperiodic_mode,
        freq_range_low=configs.psd_parametrization_freq_range_low,
        freq_range_high=configs.psd_parametrization_freq_range_high,
        min_peak_height=configs.psd_parametrization_min_peak_height,
        peak_threshold=configs.psd_parametrization_peak_threshold,
        peak_width_limits=configs.psd_parametrization_peak_width_limits,
        # IRASA only
        irasa_hset=configs.irasa_hset,
    )

    if configs.save_psds:
        save_psds_path = os.path.join(
            Path(args.save_dir).parent, "Saved_outputs", "PSDs", args.subject
        )
        os.makedirs(save_psds_path, exist_ok=True)
        np.save(f"{save_psds_path}/{args.subject}-regional-psd.npy", psds)
        np.save(f"{save_psds_path}/{args.subject}-freqs.npy", freqs)

    min_peak_epochs = 1
    if configs.lowest_num_of_epochs is not None:
        min_peak_epochs = configs.lowest_num_of_epochs / 2 + 1

    # ------------------------------------------------------------
    features, aperiodic_fit_result = feature_extract(
        subject_id=args.subject,
        spectral_models=spectral_models,
        psds=psds,
        freqs=freqs,
        freq_bands=configs.freq_bands,
        channel_names=channel_names,
        individualized_band_ranges=configs.individualized_band_ranges,
        feature_categories=configs.feature_categories,
        device=device,
        which_layout=configs.which_layout,
        which_sensor=which_sensor_dict,
        aperiodic_mode=configs.aperiodic_mode,
        min_r_squared=configs.min_r_squared,
        power_band_ratios_list=configs.power_band_ratios_list,
        layout_path=args.layout_path,
        freq_range_low=configs.psd_parametrization_freq_range_low,
        freq_range_high=configs.psd_parametrization_freq_range_high,
        peak_threshold=configs.psd_parametrization_peak_threshold,
        peak_width_limits=configs.psd_parametrization_peak_width_limits,
        min_peak_height=configs.psd_parametrization_min_peak_height,
        min_peak_epochs=min_peak_epochs,
    )

    for column in configs.extra_metadata_columns:
        if column == "if_eroom":
            features["if_eroom"] = empty_room_recording is not None
        elif column == "scanner":
            features["scanner"] = device
        elif column == "number_of_epochs":
            features["number_of_epochs"] = n_kept

    # Attach this participant's demographics from this run's own file.
    if (
        not args.defer_demographics
        and args.demographic_path
        and os.path.exists(args.demographic_path)
    ):
        demo = load_demographic_file(args.demographic_path)
        if participant_id in demo.index:
            demo_row = demo.loc[[participant_id]].copy()
            demo_row.index = features.index
            demo_row.insert(0, "participant_id", participant_id)
            demo_row = demo_row.drop(
                columns=[c for c in demo_row.columns if c in features.columns]
            )
            features = pd.concat([demo_row, features], axis=1)
        else:
            logger.warning(
                f"{participant_id} not found in {args.demographic_path}; "
                "no demographics added."
            )
    if configs.process_all_sessions:
        features["participant_id"] = participant_id
        features["run"] = run
        features["eye_condition"] = eye_condition


    features.to_csv(os.path.join(args.save_dir, f"{args.subject}.csv"))

    if configs.save_psds:
        psd_stage_report(
            raw_data=raw_data_for_psd,
            filtered_data=filtered_data,
            rejected_segments=rejected_segments,
            which_sensor_dict=which_sensor_dict,
            configs=configs,
            subject=args.subject,
            out_dir=save_psds_path,
            raw_sampling_rate=raw_sampling_rate,
            filtered_sampling_rate=sampling_rate,
            sl_segments=sl_segments,
            spectral_models=spectral_models,
            parametrization_method=configs.psd_parametrization_method,
            aperiodic_mode=configs.aperiodic_mode,
            aperiodic_fit_result=aperiodic_fit_result,
        )

    logger.info(
        f"The feature extraction process for the subject {args.subject} is complete."
    )
    end_time = datetime.now()
    elapsed = end_time - start_time
    logger.info(f"Script ended at {end_time}")
    logger.info(f"Total elapsed time: {elapsed}")


if __name__ == "__main__":

    main(sys.argv[1:])
