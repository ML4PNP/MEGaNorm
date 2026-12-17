import pickle
import pandas as pd
import json
import os
import re
import glob
from pathlib import Path
import mne
import numpy as np
from typing import Literal, Dict, Tuple, List, Optional
from typing import Optional
import warnings
from typing import Union
from mne.io.artemis123.utils import _read_pos
from pydantic import (
    BaseModel,
    Field,
    PositiveInt,
    PositiveFloat,
    confloat,
    conint,
    conlist,
    field_validator,
    NegativeInt,
    model_validator,
)
from mne.io.constants import FIFF
from meganorm.utils.erp import (
    _ERPTaskSettings,
    resolve_ica_settings,
    resolve_ica_fit_settings,
    _names,
    _name,
)
import logging
import secrets

logger = logging.getLogger(__name__)


_EYE_CODES = {
    "ec": "EC",
    "closed": "EC",
    "eyeclosed": "EC",
    "eyesclosed": "EC",
    "eo": "EO",
    "open": "EO",
    "eyeopen": "EO",
    "eyesopen": "EO",
    "dr": "DR",
    "darkroom": "DR",
}

class BandRatio(BaseModel):
    numerator: Literal["Delta", "Theta", "Alpha", "Beta", "Gamma"]
    denominator: Literal["Delta", "Theta", "Alpha", "Beta", "Gamma"]


class Config(BaseModel):
    """
    Configuration for preprocessing, artifact correction, source localization,
    and spectral or ERP feature extraction of neurophysiological signals.

    Parameters
    ----------
    analysis_type : {'rest', 'erp'}, default='rest'
        Analysis workflow. ERP raw-data processing requires ``which_sensor='eeg'``.
        Defaults listed below describe resting-state analysis unless stated
        otherwise. ERP resolves its own defaults for shared preprocessing fields;
        explicit values override them. See the configuration guide for details.
    erp : dict or None, optional
        ERP epoch settings (``tmin``, ``tmax``, ``baseline``), ``min_trials``,
        named ``components``, output flags, and optional ``bootstrap`` and
        ``bootstrap_n_repeats``. Only valid with ``analysis_type='erp'``.
        Bootstrap is disabled by default; the default repetition count is 100.
        Original measurements remain the primary IDPs when it is enabled.
    ica_mode : {'auto', 'physiological', 'iclabel', 'none'}, default='auto'
        ERP component-selection strategy. Auto chooses physiological channels
        when usable, otherwise ICLabel. ``apply_ica=False`` disables ICA.
    ica_l_freq : float, default=1.0
        ERP ICA fitting-copy high-pass cutoff in Hz, separate from the analysis
        filter. ICLabel requires at least 1 Hz.
    ica_h_freq : float or None, optional
        ERP ICA fitting-copy low-pass cutoff in Hz. None follows the resolved
        analysis low-pass setting.
    ica_resample_sfreq : float or None, optional
        ERP ICA fitting-copy sampling rate in Hz. None preserves its input rate.
    ica_label_threshold : float, default=0.8
        ERP ICLabel artifact probability threshold in (0, 1].
    which_meg_session : int, default=0
        Index of the MEG session to process.
    process_all_sessions : bool, default=False
        Process every matched recording of a participant as a separate job
        instead of only `which_meg_session`. Outputs are then named
        `<participant>_RunXX_<eye condition>_<random number>`.
    which_layout : {"all", "lobe", None}, default="all"
        Sensor layout grouping used for reporting/analysis.
    which_sensor : {"mag", "grad", "meg", "eeg", "opm"}, default="meg"
        Sensor type to process.
    drop_noisy_flat_channel : bool, default=True
        Drop channels flagged as noisy or flat before further processing.

    Filtering & Resampling
    -----------------------
    cutoffFreqLow, cutoffFreqHigh : float, PositiveInt, default=1.0, 40
        Bandpass filter cutoff frequencies (Hz).
    resampling_rate : PositiveInt, default=300
        Target sampling rate (Hz).
    digital_filter, notch_filter : bool, default=True
        Apply bandpass / line-noise notch filtering.
    apply_oversampled_temporal_projection : bool, default=False
        Apply oversampled temporal projection (OTP) denoising.
    apply_Head_movement_correction : bool, default=True
        Correct for head movement during recording.
    Head_movement_limit_from_mean : float, default=0.0015
        Maximum allowed deviation from mean head position (m).
    apply_chpi_filter : bool, default=False
        Filter out cHPI coil signals.

    ICA
    ---
    apply_ica : bool, default=True
        Apply ICA-based artifact correction.
    apply_ica_elbow_detection : bool, default=False
        Automatically select the number of ICA components via elbow detection.
    ica_n_component : PositiveInt or None, default=None
        Number of ICA components to compute.
    ica_max_iter : PositiveInt, default=800
        Maximum ICA iterations.
    ica_method : {"fastica", "infomax", "picard"}, default="fastica"
        ICA algorithm.
    ica_if_reject_by_annotation : bool, default=True
        Exclude annotated bad segments when fitting ICA.
    auto_ica_corr_thr : float, default=0.5
        Correlation threshold (0-1) for automatic ICA component rejection.

    Muscle Artifact Detection
    ---------------------------
    muscle_activity_thr : int, default=4
        Detection threshold for muscle artifacts.
    muscle_activity_min_length_good : float, default=0.1
        Minimum length of a clean segment retained after removal (s).
    muscle_activity_filter_freq : tuple[int, int], default=(110, 140)
        Frequency band used for muscle artifact detection (Hz).

    Environmental Noise Correction
    --------------------------------
    apply_environmental_noise_correction : bool, default=True
        Apply environmental/reference-based noise correction.
    ctf_gradient_comp_level : PositiveInt, default=3
        CTF gradient compensation level.
    apply_environmental_noise_ssp_with_eroom : bool, default=False
        Use empty-room SSP projectors for noise correction.
    apply_environmental_noise_ica_with_ref_meg : bool, default=False
        Use reference-MEG-guided ICA for environmental noise removal.
    environmental_noise_ica_with_ref_meg_thr : float, default=0.4
        Threshold for ref-MEG-guided ICA component rejection.
    environmental_noise_ica_with_ref_meg_method : {"together", "separate"}, default="separate"
        Whether to process reference channels jointly or separately.
    environmental_noise_ica_with_ref_meg_measure : {"zscore", "correlation"}, default="correlation"
        Metric used to score ICA components against reference channels.
    same_environmental_noise_removal : bool, default=False
        Reserved compatibility field; no effect in the current pipeline.

    EEG Reference & Bad-Segment Rejection
    ----------------------------------------
    rereference_method : {"average", "REST", None}, default="average"
        EEG re-referencing scheme. ERP also accepts a sequence of exact EEG/misc
        reference-electrode names; their arithmetic mean is subtracted and the
        reference-only channels are excluded from scalp analysis.
    bad_segment_removal_method : {"autoreject", "fixed_thr", None}, default="autoreject"
        Method for rejecting bad data segments.
    mag_var_threshold, grad_var_threshold, eeg_var_threshold : float
        Peak-to-peak amplitude rejection thresholds per channel type (T, T/m, V).
    mag_flat_threshold, grad_flat_threshold, eeg_flat_threshold : float
        Peak-to-peak flatness thresholds per channel type (T, T/m, V).
    zscore_std_thresh : PositiveInt, default=15
        Z-score threshold for outlier rejection.
    autoreject_n_interpolates : list[int], default=[1, 4, 8, 16, 32]
        Candidate interpolation counts for Autoreject.
    autoreject_consensus_percs : list[float]
        Candidate consensus percentages for Autoreject (11 values, 0-1).
    autoreject_cv : int or "auto", default="auto"
        Cross-validation folds for Autoreject.
    autoreject_thresh_method : {"bayesian_optimization", "random_search"}, default="bayesian_optimization"
        Threshold search strategy for Autoreject.

    Segmentation
    ------------
    segments_tmin, segments_tmax : PositiveInt, NegativeInt, default=20, -20
        Start/end cropping margins for resting-state recordings (s).
    segments_length, segments_overlap : int, default=5, 2
        Segment length and overlap (s).

    Source Localization
    --------------------
    apply_source_localization : bool, default=False
        Whether to perform source localization.
    apply_empty_room_recording : bool, default=True
        Use empty-room recordings for noise covariance estimation.
    apply_mri_QC : bool, default=False
        Run quality control on MRI/FreeSurfer output.
    apply_mri_template : bool, default=False
        Use a template MRI instead of subject-specific anatomy.
    freesurfer_template_path, freesurfer_home, freesurfer_license : str or None
        Paths to FreeSurfer template derivatives, installation, and license.
    force_new_watershed_bem : bool, default=False
        Recompute the watershed BEM surfaces.
    gcaatlas : bool, default=True
        Use the GCA atlas for subcortical segmentation.
    SL_source_space : {"surface", "volumetric"}, default="volumetric"
        Type of source space.
    SL_conductivity : tuple[float, ...], default=(0.3,)
        Head-model layer conductivities (three values required for EEG).
    SL_inverse_operator : {"lcmv"}, default="lcmv"
        Inverse operator method.
    source_space_spacing : {"ico3"..."ico6", "oct5", "oct6", "all"}, default="ico4"
        Source space resolution.
    source_space_spacing_number : {3, 4, 5, 6, None}, default=4
        Numeric resolution; must match `source_space_spacing`; use None for "all".
    coregisteration_final_n_iterations : int, default=20
        Iterations for the final coregistration refinement.
    coregisteration_final_nasion_weight : float, default=10.0
        Weight applied to the nasion fiducial during coregistration.
    covariance_method : str, default="empirical"
        Method for noise covariance estimation.

    Beamformer & Parcellation
    ----------------------------
    beamformer_pick_ori : {None, "normal", "max-power", "vector"}, default="max-power"
        Source orientation constraint.
    beamformer_weight_norm : {None, "unit-noise-gain", "nai", "unit-noise-gain-invariant"}, default="unit-noise-gain-invariant"
        Beamformer weight normalization.
    beamforme_depth : float, default=0.8
        Depth-weighting factor correcting for center-of-head bias.
    inverse_regularization_value : float, default=0.05
        Regularization applied to the data covariance matrix.
    apply_morphing : bool, default=False
        Morph source estimates to a common template brain.
    parcellation_parc : {None, "aparc.a2009s", "parac"}, default="aparc.a2009s"
        Predefined cortical parcellation.
    parcellation_annot_fname : Path or None
        Custom parcellation (.annot) file, used if `parcellation_parc` is None.

    PSD & Spectral Parametrization
    ---------------------------------
    psd_method : {"multitaper", "welch"}, default="welch"
        PSD estimation method.
    psd_n_overlap, psd_n_fft, psd_n_per_seg : PositiveInt, default=1, 2, 2
        Welch FFT/window durations and overlap (s), converted to samples internally.
    psd_parametrization_method : {"specparam", "irasa"}, default="specparam"
        Method for separating aperiodic and periodic spectral components.
    psd_parametrization_freq_range_low, psd_parametrization_freq_range_high : PositiveInt, default=3, 40
        Frequency range for spectral parametrization (Hz). Used by both methods.
    psd_parametrization_peak_threshold : PositiveFloat, default=2.0
        Peak detection threshold. Used by both methods.
    psd_parametrization_peak_width_limits : tuple[float, float], default=(1.0, 12.0)
        Allowed peak width range (Hz). Used by both methods.
    psd_parametrization_min_peak_height : float, default=0.0
        Minimum peak height for detection. Used by both methods.
    aperiodic_mode : {"knee", "fixed"}, default="fixed"
        Aperiodic component model.
    irasa_hset : tuple[float, float, float], default=(1.05, 2.0, 0.05)
        Resampling factor range/step for IRASA.
    specparam_res_save_path : str or None
        Reserved compatibility field; use save_psds for pipeline spectral outputs.
    save_source_localized_epochs, save_psds : bool, default=False
        Persist intermediate source-localized epochs / PSDs to disk.

    Feature Extraction
    -------------------
    freq_bands : dict[str, tuple[int, int]]
        Canonical frequency band definitions (Theta, Alpha, Beta, Gamma).
    individualized_band_ranges : dict[str, tuple[int, int]]
        Per-band offsets (Hz) used to individualize canonical bands.
    power_band_ratios_list : list[BandRatio]
        Band-power ratios to compute (e.g. Theta/Beta).
    min_r_squared : float, default=0.9
        Minimum R² required to accept a spectral model fit.
    feature_categories : dict[str, bool]
        Flags selecting which feature families to extract (offset, exponent,
        peak parameters, canonical/individualized band power, band ratios,
        hemispheric asymmetry).

    save_preprocessed_data, save_segmented_data : bool, default=False
        Save intermediate preprocessed recordings and epochs.
    extra_metadata_columns : list of str, default=[]
        Optional recording metadata: "if_eroom", "scanner", "number_of_epochs".
    lowest_num_of_epochs : int or None, default=None
        Minimum number of retained epochs required for feature extraction.

    Miscellaneous
    -------------
    random_state : int, default=42
        Random seed for reproducibility.

    Methods
    -------
    save(save_path, overwrite=False)
        Serialize the configuration to a JSON file.
    load(path)
        Load a configuration from a JSON file.

    """

    # Recording-level metadata added as columns to each subject's features CSV.
    # Demographic columns (age, sex, site, diagnosis, eyes) are joined later
    # in merge_fidp_demo, so they are not listed here.
    extra_metadata_columns: list[Literal["if_eroom", "scanner", "number_of_epochs"]] = (
        []
    )

    model_config = {"extra": "forbid"}

    which_meg_session: int = 0  # the first session
    process_all_sessions: bool = False

    which_layout: Literal["all", "lobe", None] = "all"
    analysis_type: Literal["rest", "erp"] = "rest"
    erp: _ERPTaskSettings | None = None

    which_sensor: Literal["mag", "grad", "meg", "eeg", "opm"] = "meg"

    drop_noisy_flat_channel: bool = True

    remove_nonfinite_segment_threshold: PositiveInt = 5

    # ICA
    apply_ica_elbow_detection: bool = False
    ica_n_component: int | float | None = None
    ica_max_iter: PositiveInt = 800
    ica_method: Literal["fastica", "infomax", "picard"] = "fastica"

    cutoffFreqLow: float | None = 1.0
    cutoffFreqHigh: PositiveInt | PositiveFloat | None = 40

    resampling_rate: PositiveInt | PositiveFloat | None = 300
    digital_filter: bool = True
    notch_filter: bool = True

    apply_oversampled_temporal_projection: bool = False

    apply_Head_movement_correction: bool = True
    Head_movement_limit_from_mean: float = 0.0015

    apply_chpi_filter: bool = False

    muscle_activity_thr: int = 4
    muscle_activity_min_length_good: float = 0.1
    muscle_activity_filter_freq: Tuple[int, int] = (110, 140)

    apply_environmental_noise_correction: bool = True
    same_environmental_noise_removal: bool = False
    ctf_gradient_comp_level: PositiveInt = 3
    apply_environmental_noise_ssp_with_eroom: bool = False
    apply_environmental_noise_ica_with_ref_meg: bool = False
    environmental_noise_ica_with_ref_meg_thr: float = 0.4
    ica_if_reject_by_annotation: bool = True
    environmental_noise_ica_with_ref_meg_method: Literal["together", "separate"] = (
        "separate"
    )
    environmental_noise_ica_with_ref_meg_measure: Literal["zscore", "correlation"] = (
        "correlation"
    )

    apply_ica: bool = True
    auto_ica_corr_thr: confloat(ge=0, le=1) = 0.5

    save_segmented_data: bool = False
    rereference_method: str | tuple[str, ...] | None = "average"

    bad_segment_removal_method: Literal["autoreject", "fixed_thr", None] = "autoreject"

    mag_var_threshold: float = 5000e-15
    grad_var_threshold: float = 5000e-13
    eeg_var_threshold: float | None = 40e-6
    mag_flat_threshold: float = 10e-15
    grad_flat_threshold: float = 10e-13
    eeg_flat_threshold: float | None = 1e-6
    zscore_std_thresh: PositiveInt = 15

    segments_tmin: PositiveInt = 20
    segments_tmax: NegativeInt = -20
    segments_length: PositiveInt = 5
    segments_overlap: int = 2

    save_preprocessed_data: bool = False

    # autoreject
    autoreject_n_interpolates: List[int] | None = [1, 4, 8, 16, 32]
    autoreject_consensus_percs: List[float] = list(np.linspace(0, 1.0, 11))
    autoreject_cv: Union[int, Literal["auto"]] = "auto"
    autoreject_thresh_method: Literal["bayesian_optimization", "random_search"] = (
        "bayesian_optimization"
    )

    # Source localization
    apply_source_localization: bool = False
    apply_empty_room_recording: bool = True
    apply_mri_QC: bool = False
    take_screenshot_of_coregisteration: bool = True
    apply_mri_template: bool = False
    freesurfer_template_path: Optional[str] = None
    freesurfer_home: Optional[str] = None
    freesurfer_license: Optional[str] = None
    coregisteration_scale_mode: Literal["uniform", "3-axis", None] = None
    force_new_watershed_bem: bool = False
    gcaatlas: bool = True
    SL_source_space: Literal["surface", "volumetric"] = "volumetric"
    SL_conductivity: Tuple[float, ...] = (0.3,)
    SL_inverse_operator: Literal["lcmv"] = "lcmv"

    bem_preflood_parameter_space: List[int] = [10, 15, 20, 30, 35]
    bem_preflood: int = 25
    bem_gcaatlas: bool = True
    bem_max_erosion_pct: float = 15.0
    bem_suspect_erosion_pct: float = 0.2
    bem_max_fine_segmentation_iteration: int = 100
    bem_plot_orientations: Literal["coronal", "axial", "sagittal", None] = "coronal"

    # Resolution of the cortical source space.
    source_space_spacing: Literal[
        "ico3", "ico4", "ico5", "ico6", "oct5", "oct6", "all"
    ] = "ico4"
    source_space_spacing_number: Literal[3, 4, 5, 6, None] = 4
    source_space_add_dist: Literal["patch", True, False] = "patch"

    save_transformation_FIF_file: bool = False
    coregisteration_final_n_iterations: int = 20
    coregisteration_final_nasion_weight: float = 10.0
    covariance_method: str = "empirical"

    # Determines whether to keep vectors for all source orientations
    # or to select a single fixed orientation, depending on the chosen algorithm.
    beamformer_pick_ori: Literal[None, "normal", "max-power", "vector"] = "max-power"
    beamformer_weight_norm: Literal[
        None, "unit-noise-gain", "nai", "unit-noise-gain-invariant"
    ] = "unit-noise-gain-invariant"

    # This parameter scales the activation to correct for head-center bias.
    beamforme_depth: confloat(ge=0, le=1) = 0.8

    # Regularization of the data covariance matrix.
    inverse_regularization_value: confloat(ge=0, le=1) = 0.05

    apply_morphing: bool = False

    # Cortical atlas used for parcellation.
    parcellation_parc: Literal[None, "aparc.a2009s", "parac"] = "aparc.a2009s"
    parcellation_mode: Literal["mean_flip", "mean", "auto", "pca_flip", "max"] = "auto"

    # A custom parcellation file
    parcellation_annot_fname: Optional[Path] = None

    # PSD
    psd_method: Literal["multitaper", "welch"] = "welch"
    psd_n_overlap: PositiveInt = 1
    psd_n_fft: PositiveInt = 2
    psd_n_per_seg: PositiveInt = 2

    psd_parametrization_method: Literal["specparam", "irasa"] = "specparam"
    # Shared by specparam and IRASA
    psd_parametrization_freq_range_low: PositiveInt = 3
    psd_parametrization_freq_range_high: PositiveInt = 40
    psd_parametrization_peak_threshold: PositiveFloat = 2.0
    psd_parametrization_peak_width_limits: Tuple[float, float] = (1.0, 12.0)
    psd_parametrization_min_peak_height: confloat(ge=0) = 0.0
    aperiodic_mode: Literal["knee", "fixed"] = "fixed"

    # IRASA only
    irasa_hset: Tuple[float, float, float] = (1.05, 2.0, 0.05)

    save_source_localized_epochs: bool = False
    save_psds: bool = False

    lowest_num_of_epochs: Optional[int] = None

    # Feature extraction
    freq_bands: Dict[str, Tuple[int, int]] = {
        "Theta": (3, 8),
        "Alpha": (8, 13),
        "Beta": (13, 30),
        "Gamma": (30, 40),
    }

    individualized_band_ranges: Dict[str, Tuple[int, int]] = {
        "Theta": (-2, 3),
        "Alpha": (-2, 3),
        "Beta": (-8, 9),
        "Gamma": (-5, 5),
    }

    power_band_ratios_list: List[BandRatio] = [
        BandRatio(numerator="Theta", denominator="Beta"),
        BandRatio(numerator="Theta", denominator="Alpha"),
        BandRatio(numerator="Alpha", denominator="Beta"),
        BandRatio(numerator="Delta", denominator="Beta"),
        BandRatio(numerator="Delta", denominator="Alpha"),
        BandRatio(numerator="Delta", denominator="Theta"),
    ]

    min_r_squared: confloat(ge=0, le=1) = 0.9

    feature_categories: Dict[str, bool] = {
        "Offset": True,
        "Exponent": True,
        "Peak_Center": False,
        "Peak_Power": False,
        "Peak_Width": False,
        "Adjusted_Canonical_Relative_Power": True,
        "Adjusted_Canonical_Absolute_Power": True,
        "Adjusted_Individualized_Relative_Power": False,
        "Adjusted_Individualized_Absolute_Power": False,
        "OriginalPSD_Canonical_Relative_Power": True,
        "OriginalPSD_Canonical_Absolute_Power": True,
        "OriginalPSD_Individualized_Relative_Power": False,
        "OriginalPSD_Individualized_Absolute_Power": False,
        "Adjusted_Band_Ratio": True,
        "OriginalPSD_Band_Ratio": True,
        "Hemispheric_Asymmetry_index": True,
        "Knee_Frequency": False,
    }

    specparam_res_save_path: Optional[str] = None
    random_state: int = 42

    @field_validator("feature_categories")
    @classmethod
    def feature_categories_fv(cls, value):
        required = set(cls.model_fields["feature_categories"].default)
        missing = required - set(value)
        unknown = set(value) - required
        if missing or unknown:
            raise ValueError(
                "feature_categories must include all supported families. "
                f"Missing: {sorted(missing)}; unknown: {sorted(unknown)}. "
                "Copy Config().feature_categories and change the desired flags."
            )
        return value

    # Independent fit-copy settings are ERP-specific, never a second config.
    ica_l_freq: PositiveFloat = 1.0
    ica_h_freq: PositiveFloat | None = None
    ica_resample_sfreq: PositiveFloat | None = None
    ica_mode: Literal["auto", "physiological", "iclabel", "none"] = "auto"
    ica_label_threshold: confloat(gt=0, le=1) = 0.8

    @model_validator(mode="before")
    @classmethod
    def resolve_analysis_defaults(cls, values):
        """Apply ERP defaults or validate legacy REST input constraints before parsing."""
        if not isinstance(values, dict):
            return values
        values = dict(values)
        if values.get("analysis_type", "rest") == "erp":
            defaults = dict(
                cutoffFreqLow=0.1,
                cutoffFreqHigh=35.0,
                resampling_rate=None,
                erp={},
                notch_filter=False,
                drop_noisy_flat_channel=False,
                ica_method="infomax",
                auto_ica_corr_thr=0.8,
                bad_segment_removal_method="fixed_thr",
                eeg_var_threshold=150e-6,
                eeg_flat_threshold=None,
                autoreject_cv=5,
                autoreject_n_interpolates=None,
                autoreject_consensus_percs=[0.2, 0.4, 0.6, 0.8, 1.0],
            )
            for name, default in defaults.items():
                values.setdefault(name, default)
            if values.get("ica_h_freq") is None:
                values["ica_h_freq"] = values["cutoffFreqHigh"]
        else:
            # Preserve the established REST input constraints for widened fields.
            from pydantic import TypeAdapter

            for name in ("cutoffFreqHigh", "resampling_rate"):
                if name in values:
                    values[name] = TypeAdapter(PositiveInt).validate_python(
                        values[name]
                    )
            if "ica_n_component" in values and values["ica_n_component"] is not None:
                values["ica_n_component"] = TypeAdapter(PositiveInt).validate_python(
                    values["ica_n_component"]
                )
            if values.get("rereference_method", "average") not in (
                "average",
                "REST",
                None,
            ):
                raise ValueError("REST reference must be average, REST or None.")
            for name in (
                "cutoffFreqLow",
                "eeg_var_threshold",
                "eeg_flat_threshold",
                "autoreject_n_interpolates",
            ):
                if name in values and values[name] is None:
                    raise ValueError(f"{name} cannot be None for REST.")
        return values

    def validate_sampling_rate(self, sfreq, *, include_ica=True):
        """Validate analysis and ICA fit filters against recording Nyquist.

        Parameters
        ----------
        sfreq : float
            Sampling rate in Hz; must be finite and positive.
        include_ica : bool, default=True
            Also validate the ICA fit cutoffs against this rate and the configured
            ICA resampling rate. False checks only enabled analysis filtering.

        Returns
        -------
        None
            Validation succeeds without modifying the configuration.

        Raises
        ------
        ValueError
            If the rate is invalid, an enabled filter cutoff reaches Nyquist, or
            enabled ICA fit settings are inconsistent.
        """
        if not np.isfinite(sfreq) or sfreq <= 0:
            raise ValueError("Sampling rate must be finite and positive.")
        if include_ica:
            resolve_ica_fit_settings(self, sfreq)
        if self.digital_filter and any(
            value is not None and value >= sfreq / 2
            for value in (self.cutoffFreqLow, self.cutoffFreqHigh)
        ):
            raise ValueError("Filter cutoffs must be below the Nyquist frequency.")

    @model_validator(mode="after")
    def analysis_settings_mv(self):
        """Validate cross-field analysis, ERP preprocessing and rejection settings."""
        if self.analysis_type == "rest" and self.erp is not None:
            raise ValueError("ERP settings require analysis_type='erp'.")
        if self.analysis_type == "erp":
            if self.erp is None:
                raise ValueError("ERP analysis requires ERP settings.")
            if self.which_sensor != "eeg" or self.apply_source_localization:
                raise ValueError(
                    "Integrated ERP configuration supports EEG sensor space only."
                )
            if self.apply_ica_elbow_detection:
                raise ValueError(
                    "ERP apply_ica_elbow_detection is unsupported; set it to False."
                )
            if self.notch_filter or self.drop_noisy_flat_channel:
                raise ValueError(
                    "ERP notch_filter and drop_noisy_flat_channel are unsupported; set them to False."
                )
            resolve_ica_settings(self)
            resolve_ica_fit_settings(self)
            for value in (
                self.cutoffFreqLow,
                self.cutoffFreqHigh,
                self.resampling_rate,
                self.ica_l_freq,
                self.ica_h_freq,
                self.ica_resample_sfreq,
            ):
                if value is not None and (not np.isfinite(value) or value <= 0):
                    raise ValueError(
                        "Filter and sampling frequencies must be positive and finite."
                    )
            if (
                self.cutoffFreqLow is not None
                and self.cutoffFreqHigh is not None
                and self.cutoffFreqLow >= self.cutoffFreqHigh
            ):
                raise ValueError("cutoffFreqLow must be below cutoffFreqHigh.")
            n = self.ica_n_component
            if n is not None and not (
                type(n) is int and n >= 2 or type(n) is float and 0 < n < 1
            ):
                raise ValueError(
                    "ICA components must be an integer >=2 or a fraction in (0, 1)."
                )
            if (
                not np.isfinite(self.auto_ica_corr_thr)
                or not 0 < self.auto_ica_corr_thr <= 1
            ):
                raise ValueError("ICA correlation threshold must be in (0, 1].")
            if isinstance(self.rereference_method, str):
                if self.rereference_method != "average":
                    raise ValueError(
                        "ERP reference must be 'average', None, or a list of channel names."
                    )
            elif self.rereference_method is not None:
                _names(self.rereference_method)
            for value in (self.eeg_var_threshold, self.eeg_flat_threshold):
                if value is not None and (not np.isfinite(value) or value <= 0):
                    raise ValueError(
                        "EEG rejection thresholds must be positive and finite."
                    )
            if (
                self.eeg_var_threshold is not None
                and self.eeg_flat_threshold is not None
                and self.eeg_flat_threshold >= self.eeg_var_threshold
            ):
                raise ValueError("Flat threshold must be below rejection threshold.")
            if self.resampling_rate is not None:
                self.validate_sampling_rate(self.resampling_rate, include_ica=False)
            if type(self.random_state) is not int or self.random_state < 0:
                raise ValueError("ERP random_state must be a nonnegative integer.")
            if self.bad_segment_removal_method == "autoreject":
                if type(self.autoreject_cv) is not int or self.autoreject_cv < 2:
                    raise ValueError("ERP autoreject_cv must be an integer >=2.")
                counts = self.autoreject_n_interpolates
                if counts is not None and (
                    not counts or min(counts) < 0 or len(set(counts)) != len(counts)
                ):
                    raise ValueError(
                        "autoreject_n_interpolates must contain unique nonnegative integers."
                    )
                consensus = self.autoreject_consensus_percs
                if (
                    not consensus
                    or len(set(consensus)) != len(consensus)
                    or any(not np.isfinite(v) or not 0 < v <= 1 for v in consensus)
                ):
                    raise ValueError(
                        "autoreject_consensus_percs must contain unique finite fractions in (0, 1]."
                    )
        return self

    @model_validator(mode="after")
    def processing_ranges_mv(self):
        if self.analysis_type == "erp":
            return self
        if not 0 <= self.segments_overlap < self.segments_length:
            raise ValueError(
                "segments_overlap must be nonnegative and shorter than segments_length."
            )
        if self.digital_filter and not 0 <= self.cutoffFreqLow < self.cutoffFreqHigh:
            raise ValueError(
                "Bandpass cutoffs must satisfy 0 <= cutoffFreqLow < cutoffFreqHigh."
            )
        if self.digital_filter and self.cutoffFreqHigh >= self.resampling_rate / 2:
            raise ValueError(
                "cutoffFreqHigh must be below the resampled Nyquist frequency."
            )
        if (
            not self.psd_parametrization_freq_range_low
            < self.psd_parametrization_freq_range_high
        ):
            raise ValueError(
                "The spectral fitting lower limit must be below the upper limit."
            )
        if self.psd_parametrization_freq_range_high >= self.resampling_rate / 2:
            raise ValueError(
                "The spectral fitting range must be below the resampled Nyquist frequency."
            )
        if (
            self.psd_parametrization_method == "specparam"
            and self.psd_method == "welch"
        ):
            if self.psd_n_overlap >= self.psd_n_per_seg:
                raise ValueError("psd_n_overlap must be shorter than psd_n_per_seg.")
            if self.psd_n_fft < self.psd_n_per_seg:
                raise ValueError("psd_n_fft must be at least psd_n_per_seg.")
        low, high = self.psd_parametrization_peak_width_limits
        if not 0 < low <= high:
            raise ValueError("Spectral peak width limits must be positive and ordered.")
        start, stop, step = self.irasa_hset
        if not 1 < start < stop or step <= 0:
            raise ValueError(
                "irasa_hset requires 1 < start < stop and a positive step."
            )
        if self.psd_parametrization_method == "irasa":
            hmax = max(self.irasa_hset)
            evaluated_low = self.psd_parametrization_freq_range_low / hmax
            evaluated_high = self.psd_parametrization_freq_range_high * hmax
            if evaluated_high >= self.resampling_rate / 2:
                raise ValueError(
                    "The IRASA resampling range must stay below the resampled Nyquist frequency."
                )
            if self.digital_filter and not (
                self.cutoffFreqLow <= evaluated_low
                and evaluated_high <= self.cutoffFreqHigh
            ):
                raise ValueError(
                    "IRASA requires the bandpass to include the spectral fitting "
                    "range expanded by irasa_hset. For the default 3-40 Hz range, "
                    "use cutoffFreqHigh=80 or higher."
                )
        if self.bad_segment_removal_method == "fixed_thr":
            sensors = {"meg": ("mag", "grad"), "opm": ("mag",)}.get(
                self.which_sensor, (self.which_sensor,)
            )
            for sensor in sensors:
                flat = getattr(self, f"{sensor}_flat_threshold")
                reject = getattr(self, f"{sensor}_var_threshold")
                if not 0 <= flat < reject:
                    raise ValueError(
                        f"{sensor}_flat_threshold must be nonnegative and below {sensor}_var_threshold."
                    )
        return self

    @field_validator("muscle_activity_thr")
    def muscle_activity_thr_fv(cls, v):
        if v < 3:
            warnings.warn(
                "Select a higher threshold for muscle activity artifacts. Low values "
                "remove clean data."
            )
        return v

    @field_validator("muscle_activity_filter_freq")
    def muscle_activity_filter_freq_fv(cls, v):
        if v[0] < 100:
            warnings.warn(
                f"Muscle activity artifact affects higher frequencies than {v[0]} Hz."
            )
        return v

    @model_validator(mode="after")
    def SL_conductivity_mv(self):
        if (
            len(self.SL_conductivity) != 3
            and self.which_sensor == "eeg"
            and self.apply_source_localization
        ):
            raise ValueError(
                "In the case of EEG, you must have a three layers conductivity model due to volume conduction."
            )
        return self

    @model_validator(mode="after")
    def source_space_res(self):
        if self.source_space_spacing == "all":
            if self.source_space_spacing_number is not None:
                raise ValueError(
                    "source_space_spacing_number must be None when source_space_spacing='all'"
                )
            return self
        if int(self.source_space_spacing[-1]) != self.source_space_spacing_number:
            raise ValueError(
                "The source_space_spacing and source_space_spacing_number should match"
            )
        return self

    @model_validator(mode="after")
    def beamformer_arg_check(self):
        if (
            self.beamformer_pick_ori == "vector"
            and self.beamformer_weight_norm != "unit-noise-gain-invariant"
        ):

            error_msg = (
                "If you wish to compute a vector beamformer, it is necessary to use"
                " unit-noise-gain-invariant for weight_norm argument. This is for addressing"
                " the center of head bias where deeper sources can have larger scale than"
                " superfacial sources."
            )

            raise ValueError(error_msg)
        return self

    @model_validator(mode="after")
    def center_head_bias_scale_check(self):
        if not self.beamforme_depth and self.SL_source_space == "volumetric":
            error_msg = (
                "If you want to use volumetric source space (interested in deeper sources),"
                " please define beamforme_depth as positive float number, i.e., 0.8. This is used to address"
                " the center of head bias."
            )
            raise ValueError(error_msg)
        return self

    @model_validator(mode="after")
    def ica_e_noise_removal(self):
        if (
            self.environmental_noise_ica_with_ref_meg_measure == "correlation"
            and not 0 < self.environmental_noise_ica_with_ref_meg_thr < 1
        ):

            error_mg = (
                "If the threshold method for removing environmental noise using "
                "ICA and ref-MEG is correlation, the corresponding measure must be between 0 and 1."
            )
            raise ValueError(error_mg)
        return self

    @model_validator(mode="after")
    def pacellation_checker(self):
        if not self.parcellation_parc and not self.parcellation_annot_fname:
            raise ValueError(
                "Parcellation should be passed. Otherwise pass a custom parcellation file (.annot)"
            )
        return self

    @model_validator(mode="after")
    def mri_template_check(self):
        if self.apply_mri_template and not self.freesurfer_template_path:
            err_msg = (
                "In order to apply template MRI for source localization, a path to already freesurfer-preprocessed"
                "derivatives is necessary"
            )
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def either_template_mri_or_mri_qc(self):
        if self.apply_mri_QC and self.apply_mri_template:
            err_msg = (
                "You can not apply MRI QC on already preprocessed freesurfer template"
            )
            raise ValueError(err_msg)
        return self

    def save(self, save_path: str, overwrite=False):
        "save the configurations to a JSON file"

        if os.path.exists(save_path) and overwrite == False:
            err_msg = f"A configuration file already exists in this directory: {save_path}. Set the overwrite to True."
            raise FileExistsError(err_msg)

        with open(save_path, "w") as file:
            file.write(self.model_dump_json(indent=4))

    @classmethod
    def load(cls, path: str):
        # Load configuration from a JSON file
        with open(path, "r") as file:
            cfg = json.load(file)
        return cls(**cfg)


def _resolve_artemis_pos_file(path, pos_file, logger):
    """Return an explicit pos/dig file, or find one near the recording."""
    if pos_file:
        return pos_file

    # .pos usually lives in a sibling Headshape/ folder, not next to the run,
    # so widen the search one directory up before giving up.
    search_roots = [Path(path).parent, Path(path).parents[1]]
    for root in search_roots:
        matches = sorted(glob.glob(f"{root}/**/*.pos", recursive=True))
        if matches:
            if len(matches) > 1:
                logger.warning(
                    f"{len(matches)} .pos files found under {root}; using {matches[0]}."
                )
            return matches[0]

    err_msg = (
        f"No .pos file found near the Artemis recording {path} "
        f"(searched {', '.join(str(r) for r in search_roots)})."
    )
    logger.error(err_msg)
    raise FileNotFoundError(err_msg)


def _add_artemis_headshape(data, path, pos_file, logger):
    """Attach head-shape points to an already-converted Artemis FIF."""
    existing = data.info["dig"] or []
    n_extra = sum(1 for d in existing if d["kind"] == FIFF.FIFFV_POINT_EXTRA)
    if n_extra:
        logger.info(
            f"Artemis FIF already carries {n_extra} head-shape points; "
            "not adding any from a .pos/.fif file."
        )
        return data

    resolved = _resolve_artemis_pos_file(path, pos_file, logger)
    ext = str(resolved).split(".")[-1].lower()

    if ext == "pos":
        digs = _read_pos(fname=resolved)
        with data.info._unlock():
            data.info["dig"] = existing + digs
            data.info["dig"] = mne._fiff._digitization._format_dig_points(
                data.info["dig"]
            )
        logger.info(f"Head shape .pos file {resolved} was added to the Artemis FIF.")
    elif ext == "fif":
        dig = mne.channels.read_dig_fif(resolved)
        data.set_montage(dig, on_missing="warn")
        logger.info(f"Head shape .fif file {resolved} was added to the Artemis FIF.")
    else:
        logger.warning(
            f"pos_file '{resolved}' has unrecognized extension '.{ext}'; "
            "no head-shape/dig info was added to the recording."
        )

    return data


def select_session_path(pattern, index=0):
    """
    Resolve a '*'-separated glob pattern to a single path.

    Returns None when `pattern` is falsy, so callers can pass optional
    CLI arguments straight through.
    """
    if not pattern:
        return None
    candidates = [p for p in pattern.split("*") if p]
    return candidates[index]


def infer_device(path, device_type, which_sensor, logger):
    """Determine the acquisition device from an explicit override or the path."""
    MEG_DEVICE_BY_EXTENSION = {"ds": "CTF", "fif": "MEGIN", "bin": "ARTEMIS123"}
    if which_sensor == "eeg":
        return path.split(".")[-1].upper()

    if device_type:
        return device_type.upper()
    if "4D" in path:
        return "BTI"

    extension = path.split(".")[-1].lower()
    if extension in MEG_DEVICE_BY_EXTENSION:
        return MEG_DEVICE_BY_EXTENSION[extension]

    err_msg = "The provided MEG recording is not supported yet."
    logger.error(err_msg)
    raise ValueError(err_msg)


def load_recording(
    device, path, empty_room_recording_path, configs, logger, pos_file=None
):
    """Load data"""

    use_empty_room = configs.apply_empty_room_recording and (
        configs.apply_source_localization
        or configs.apply_environmental_noise_ssp_with_eroom
    )

    if device == "CTF":
        data = mne.io.read_raw_ctf(path, preload=True)

        if pos_file:
            ext = pos_file.split(".")[-1].lower()
            if ext == "pos":
                digs = _read_pos(fname=pos_file)
                with data.info._unlock():
                    data.info["dig"] = (data.info["dig"] or []) + digs
                    data.info["dig"] = mne._fiff._digitization._format_dig_points(
                        data.info["dig"]
                    )
                logger.info(
                    "Head shape .pos file was found and added to the CTF recording"
                )
            elif ext == "fif":
                dig = mne.channels.read_dig_fif(pos_file)
                data.set_montage(dig, on_missing="warn")
                logger.info(
                    "Head shape .fif file was found and added to the CTF recording"
                )
            else:
                logger.warning(
                    f"pos_file '{pos_file}' has unrecognized extension '.{ext}'; "
                    "no head-shape/dig info was added to the recording."
                )

        if empty_room_recording_path and use_empty_room:
            empty_room_recording = mne.io.read_raw_ctf(
                empty_room_recording_path, preload=True
            )
            logger.info("Empty room recording was found")
        elif not empty_room_recording_path and use_empty_room:
            empty_room_recording = None
            logger.warning("No empty room recording was found")
        else:
            empty_room_recording = None

    elif device == "BTI":
        temp_hs_file_path = os.path.join(path, "hs_file")
        hs_file = temp_hs_file_path if os.path.exists(temp_hs_file_path) else None
        if not hs_file:
            convert = False
        else:
            convert = True
        data = mne.io.read_raw_bti(
            pdf_fname=os.path.join(path, "c,rfDC"),
            config_fname=os.path.join(path, "config"),
            head_shape_fname=hs_file,
            preload=True,
            convert=convert,
        )
        if empty_room_recording_path and use_empty_room:
            empty_room_recording = mne.io.read_raw_bti(
                pdf_fname=os.path.join(empty_room_recording_path, "c,rfDC"),
                config_fname=os.path.join(empty_room_recording_path, "config"),
                head_shape_fname=None,
                convert=convert,
                preload=True,
            )
            logger.info("Empty room recording was found")
        elif not empty_room_recording_path and use_empty_room:
            empty_room_recording = None
            logger.info("No empty room recording was found")
        else:
            empty_room_recording = None

    elif device == "ARTEMIS123":
        # Artemis recordings may arrive as the native .bin or as a FIF that was
        # converted beforehand. read_raw_artemis123 only accepts the .bin, so
        # anything already in FIF goes through the standard FIF reader.
        if str(path).lower().endswith(".fif"):
            data = mne.io.read_raw_fif(path, preload=True)
            if configs.apply_source_localization:
                data = _add_artemis_headshape(data, path, pos_file, logger)
        else:
            if configs.apply_source_localization:
                data = mne.io.read_raw_artemis123(
                    path,
                    preload=True,
                    pos_fname=_resolve_artemis_pos_file(path, pos_file, logger),
                    add_head_trans=True,
                )
            else:
                data = mne.io.read_raw_artemis123(
                    path,
                    preload=True,
                )

        if empty_room_recording_path and use_empty_room:
            if str(empty_room_recording_path).lower().endswith(".fif"):
                empty_room_recording = mne.io.read_raw_fif(
                    empty_room_recording_path, preload=True
                )
            else:
                empty_room_recording = mne.io.read_raw_artemis123(
                    empty_room_recording_path,
                    preload=True,
                )
            logger.info("Empty room recording was found")
        elif not empty_room_recording_path and use_empty_room:
            empty_room_recording = None
            logger.info("No empty room recording was found")
        else:
            empty_room_recording = None

    else:
        data = mne.io.read_raw(path, preload=True)
        if empty_room_recording_path and use_empty_room:
            empty_room_recording = mne.io.read_raw(
                empty_room_recording_path, preload=True
            )
            logger.info("Empty room recording was found")
        elif not empty_room_recording_path and use_empty_room:
            empty_room_recording = None
            logger.info("No empty room recording was found")
        else:
            empty_room_recording = None

    return data, empty_room_recording


def merge_fidp_demo(
    demographic_paths: list,
    features_dir: str,
    dataset_names: list,
    drop_columns: list = ["eyes"],
):
    """
    Merge demographic metadata and extracted features into a single DataFrame.

    This function loads demographic data and feature data,
    assigns a site label to each participant if missing, removes unnecessary columns,
    and merges demographic information with corresponding extracted features.

    Parameters
    ----------
    demographic_paths : list of str
        Paths to demographic files for the datasets.
    features_dir : str
        Path to the directory containing the extracted features ('all_features.csv').
    dataset_names : list of str
        List of dataset names corresponding to each dataset path. Used to populate
        missing 'site' information if necessary.
    drop_columns : list of str, optional
        Columns to drop from the demographic data before merging. Default is ["eyes"].

    Returns
    -------
    data : pandas.DataFrame
    """

    demographic_df = pd.DataFrame()

    for counter, demo_path in enumerate(demographic_paths):
        if not demo_path or not os.path.exists(demo_path):
            raise FileNotFoundError(
                f"The demographic file for dataset '{dataset_names[counter]}' was not "
                f"found at: {demo_path}. Set 'demographic_path' for this dataset, or "
                "create the file with 'make_demo_file_bids'."
            )
        demo = load_demographic_file(demo_path)

        if "site" not in demo.columns:
            demo["site"] = dataset_names[counter]

        demographic_df = pd.concat([demographic_df, demo], axis=0)

    # Drop unnecessary columns
    if drop_columns:
        demographic_df.drop(columns=drop_columns, errors="ignore", inplace=True)

    feature_path = os.path.join(features_dir, "all_features.csv")
    if not os.path.exists(feature_path):
        raise FileNotFoundError(
            f"The file 'all_features.csv' is missing in the directory: {features_dir}."
        )
    features_df = pd.read_csv(feature_path, index_col=0, dtype={0: str, "participant_id": str})
    features_df.index = features_df.index.astype(str)

    if "participant_id" in features_df.columns:
        # One row per run: give every run its participant's demographics.
        # Columns present in both (e.g. eye condition) keep the per-run value.
        features_df["participant_id"] = features_df["participant_id"].astype(str)
        overlap = [c for c in demographic_df.columns if c in features_df.columns]
        demo_cols = [c for c in demographic_df.columns if c not in overlap]
        data = features_df.join(
            demographic_df[demo_cols], on="participant_id", how="inner"
        )
        # Demographic columns first, as in the one-row-per-participant layout.
        data = data[demo_cols + list(features_df.columns)]
    else:
        # Merge demographic and features
        data = demographic_df.join(features_df, how="inner")

    data.index.name = None

    return data


def merge_datasets_with_glob(datasets, process_all_sessions=False):
    """
    Merges file paths across multiple datasets using glob pattern matching.

    This function walks through the provided datasets' base directories to find
    subject folders and file paths matching a specified task and file ending.

    If `process_all_sessions` is False, each subject gets one entry keyed by
    its ID, holding all its matched recordings joined with '*'; the session
    used is chosen later by `which_meg_session`.

    If `process_all_sessions` is True, each matched recording gets its own
    entry keyed '<subject>_RunXX_<eye condition>_<random number>'. The random
    number is drawn once per subject per launch and shared by all its runs.
    Event, trans and annotation files are paired with the recordings by
    position, which requires one such file per recording.

    Parameters
    ----------
    datasets : dict
        Dataset configuration dictionary. Each dataset must define
        ``base_dir``, ``task``, and ``ending``. Additional optional entries
        configure recording device, line frequency, empty-room recordings,
        source-localization inputs, layout, montage and event files.
        source-localization inputs, and event files.
    process_all_sessions : bool, optional
        Create one entry per recording instead of one per subject.
        Default is False.

    Returns
    -------
    dict
        Mapping of entry keys to metadata. Every entry holds
        'participant_id' (the plain subject ID) and 'run_index' (None when
        `process_all_sessions` is False). With multiple runs, entries also
        hold 'eye_condition'. Only subjects with at least one matched file
        are included.
    """

    def join_with_star(lst):
        if not lst:
            return None
        if len(lst) == 1:
            return lst[0] + "*"
        return "*".join(lst)

    def pick_for_run(paths, run_index, n_runs, what, run_name):
        """Pair a per-run file with its recording by position."""
        if not paths:
            return None
        if len(paths) == n_runs:
            return paths[run_index] + "*"
        logger.warning(
            f"{run_name}: {len(paths)} {what} files for {n_runs} recordings; "
            f"cannot pair them, so no {what} file is used."
        )
        return None

    subjects = {}

    for dataset_name, dataset_info in datasets.items():
        base_dir = dataset_info["base_dir"]
        task = dataset_info["task"]
        ending = dataset_info["ending"]

        device = dataset_info.get("device_type", None)

        line_freq = dataset_info.get("line_freq", 50)

        empty_room_task = dataset_info.get("empty_room_task", None)
        empty_room_path = dataset_info.get("empty_room_path", None)
        empty_room_ending = dataset_info.get("empty_room_ending", None)

        surfaces = dataset_info.get("surfaces_dir", None)

        event_file_path = dataset_info.get("event_file_path", None)
        event_file_task = dataset_info.get("event_file_task", None)
        event_file_ending = dataset_info.get("event_file_ending", None)
        event_of_interest = dataset_info.get("event_of_interest", None)

        trans_file_p = dataset_info.get("trans_path", None)
        pos_file_p = dataset_info.get("pos_path", None)
        pos_file_ending = dataset_info.get("pos_file_ending", None)

        annotation_p = dataset_info.get("annotation_path", None)
        annotaion_task_name = dataset_info.get("annotaion_task_name", None)
        annotation_ending = dataset_info.get("annotation_ending", None)

        layout_path = dataset_info.get("layout_path", None)
        demographic_path = dataset_info.get(
            "demographic_path", os.path.join(base_dir, "participants_bids.tsv")
        )
        montage_path = dataset_info.get("montage_path", None)

        # Read the eye condition once per dataset, not once per run.
        eyes_by_subject = {}
        if process_all_sessions and demographic_path and os.path.exists(demographic_path):
            demo = load_demographic_file(demographic_path)
            if "eyes" in demo.columns:
                eyes_by_subject = demo["eyes"].to_dict()
            else:
                logger.warning(
                    f"No 'eyes' column in {demographic_path}; "
                    "eye condition will be 'eyesNA' in file names."
                )

        dirs = sorted(
            d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))
        )

        for subj in dirs:

            # resting state data
            rs_record_paths = sorted(
                glob.glob(f"{base_dir}/{subj}/**/*{task}*{ending}", recursive=True)
            )
            if not rs_record_paths:
                continue

            # empty room record
            if empty_room_task:
                er_record_paths = sorted(
                    glob.glob(
                        f"{empty_room_path}/{subj}/**/*{empty_room_task}*{empty_room_ending}",
                        recursive=True,
                    )
                )
            else:
                er_record_paths = None

            # freesurfer surfaces
            if surfaces:
                if os.path.isdir(os.path.join(surfaces, subj)):
                    surface = surfaces
                else:
                    surface = None
            else:
                surface = None

            # event file
            if event_file_task and event_file_path:
                event_record_paths = sorted(
                    glob.glob(
                        f"{event_file_path}/{subj}/**/*{event_file_task}*{event_file_ending}",
                        recursive=True,
                    )
                )
            else:
                event_record_paths = None

            # trans file
            if trans_file_p:
                trans_path = sorted(
                    glob.glob(f"{trans_file_p}/{subj}/**/*-trans.fif", recursive=True)
                )
            else:
                trans_path = None

            # pos file
            if pos_file_p and pos_file_ending:
                pos_path = sorted(
                    glob.glob(
                        f"{pos_file_p}/{subj}/**/*{pos_file_ending}", recursive=True
                    )
                )
            else:
                pos_path = None

            if annotation_p:
                # Match the full ID so sub-1 cannot reuse sub-10's annotations.
                annotation_path = sorted(
                    glob.glob(
                        f"{annotation_p}/{subj}/**/*{annotaion_task_name}*{annotation_ending}",
                        recursive=True,
                    )
                )
            else:
                annotation_path = None

            entry = {
                "participant_id": subj,
                "run_index": None,
                "rest_record": join_with_star(rs_record_paths),
                "device": device,
                "line_freq": str(line_freq),
                "empty_room_record": join_with_star(er_record_paths),
                "mri_surface": surface,
                "dataset_name": dataset_name,
                "site": dataset_info.get("site_name", dataset_name),
                "event_record": join_with_star(event_record_paths),
                "event_of_interest": str(event_of_interest),
                "trans_path": join_with_star(trans_path),
                "pos_path": join_with_star(pos_path),
                "annotation_path": join_with_star(annotation_path),
                "layout_path": layout_path,
                "demographic_path": demographic_path,
                "montage_path": montage_path,
            }

            if not process_all_sessions:
                subjects[subj] = entry
                continue

            # One entry per recording. Empty-room and .pos files stay shared;
            # the job uses the last match, as before.
            eyes = normalize_eye_condition(eyes_by_subject.get(subj))
            rn = f"{secrets.randbelow(1_000_000):06d}"
            n_runs = len(rs_record_paths)

            for run_index, rest_path in enumerate(rs_record_paths):
                new_subj = f"{subj}_Run{run_index + 1:02d}_{eyes}_{rn}"
                subjects[new_subj] = {
                    **entry,
                    "run_index": run_index,
                    "eye_condition": eyes,
                    "rest_record": rest_path + "*",
                    "event_record": pick_for_run(
                        event_record_paths, run_index, n_runs, "event", new_subj
                    ),
                    "trans_path": pick_for_run(
                        trans_path, run_index, n_runs, "trans", new_subj
                    ),
                    "annotation_path": pick_for_run(
                        annotation_path, run_index, n_runs, "annotation", new_subj
                    ),
                }

    return subjects


def normalize_eye_condition(value):
    """Map a free-text eye condition to a short, file-name-safe code."""
    if value is None or pd.isna(value):
        return "eyesNA"
    key = re.sub(r"[^a-z]", "", str(value).lower())
    if key in {"", "nan", "na", "none", "nr"}:
        return "eyesNA"
    if key in _EYE_CODES:
        return _EYE_CODES[key]
    return re.sub(r"[^A-Za-z0-9]", "", str(value)) or "eyesNA"


def load_demographic_file(path, index_col=0):
    """Read a participants/demographic table (.tsv, .txt, .csv, .xlsx)."""
    ext = os.path.splitext(path)[1].lower()
    index_dtype = (
        {index_col: str} if index_col is not None and index_col is not False else None
    )
    if ext in (".tsv", ".txt"):
        df = pd.read_csv(path, sep="\t", index_col=index_col, dtype=index_dtype)
    elif ext == ".csv":
        df = pd.read_csv(path, index_col=index_col, dtype=index_dtype)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, index_col=index_col)
    else:
        raise ValueError(f"Unsupported demographic file type: {path}")
    df.index = df.index.astype(str)
    return df


def make_demo_file_bids(
    file_dir: str, save_dir: str, id_col: int, age_col: int, *columns
) -> None:
    """
    Convert formats of demographic data into a single format so it can be used
    in later stages.

    Parameters
    ----------
    file_dir : str
        Path to the input demographic file (supports CSV, TSV, or XLSX).
    save_dir : str
        Path where the BIDS-formatted demographic file will be saved (as TSV).
    id_col : int
        Column index containing the participant ID.
    age_col : int
        Column index containing participant age.
    *columns : dict
        Additional column specifications. Each dictionary may define
        ``col_name``, ``col_id``, ``single_value``, and ``mapping``.

    Returns
    -------
    None
    """
    for col in columns:
        if col.get("single_value") is not None and col.get("mapping") is not None:
            raise ValueError(
                "'single_value' and 'mapping' can not be both defined. One of them must be None; see the documentation!"
            )

    # Load input file based on extension
    extension = os.path.splitext(file_dir)[1].lower()
    if extension == ".xlsx":
        df = pd.read_excel(file_dir)
    elif extension == ".csv":
        df = pd.read_csv(file_dir, dtype={id_col: str})
    elif extension == ".tsv":
        df = pd.read_csv(file_dir, sep="\t", dtype={id_col: str})
    else:
        raise ValueError(f"Unsupported file type for: {file_dir}")

    # Initialize new dataframe with required fields
    new_df = pd.DataFrame(
        {"participant_id": df.iloc[:, id_col], "age": df.iloc[:, age_col]}
    )

    for col in columns:
        col_name = col.get("col_name")
        col_id = col.get("col_id")
        mapping = col.get("mapping")
        single_value = col.get("single_value")

        if col_name is None:
            raise ValueError("Each column dictionary must contain a 'col_name'.")

        if col_id is not None:
            new_df[col_name] = df.iloc[:, col_id]
            if mapping:
                new_df[col_name] = new_df[col_name].map(mapping)
        elif single_value is not None:
            new_df[col_name] = single_value
        else:
            raise ValueError(
                f"Column '{col_name}' must have either 'col_id' or 'single_value'."
            )

        # Special case handling
        if col_name == "diagnosis":
            new_df[col_name] = new_df[col_name].fillna("nan")

    # Remove duplicate participants
    new_df = new_df.drop_duplicates(subset="participant_id", keep="first")

    save_dir = os.path.join(save_dir, "participants_bids.tsv")
    # Save as BIDS-compatible TSV
    new_df.to_csv(save_dir, sep="\t", index=False)


def set_path(project_dir):
    """
    Create and initialize directory structure for a given project.

    This function generates a set of predefined directories for
    feature extraction and normative modeling workflows within the
    specified project directory. If any of these directories do not
    exist, they will be created. The function returns the path to the
    features log directory.

    Parameters
    ----------
    project_dir : str
        Path to the root project directory where the folder structure
        will be created.

    Returns
    -------
    str
        Absolute path to the 'log' directory inside the 'Features'
        folder.

    Notes
    -----
    The function creates the following directory structure:

    - ``Features/``
      - ``log/`` (for saving logs of feature extraction)
      - ``temp/`` (for temporarily storing extracted features)
      - ``figures/`` (for saving generated figures)

    - ``Normative modeling/``
      - ``Runs/`` (for saving model run outputs)
      - ``Figures/`` (for visual outputs related to modeling)
      - ``Models summary/`` (for summaries of model results)
    """

    def make_folder(path):
        if not os.path.isdir(path):
            os.makedirs(path)

    # Feature extraction
    features_dir = os.path.join(project_dir, "Features")
    features_log_path = os.path.join(features_dir, "log_slurm_jobs")
    features_temp_path = os.path.join(features_dir, "temp")
    exluded_participants_path = os.path.join(features_dir, "excluded_participants")
    saved_outputs_path = os.path.join(features_dir, "Saved_outputs")
    save_epochs_path = os.path.join(saved_outputs_path, "Epochs")
    save_psds_path = os.path.join(saved_outputs_path, "PSDs")
    save_preprocessed_data = os.path.join(saved_outputs_path, "Preprocessed_data")
    save_coregistration_QC_path = os.path.join(saved_outputs_path, "coregistration_QC")
    save_auto_reject_plot = os.path.join(saved_outputs_path, "auto_reject_plot")
    save_covariance_figures_path = os.path.join(
        saved_outputs_path, "Covariance_figures"
    )
    save_BEM_figures_path = os.path.join(saved_outputs_path, "BEM_figures")
    save_transformation_path = os.path.join(
        saved_outputs_path, "transformation_FIF_file"
    )
    configurations = os.path.join(features_dir, "Configurations")
    mri_templates = os.path.join(features_dir, "MRI_templates")
    save_grouping_effect = os.path.join(saved_outputs_path, "Grouping_effects")

    make_folder(features_dir)
    make_folder(features_log_path)
    make_folder(features_temp_path)
    make_folder(saved_outputs_path)
    make_folder(save_epochs_path)
    make_folder(save_psds_path)
    make_folder(save_coregistration_QC_path)
    make_folder(save_covariance_figures_path)
    make_folder(save_BEM_figures_path)
    make_folder(save_transformation_path)
    make_folder(configurations)
    make_folder(exluded_participants_path)
    make_folder(mri_templates)
    make_folder(save_grouping_effect)
    make_folder(save_preprocessed_data)
    make_folder(save_auto_reject_plot)

    # Normative models
    nm_dir = os.path.join(project_dir, "Normative_models")
    make_folder(nm_dir)

    return features_dir, features_log_path


def clean_nan_columns(df, nan_threshold):
    """
    Remove columns with more NaNs than `nan_threshold`,
    otherwise impute NaNs with the column median.

    Parameters:
        df (pd.DataFrame): Input dataframe
        nan_threshold (int): Max allowed NaNs per column

    Returns:
        pd.DataFrame: Cleaned dataframe
    """
    df = df.copy()

    for col in df.columns:
        nan_count = df[col].isna().sum()

        if nan_count > nan_threshold:
            # Drop column
            df.drop(columns=col, inplace=True)
        else:
            # Impute with median (only for numeric columns)
            if pd.api.types.is_numeric_dtype(df[col]):
                median_value = df[col].median()
                df[col] = df[col].fillna(median_value)

    return df


def find_other_mri_session(
    base_mri_path, missing_mri_subjects, str_mri_ending, which_session
):
    """
    Find an alternative MRI file for each subject at a given session index.

    Searches recursively under each subject's directory for files matching
    the given filename ending, then selects the file at the requested
    session index. Intended for locating a fallback MRI session (e.g. a
    second scan) for subjects whose primary MRI is missing or unusable.

    Parameters
    ----------
    base_mri_path : str or Path
        Root directory containing per-subject MRI folders.
    missing_mri_subjects : iterable of str
        Subject IDs to search for.
    str_mri_ending : str
        Filename suffix/pattern used to match MRI files (e.g. "T1w.nii.gz").
    which_session : int
        1-based index of the session to select from each subject's matched
        file list.

    Returns
    -------
    dict[str, str]
        Mapping of subject ID to the matched MRI file path. Subjects with
        fewer than `which_session` matching files are omitted.
    """

    new_paths = {}
    for subject in missing_mri_subjects:
        mri_paths = sorted(
            glob.glob(f"{base_mri_path}/{subject}/**/*{str_mri_ending}", recursive=True)
        )

        if len(mri_paths) > which_session - 1:
            new_paths.update({subject: mri_paths[which_session - 1]})

    return new_paths


def find_failed_meg_subjects(log_path):
    """
    Identify subjects whose MEG processing failed, based on log files.

    Scans the given directory for error log files (files with "err" in the
    name) and flags any subject whose log contains the string "error".

    Parameters
    ----------
    log_path : str or Path
        Directory containing per-subject log files.

    Returns
    -------
    set of str
        Unique subject IDs (parsed from the log filename, before the first
        underscore) whose logs indicate a processing error.
    """

    missing_meg_subjects = []
    with os.scandir(log_path) as entries:
        paths = [
            entry
            for entry in entries
            if entry.is_file() and "err" in entry.name.lower()
        ]
    for path in paths:
        with open(path, "r") as f:
            content = f.read()
            if "error" in content.lower():
                subject = os.path.basename(path).split(".")[0].split("_")[0]
                missing_meg_subjects.append(subject)

    return set(missing_meg_subjects)


def find_other_meg_session(
    base_meg_path, missing_meg_subjects, str_meg_ending, task_name, which_session
):
    """
    Find an alternative MEG recording for each subject at a given session index.

    Searches recursively under each subject's directory for files matching
    the given task name and filename ending, then selects the file at the
    requested session index. Intended for locating a fallback MEG session
    for subjects whose primary recording is missing or failed processing.

    Parameters
    ----------
    base_meg_path : str or Path
        Root directory containing per-subject MEG folders.
    missing_meg_subjects : iterable of str
        Subject IDs to search for.
    str_meg_ending : str
        Filename suffix/pattern used to match MEG files (e.g. "raw.fif").
    task_name : str
        Task identifier expected to appear in the filename (e.g. "rest").]
        1-based index of the session to select from each subject's matched
        file list.

    Returns
    -------
    dict[str, str]
        Mapping of subject ID to the matched MEG file path. Subjects with
        fewer than `which_session` matching files are omitted.
    """
    new_paths = {}
    for subject in missing_meg_subjects:
        rs_record_paths = sorted(
            glob.glob(
                f"{base_meg_path}/{subject}/**/*{task_name}*{str_meg_ending}",
                recursive=True,
            )
        )
        if len(rs_record_paths) > which_session - 1:
            new_paths.update({subject: rs_record_paths[which_session - 1]})
    return new_paths


def check_demographic_format(df):
    """Raise ValueError if a demographic table is not in the standard format."""

    DEMOGRAPHIC_REQUIRED_COLUMNS = ("participant_id", "age", "sex", "eyes")
    DEMOGRAPHIC_ALLOWED_SEX = ("Male", "Female")

    if "participant_id" in df.columns:
        ids = df["participant_id"]
    else:
        ids = df.index.to_series()

    for col in DEMOGRAPHIC_REQUIRED_COLUMNS:
        if col != "participant_id" and col not in df.columns:
            raise ValueError(f"The demographic file is missing the '{col}' column.")

    if not all(isinstance(v, str) for v in ids.dropna()):
        raise ValueError("All participant IDs must be strings.")

    if not pd.api.types.is_numeric_dtype(df["age"]):
        raise ValueError("The 'age' column must hold integers or floats.")

    unexpected = set(df["sex"].dropna().unique()) - set(DEMOGRAPHIC_ALLOWED_SEX)
    if unexpected:
        raise ValueError(
            f"The 'sex' column holds {sorted(unexpected)}; "
            f"only {list(DEMOGRAPHIC_ALLOWED_SEX)} are allowed."
        )


# Must match the key built in merge_datasets_with_glob:
# f"{subj}_Run{run_index + 1:02d}_{eyes}_{rn}"
_RUN_KEY = re.compile(
    r"^(?P<participant_id>.+)_Run(?P<run>\d{2,})_(?P<eyes>[A-Za-z0-9]+)_(?P<number>\d{6})$"
)


def parse_run_key(key):
    """
    Split a run name into participant ID, run number and eye condition.

    Returns ``(participant_id, run, eyes)`` for names like
    'sub-01_Run02_EC_482913', and ``(key, None, None)`` for plain subject
    IDs (used when process_all_sessions is False).
    """
    match = _RUN_KEY.match(key)
    if match is None:
        return key, None, None
    return match["participant_id"], int(match["run"]), match["eyes"]