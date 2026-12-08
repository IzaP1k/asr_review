from pathlib import Path

import config as review_config

root = Path(__file__).resolve().parents[2]

annomi_csv = root / "data" / "raw" / "AnnoMI_audio" / "AnnoMI-simple.csv"
voice_out = root / "audio_features_analysis" / "outputs"

sample_rate = 16000
silence_db = 30  # frame is silent when it is this many dB below the loudest frame
min_pause = 0.3  # seconds, shorter silences are not counted as pauses
window_sec = 3.0  # length of a window for speaker embeddings
min_window_sec = 1.5
min_pitch_sec = 0.1  # shorter signals are skipped in pitch tracking
voice_embed_model = "speechbrain/spkrec-ecapa-voxceleb"
diarization_model = "pyannote/speaker-diarization-3.1"

# arousal markers: short name -> eGeMAPS feature
min_turn_sec = review_config.min_turn_sec
arousal_columns = {
    "f0_mean": "F0semitoneFrom27.5Hz_sma3nz_amean",
    "f0_var": "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
    "loudness_mean": "loudness_sma3_amean",
    "loudness_range": "loudness_sma3_pctlrange0-2",
    "alpha_ratio": "alphaRatioV_sma3nz_amean",
    "hammarberg": "hammarbergIndexV_sma3nz_amean",
    "jitter": "jitterLocal_sma3nz_amean",
    "shimmer": "shimmerLocaldB_sma3nz_amean",
    "hnr": "HNRdBACF_sma3nz_amean",
}
# direction of each marker when arousal grows (+1 up, -1 down)
arousal_signs = {
    "f0_mean": 1,
    "f0_var": 1,
    "loudness_mean": 1,
    "loudness_range": 1,
    "words_per_min": 1,
    "silence_ratio": -1,
    "alpha_ratio": -1,
    "hammarberg": -1,
    "jitter": 1,
    "shimmer": 1,
    "hnr": -1,
}
speaker_colors = {"therapist": "#2a78d6", "client": "#eb6834"}
plot_colors = {
    "surface": "#fcfcfb",
    "text": "#0b0b0b",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "low": "#2a78d6",
    "middle": "#f0efec",
    "high": "#e34948",
}

# session feature pipeline (ASR segments + wav in, voice features and HTML report out)
merge_gap_sec = 3.0  # a longer pause of one speaker starts a new fragment
merge_max_sec = 30.0  # longest glued fragment
speaker_palette = ["#2a78d6", "#eb6834", "#2e9e6b", "#8a5fd0", "#c9a227", "#d0467f"]
gap_labels = {"switch": "zmiana mówcy", "same_speaker": "pauza jednego mówcy"}
rate_window = 3  # fragments in the moving average of the speech rate

# emotion model: Odyssey 2024 baseline (WavLM-large, MIT, trained on MSP-Podcast), values on a 0-1 scale
emotion_model = "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"
emotion_revision = "00d0e12ba9bf957f5aeea36e8663c8c61cb50ac9"  # pinned version of the model files
emotion_order = ["arousal", "dominance", "valence"]  # order of the model outputs
emotion_epsilon = 1e-6  # keeps the normalization of the signal away from a division by zero
frame_shift_sec = 0.02  # WavLM: one feature frame per 20 ms
emotion_labels = {"arousal": "pobudzenie", "valence": "walencja", "dominance": "dominacja"}
emotion_neutral = 0.5  # reference line on the charts

# ways of getting enough audio for voice features from short segments (see the notebook, part 2)
min_piece_sec = 0.5  # a clean part of a segment shorter than this is not used
short_merge_gap_sec = 1.5  # shorter variant of merge_gap_sec
short_merge_max_sec = 6.0  # shorter variant of merge_max_sec
test_piece_sec = 1.0  # length of the piece cut from a long segment in the reconstruction test
test_min_clean_sec = 4.0  # only segments with a clean part this long are used in the reconstruction test
check_lengths_sec = (0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0)  # piece lengths tried when checking what the extractors accept

# feature checks on whole meetings (see the notebook features_pipeline_steps)
random_state = 42
checks_out = root / "data" / "processed" / "feature_checks"  # cached tables of the checks
recompute = False  # True ignores the cached tables
meetings = ("IS1009a", "EN2002d")  # meetings with a reference (csv and rttm)
full_overlap_share = 0.95  # a segment covered by other speakers this much is fully overlapped
length_bins_sec = (0.0, 0.5, 1.0, 2.0, 1000.0)  # edges of the segment length groups
length_grid_sec = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0)  # piece lengths tried when looking for the minimal length
long_piece_sec = 10.0  # clean part this long is used to cut test pieces
fallback_long_piece_sec = 5.0  # used when too few clean parts are as long as long_piece_sec
min_long_pieces = 10  # fewer long parts than this switch to fallback_long_piece_sec
max_pieces_per_meeting = 60  # random long parts taken from one meeting
window_repeats = 4  # random pieces of one length cut from one long part
max_empty_pct = 5.0  # a marker with more empty values than this is not available at that length
max_marker_error = 0.5  # largest median error (in standard deviations of the marker) that is accepted
contamination_share = 0.5  # share of the test piece replaced by another speaker or silence
method_test_lengths_sec = (0.5, 1.0, 1.5)  # short pieces used to compare the methods
coverage_sec = 300.0  # methods are run on segments from the first seconds of a meeting only
splice_window_sec = 0.1  # audio on each side of a joint used to measure the jump in level and brightness
natural_pairs = 300  # pairs of neighbouring windows in continuous audio used as the natural jump

# features per transcription segment (see the notebook full_pipeline)
tiny_piece_sec = 0.1  # a part of a segment shorter than this is dropped
max_piece_shift = 0.5  # parts of one segment that differ by more than this (in standard deviations of the marker) give no value
features_out = root / "data" / "processed" / "segment_features"  # tables saved by the full pipeline

# stability of the features on short pieces and ways of filling them (see the notebook feature_stability)
stability_lengths_sec = (0.5, 1.0, 2.0, 3.0, 5.0)  # piece lengths tested
stability_features = [  # features of the stability test: openSMILE markers and the Odyssey model outputs
    "f0_mean",
    "f0_var",
    "loudness_mean",
    "loudness_range",
    "alpha_ratio",
    "hammarberg",
    "jitter",
    "shimmer",
    "hnr",
    "arousal",
    "dominance",
    "valence",
]
use_emotion = True  # False skips the Odyssey model in the stability test (it is slow)
window_zone_sec = 8.0  # test pieces are cut from the first seconds of a long part
window_margin_sec = 0.5  # gap between the test pieces and the part that gives the truth
truth_min_sec = 4.0  # the truth part (after the gap) is at least this long
bootstrap_n = 500  # resamples of the long parts used for the intervals
max_relative_error = 0.5  # largest median error (in standard deviations of the feature) that is accepted
speaker_min_pieces = 3  # a speaker with fewer long parts is left out of the comparison of speakers
review_min_voters = 5  # a word counts for the "majority" examples only when at least this many models took part
review_majority_share = 0.5  # share of the models that must agree on the same other word
report_models = ["canary_v2", "parakeet_tdt_v3", "qwen3_asr", "whisper_large_v2", "whisper_large_v3", "whisper_large_v3_turbo"]
min_icc = 0.5  # smallest share of the variance that comes from differences between long parts
fill_methods = ("raw_short", "pad_silence", "duplicate", "neighbors", "minimal_window")  # ways of filling a short piece up to min_turn_sec
piece_to_window_ratio = 1.5  # a long part must be this many times longer than the tested piece
kendall_min = 0.6  # smallest rank correlation with the whole long part that is accepted
outlier_sd = 3.0  # a piece differs from the whole part by more than this (in standard deviations of the marker) = outlier
max_outlier_pct = 10.0  # largest share of outliers that is accepted
min_tau_pairs = 5  # fewer pairs than this give no rank correlation
stability_run = "B__whisper_large_v3_turbo"  # saved model_compare run (variant B, default settings) used for the LocGov recordings
stability_sources = {  # name -> kind and language of the recording
    "IS1009a": {"kind": "ami", "language": "en"},
    "EN2002d": {"kind": "ami", "language": "en"},
    "45856": {"kind": "locgov", "language": "pl"},
    "45843": {"kind": "locgov", "language": "pl"},
    "45855": {"kind": "locgov", "language": "pl"},
}

# fragment pipeline with filling by neighbours (see the notebook fragment_pipeline)
pipeline_source = "45856"  # recording from stability_sources used in the notebook
min_speech_sec = 1.0  # a fragment with less speech gets no voice features
full_speech_sec = 3.0  # a fragment with less speech is filled with audio of the speaker's neighbouring fragments
far_neighbor_sec = 60.0  # a neighbour further away than this gets the far_neighbor flag
hallu_min_sec = 0.05  # a segment shorter than this is a hallucination
hallu_repeats = 3  # the same text this many times in a row is a hallucination
hallu_max_words_per_sec = 7.0  # faster speech is a hallucination
fragment_pipeline_out = root / "data" / "processed" / "fragment_pipeline"  # tables saved by the notebook
