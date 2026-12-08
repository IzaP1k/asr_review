from pathlib import Path

import config as review_config

root = Path(__file__).resolve().parents[1]
kemocon = root / "data" / "raw" / "kemocon"

metadata = kemocon / "metadata"
quality = kemocon / "data_quality_tables"
audio = kemocon / "debate_audios"
e4 = kemocon / "e4_data"
neuro = kemocon / "neurosky_polar_data"
annotations = kemocon / "emotion_annotations"

figures = root / "figures"
processed = root / "data" / "processed"

bigos = root / "data" / "raw" / "bigos" / "data"
bigos_systems = [
    "whisper_cloud",
    "whisper_large",
    "whisper_medium",
    "whisper_small",
    "whisper_base",
    "whisper_tiny",
    "google_default",
    "azure_default",
]
# speech type of each BIGOS subset
bigos_types = {
    "clarin-pjatk-mobile-15": "read, phone",
    "clarin-pjatk-studio-15": "read, studio",
    "fair-mls-20": "read, audiobooks",
    "mailabs-19": "read, audiobooks",
    "mozilla-common-voice-19": "read, crowdsourced",
    "pwr-azon-read-20": "read, sentences",
    "pwr-azon-spont-20": "spontaneous, long",
    "pwr-maleset-unk": "read, sentences",
    "pwr-shortwords-unk": "read, sentences",
    "pwr-viu-unk": "voice commands",
}

ner_model = "Babelscape/wikineural-multilingual-ner"
embed_model = "paraphrase-multilingual-MiniLM-L12-v2"

# recommended E4 device per participant (K-EmoCon docs); IBI of P29 and P31 differs
e4_device = {29: "A013E1", 30: "A01A3A", 31: "A013E1", 32: "A01A3A"}
e4_device_ibi = {29: "A013E1", 30: "A01A3A", 31: "A01525", 32: "A01A3A"}

# systems used to judge a recording (reference quality and difficulty)
bigos_judges = ["whisper_cloud", "whisper_large", "whisper_medium", "google_default", "azure_default"]
bad_ref_wer = 0.5  # judges differ from ref at least this much ...
judges_agree_wer = 0.3  # ... while differing from each other at most this much
easy_max_wer = 0.05
hard_min_wer = 0.25
min_length_ratio = 0.4  # ref has far fewer words than the judges wrote
max_length_ratio = 2.5  # ref has far more words than the judges wrote

diabiz = root / "data" / "raw" / "diabiz-sample"

ami = root / "data" / "raw" / "ami_ihm" / "data"

# short reactions and fillers in AMI transcripts (upper case)
ami_backchannels = ["UH", "UM", "MM", "HMM", "MM-HMM", "YEAH", "OKAY", "RIGHT", "YEP", "MHM"]
ami_silence_db = -50  # 1 s window quieter than this counts as silence

ami_test = processed / "ami_test"

# system test: pyannote diarization + Whisper on the selected AMI meetings
system_test = processed / "system_test"
device = "cuda"
diar_model = "pyannote/speaker-diarization-community-1"
diar_revision = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"  # version of the model files, saved with each analysis
diar_collar = 0.25  # seconds, forgiveness around reference boundaries in DER and JER
# "call" goes to the pipeline call, "pipeline" sets parameters before the call;
# "oracle" means the true number of speakers taken from the reference
diar_settings = {
    "default": {},
    "oracle_speakers": {"call": {"num_speakers": "oracle"}},
    "range_2_6": {"call": {"min_speakers": 2, "max_speakers": 6}},
    "threshold_0.5": {"pipeline": {"clustering.threshold": 0.5}},
    "threshold_0.7": {"pipeline": {"clustering.threshold": 0.7}},
    "oracle_threshold_0.5": {"call": {"num_speakers": "oracle"}, "pipeline": {"clustering.threshold": 0.5}},
}

whisper_models = ["openai/whisper-large", "openai/whisper-large-v2", "openai/whisper-large-v3"]
# AMI is English, so the language is set to English; "language": None lets Whisper detect it
whisper_settings = {
    "greedy": {"language": "en", "temperature": 0.0},
    "auto_language": {"language": None, "temperature": 0.0},
    "beam5": {"language": "en", "num_beams": 5},
    "fallback": {
        "language": "en",
        "temperature": (0.0, 0.2, 0.4, 0.6),
        "logprob_threshold": -1.0,
        "no_speech_threshold": 0.6,
        "compression_ratio_threshold": 1.35,
    },
}
normalizer_model = "openai/whisper-large-v3"  # its tokenizer has the English text normalizer
test_minutes = 5  # use only the first minutes of every meeting in the system test (None = whole meeting)

# session pipeline (wav in, diarization + words out); best setup from ASR_system_test.ipynb
sessions_in = processed / "ami_clip" / "IS1009a_5min.wav"  # first 5 minutes of one AMI meeting
sessions_out = processed / "sessions"
sessions_c_out = processed / "sessions_c_diarization"  # segments from the diarization-based input (option C) and the turns, read by the features notebook
session_whisper = "openai/whisper-large-v3-turbo"
session_whisper_revision = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"  # version of the model files, saved with each analysis
session_whisper_params = {"temperature": 0.0, "num_beams": 1}  # the language is given when running the pipeline
segment_gap_sec = 1.0  # a longer pause inside one speaker starts a new segment
overlap_min_sec = 0.1  # overlap with another speaker shorter than this is ignored
repeat_tolerance_sec = 0.04  # the same word of one speaker with times this close is kept once
vad_pad_sec = 0.3  # speech regions are widened by this much on both sides before transcription
vad_merge_gap_sec = 1.0  # speech regions closer than this are joined
vad_min_sec = 0.2  # speech regions shorter than this are dropped
long_word_sec = 2.0  # a word longer than this is counted as stretched (when comparing inputs)
speech_gap_sec = 0.5  # words closer than this form one stretch of speech
unique_min_sec = 0.5  # a stretch of speech found by one method only is listed when it is at least this long
event_gap_sec = 0.5  # overlaps of the methods closer than this are one event
clip_min_sec = 2.0  # shortest audio clip played for an overlap
clip_context_sec = 0.5  # audio added before and after an overlap
edge_tol_sec = 0.15  # segment edges of the methods closer than this are one edge in the common table
noise_window_sec = 10.0  # length of a window in which the noise level of the recording is measured
noise_low_pct = 10  # percentile of the frame loudness taken as the noise floor
speech_high_pct = 90  # percentile of the frame loudness taken as the speech level
normal_sec_per_letter = 0.1  # typical time of one letter of a spoken word
slow_sec_per_letter = 0.4  # a word slower than this (and at least slow_min_sec long) is a slow word
slow_min_sec = 1.0  # shorter words are never listed as slow
zero_cluster_min = 3  # this many words of zero length in a row are one problem
problems_shown = 2  # how many of the heaviest problems of every type get an audio player
reference_csv = ami_test / "IS1009a.csv"  # reference transcript of the recording in the pipeline notebooks
reference_window_sec = 30.0  # length of a window for WER and DER against the reference
comparison_out = processed / "asr_input_comparison.csv"  # transcripts of the three methods, one row per common interval

locgov = root / "data" / "raw" / "locgovpl-sample"
locgov_audio = root / "data" / "processed" / "locgov_audio"
locgov_transcripts = root / "data" / "processed" / "locgov_transcripts"  # one JSON per session: diarization + transcription
locgov_download_limit = 10  # how many sessions to download (30 = all)
locgov_user_agent = "Mozilla/5.0"
locgov_delay_min = 10  # seconds of pause between sessions
locgov_delay_max = 25
locgov_sample_rate = 16000
locgov_window = 1.0  # seconds, one energy value per window
locgov_speech_margin_db = 2  # window is speech if louder than the noise floor by this much
locgov_noise_percentile = 10  # quietest windows describe the noise floor
locgov_top_moments = 5
locgov_overlap_examples = 5  # how many overlaps to play
locgov_overlap_context = 2  # seconds of audio before and after an overlap
locgov_tolerance = 1.0  # speech threshold = mean speech dB minus this many std
locgov_min_fragment = 2  # seconds, shortest unreferenced speech fragment
locgov_fragment_examples = 5  # how many unreferenced fragments to play
locgov_timeout = 60  # seconds to wait for the server
locgov_retries = 10  # repeats of a failed fragment
locgov_word_examples = 5  # how many single-word utterances to pick
locgov_max_word_seconds = 3  # single word is "short" if not longer than this
locgov_word_window = 0.25  # seconds, finer energy window for short words
locgov_word_context = 10  # seconds shown around a word on the plot
locgov_max_word_letters = 9  # single word is "short" if it has at most this many letters
locgov_fragments = root / "data" / "processed" / "locgov_fragments"  # 3-minute fragments cut from a recording
locgov_fragment_seconds = 180
locgov_fragment_step = 10  # seconds between candidate fragment starts
locgov_min_speech_pct = 80  # fragment "with speech" needs at least this % of reference speech
locgov_edge_seconds = 20  # speech needed at the start and at the end of the pause fragment
locgov_min_pause = 10  # seconds, shortest pause inside the pause fragment
locgov_min_speakers = 2  # fragment needs at least this many reference speakers
locgov_min_fragment_seconds = 150  # fragments are cut at utterance blocks, so they can be shorter than 180 s
locgov_test = root / "data" / "processed" / "locgov_test"  # short random clips for a quick pipeline check
locgov_test_seconds = 90

# model comparison on the LocGov fragments (notebooks/deep_exp/model_compare.ipynb)
model_compare_out = processed / "model_compare"
asr_language = "pl"
asr_python = review_config.model_python
asr_chunk_sec = 30  # NeMo and Qwen get speech pieces at most this long
wav2vec2_pl = "jonatasgrosman/wav2vec2-large-xlsr-53-polish"  # word times for the Qwen text
qwen_language = "Polish"
consensus_share = 0.5  # at least this share of the models must agree to correct the reference
consensus_sets = {  # default runs of these variants vote, models from "skip" do not
    "A": {"variants": ["A"], "skip": []},
    "B": {"variants": ["B"], "skip": []},
    "all": {"variants": ["A", "B"], "skip": ["qwen3_asr"]},
}
consensus_names = {
    "none": "oryginał",
    "A": "konsensus A",
    "B": "konsensus B",
    "all": "konsensus A+B bez Qwena",
}
error_window_sec = 10  # window of the error heatmap
edge_word_count = 2  # first and last words of an utterance count as its edges
top_words = 15
odd_chars = r"[^a-ząćęłńóśźż0-9\s.,;:!?…\-–—\"'„”()%]"
plot_dpi = 300

whisper_names = {
    "whisper_large_v2": "Systran/faster-whisper-large-v2",
    "whisper_large_v3": "Systran/faster-whisper-large-v3",
    "whisper_large_v3_turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}
# one parameter changed at a time from the faster-whisper defaults (large-v3 only)
whisper_changes = {
    "vad_on": {"vad_filter": True},
    "vad_silence_500": {"vad_filter": True, "vad_parameters": {"min_silence_duration_ms": 500}},
    "vad_silence_4000": {"vad_filter": True, "vad_parameters": {"min_silence_duration_ms": 4000}},
    "previous_text_off": {"condition_on_previous_text": False},
    "beam_1": {"beam_size": 1},
    "beam_10": {"beam_size": 10},
    "no_speech_0.4": {"no_speech_threshold": 0.4},
    "no_speech_0.8": {"no_speech_threshold": 0.8},
    "log_prob_-0.5": {"log_prob_threshold": -0.5},
    "log_prob_-1.5": {"log_prob_threshold": -1.5},
    "compression_2.0": {"compression_ratio_threshold": 2.0},
    "compression_2.8": {"compression_ratio_threshold": 2.8},
}
qwen_tokens = [256, 1024, 4096]
qwen_default_tokens = 1024
# bf16 = load the weights in bfloat16 (Canary does not fit in 8 GB in float32; Parakeet TDT decoding needs float32)
nemo_models = {
    "parakeet_tdt_v3": {"model": "nvidia/parakeet-tdt-0.6b-v3", "params": {}, "bf16": False},
    "canary_v2": {"model": "nvidia/canary-1b-v2", "params": {"source_lang": "pl", "target_lang": "pl"}, "bf16": True},
}
min_piece_sec = 0.2  # shorter audio pieces (tiny diarization turns) are not transcribed
model_compare_figures = figures / "model_compare"
# categorical slots of the validated reference palette, fixed order (one per model)
model_colors = {
    "whisper_large_v2": "#2a78d6",
    "whisper_large_v3": "#eb6834",
    "whisper_large_v3_turbo": "#1baf7a",
    "parakeet_tdt_v3": "#eda100",
    "canary_v2": "#e87ba4",
    "qwen3_asr": "#008300",
}
variant_colors = {"A": "#2a78d6", "B": "#eb6834"}
variant_names = {"A": "A: diaryzacja → ASR", "B": "B: ASR → mówcy"}
locgov_recordings = ["45856", "45843", "45855"]  # whole recordings used in model_compare and feature_stability
kind_names = {name: name for name in locgov_recordings}  # recording id is the "kind" of a whole recording
reference_color = "#52514e"
sequential_cmap = "Blues"
diverging_cmap = "RdBu_r"
asr_env_python = "3.12"
asr_env_torch = ["torch==2.8.0", "torchaudio==2.8.0"]
asr_env_index = "https://download.pytorch.org/whl/cu128"

# readable analysis of the model comparison
short_word_letters = 3  # a word with at most this many letters is short
shift_sec = 0.5  # an utterance whose start or end moves more than this is shifted
grid_sec = 0.1  # time step of the speech / silence comparison
min_region_sec = 0.5  # shorter disagreements about speech or silence are ignored
examples_shown = 6  # examples with audio in every section
clip_context_sec = 0.5  # audio played before and after an example
top_errors = 12
loudness_names = ["cicha mowa", "średnia głośność", "głośna mowa"]
condition_names = {
    "quiet": "cicha mowa",
    "loud": "głośna mowa",
    "edge": "brzeg wypowiedzi",
    "inner": "środek wypowiedzi",
    "short": "krótkie słowo",
    "long": "dłuższe słowo",
}
aspect_names = {
    "wer": "WER",
    "cpwer": "cpWER",
    "der": "DER",
    "wder": "WDER",
    "words": "liczba słów",
    "short_deletion": "zgubione krótkie słowa",
    "speech_in_silence_sec": "mowa w ciszy ref. [s]",
    "missed_speech_sec": "pominięta mowa [s]",
    "time_s": "czas [s]",
}
diagnosis_names = {
    "wer": "WER",
    "wer_consensus": "WER po korekcie",
    "cpwer_consensus": "cpWER po korekcie",
    "der": "DER",
    "wder_consensus": "WDER",
    "time_s": "czas [s]",
    "vram_peak_mb": "VRAM [MB]",
    "good_utterances": "wypowiedzi bez błędów i przesunięć",
    "shifted_utterances": "wypowiedzi przesunięte",
    "own_errors": "błędy tylko tego modelu",
    "speech_in_silence_sec": "mowa w ciszy [s]",
    "weakest": "najsłabiej w",
}
# word categories of the hyperparameter diagnosis (what a parameter breaks or fixes)
change_categories = {
    "start": "początek wypowiedzi",
    "middle": "środek wypowiedzi",
    "end": "koniec wypowiedzi",
    "short": "krótkie słowa",
    "long": "dłuższe słowa",
    "quiet": "cicha mowa",
    "loud": "głośna mowa",
    "inserted_silence": "dodane słowa w ciszy",
    "inserted_speech": "dodane słowa w mowie",
}
parameter_examples_shown = 2  # examples with audio for every parameter change
# the main metrics of the hyperparameter comparison, and the change that counts as noise (rates as fractions, time in seconds)
main_aspects = ["wer", "cpwer", "der", "time_s"]
aspect_noise = {"wer": 0.005, "cpwer": 0.005, "der": 0.005, "wder": 0.005, "time_s": 4.0}
rate_aspects = ["wer", "cpwer", "der", "wder"]
# parameter changes grouped by what they control (the order is the order in the tables and plots)
change_groups = {
    "dekodowanie": ["beam_1", "beam_10"],
    "segmentacja": ["vad_on", "vad_silence_500", "vad_silence_4000", "previous_text_off"],
    "filtry halucynacji": ["no_speech_0.4", "no_speech_0.8", "log_prob_-0.5", "log_prob_-1.5", "compression_2.0", "compression_2.8"],
    "limit długości": ["tokens_256", "tokens_4096"],
}
kind_colors = dict(zip(locgov_recordings, ["#2a78d6", "#eb6834", "#6b6a64"]))
verdict_colors = {"lepiej": "#cde2fb", "gorzej": "#f8d3c2", "bez wpływu": "#eeeeea"}
verdict_names = {
    "group": "grupa",
    "change": "zmiana",
    "variant": "wariant",
    "wer": "Δ WER [pp]",
    "cpwer": "Δ cpWER [pp]",
    "der": "Δ DER [pp]",
    "time_s": "Δ czas [s]",
    "broken": "zepsute słowa",
    "fixed": "naprawione słowa",
    "verdict": "werdykt",
    "unstable": "niespójne między nagraniami",
}
baseline_model = "whisper_large_v3"  # the default run the recommendation is compared with
recommended_shown = 3  # best runs per variant in the recommendation
recommendation_names = {
    "variant": "wariant",
    "run": "ustawienie",
    "cpwer_consensus": "cpWER",
    "wer_consensus": "WER",
    "der": "DER",
    "wder_consensus": "WDER",
    "time_s": "czas [s]",
    "gain": "Δ cpWER vs punkt odniesienia [pp]",
    "role": "uwagi",
}

# Polish forms of small numbers; normalize() replaces each form with its digit
number_forms = {
    "0": ["zero", "zera", "zeru", "zerem", "zerowy", "zerowego", "zerowa", "zerowe"],
    "1": ["jeden", "jedna", "jedno", "jednego", "jednej", "jednemu", "jedną", "jednym", "jedni", "pierwszy", "pierwszego", "pierwszemu", "pierwszym", "pierwsza", "pierwszej", "pierwszą", "pierwsze", "pierwszych"],
    "2": ["dwa", "dwie", "dwóch", "dwu", "dwóm", "dwoma", "dwiema", "drugi", "drugiego", "drugiemu", "drugim", "druga", "drugiej", "drugą", "drugie", "drugich"],
    "3": ["trzy", "trzech", "trzem", "trzema", "trzymi", "trzeci", "trzeciego", "trzeciemu", "trzecim", "trzecia", "trzeciej", "trzecią", "trzecie", "trzecich"],
    "4": ["cztery", "czterech", "czterem", "czterema", "czwarty", "czwartego", "czwartemu", "czwartym", "czwarta", "czwartej", "czwartą", "czwarte", "czwartych"],
    "5": ["pięć", "pięciu", "pięcioma", "piąty", "piątego", "piątemu", "piątym", "piąta", "piątej", "piątą", "piąte", "piątych"],
    "6": ["sześć", "sześciu", "sześcioma", "szósty", "szóstego", "szóstemu", "szóstym", "szósta", "szóstej", "szóstą", "szóste", "szóstych"],
    "7": ["siedem", "siedmiu", "siedmioma", "siódmy", "siódmego", "siódmemu", "siódmym", "siódma", "siódmej", "siódmą", "siódme", "siódmych"],
    "8": ["osiem", "ośmiu", "ośmioma", "ósmy", "ósmego", "ósmemu", "ósmym", "ósma", "ósmej", "ósmą", "ósme", "ósmych"],
    "9": ["dziewięć", "dziewięciu", "dziewięcioma", "dziewiąty", "dziewiątego", "dziewiątemu", "dziewiątym", "dziewiąta", "dziewiątej", "dziewiątą", "dziewiąte", "dziewiątych"],
    "10": ["dziesięć", "dziesięciu", "dziesięcioma", "dziesiąty", "dziesiątego", "dziesiątemu", "dziesiątym", "dziesiąta", "dziesiątej", "dziesiątą", "dziesiąte", "dziesiątych"],
}

# simple ASR pipeline class (src/asr_pipeline.py, notebooks/deep_exp/feature_compare.ipynb)
asr_out = review_config.runs_out
asr_default_order = "firstDIAR"
asr_default_model = "whisper_large_v3_turbo"
asr_default_speakers = None  # None = the number of speakers is found automatically
# order of the steps: firstDIAR = diarization, then ASR on the turns (variant A); firstASR = ASR on the whole file, then speakers (variant B)
asr_orders = {"firstDIAR": "A", "firstASR": "B"}

# emotion models (src/emotion_models.py, notebooks/deep_exp/emotion_compare.ipynb)
emotion_window_sec = 5  # length of one window
emotion_sample_rate = 16000  # all the models need 16 kHz
emotion_models = {
    "audeering": {"repo": "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", "kind": "wav2vec", "revision": "6eba34a2485ea31cb03600241787c3a5edab8626"},
    "nikhil_vad": {"repo": "Nikhil0097/wavlm-large-emotion-vad", "kind": "wavlm_head", "revision": "88e731a9f04911ee37885a9da7c1a31182e60ea2"},
    "rosalied_gemep": {"repo": "rosalied/ser-w2v2-finetuned", "kind": "wav2vec", "revision": "2fa79c9e5854921b764d55afab668805bac362b4", "subfolder": "model"},
    "ianua_multi": {"repo": "ianua/SER-Odyssey-Baseline-WavLM-Multi-Attributes", "kind": "odyssey", "revision": "e78d2ea10026235a4a836a1e3d2f89f1c2246518"},
    "odyssey_multi": {"repo": "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes", "kind": "odyssey", "revision": "00d0e12ba9bf957f5aeea36e8663c8c61cb50ac9"},
}
nikhil_max_sec = 8  # the Nikhil model reads only the first 8 s of a signal
random_state = 42
compared_models = ["audeering", "nikhil_vad", "rosalied_gemep", "ianua_multi"]  # odyssey_multi gives the same values as ianua_multi

# plots of the emotion comparison (src/emotion_plots.py)
emotion_segment_figures = figures / "emotion_compare" / "segments"
emotion_model_colors = {"audeering": "#257de0", "nikhil_vad": "#f47230", "rosalied_gemep": "#00b894", "ianua_multi": "#6a4ce2"}
