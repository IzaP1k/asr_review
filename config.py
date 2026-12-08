import os
from pathlib import Path

root = Path(__file__).resolve().parent
# audio files and model environments; set AUDIO_ROOT when they are somewhere else than ../audio_thelpy
thelpy = Path(os.getenv("AUDIO_ROOT", root.parent / "audio_thelpy"))
env_file = root / ".env" if (root / ".env").exists() else thelpy / ".env"  # HF_TOKEN for pyannote

runs_out = root / "data" / "runs"  # ASR + diarization results per clip
review_out = root / "data" / "review"  # flags, chat.json and the review page per clip
figures = root / "figures"
template = root / "page" / "template.html"
index_template = root / "page" / "index.html"

# clips: a part of an original file, never copied (the page plays the original file)
run_sources = ["kemocon", "ami"]  # which of the sources below to process
clip_sec = None  # None = whole recording; a number = only this many seconds from "start" of the source
# long recordings are processed and annotated in parts of this many seconds (only when clip_sec is None)
split_sec = {"locgov": 600, "dialoteka": 600}
sources = {
    "kemocon": {"wav": thelpy / "data/raw/kemocon/debate_audios/p1.p2.wav", "start": 60, "language": "en"},
    "ami": {"wav": thelpy / "data/processed/ami_test/IS1009a.wav", "start": 60, "language": "en"},
    "locgov": {"wav": thelpy / "data/processed/locgov_audio/45851.wav", "start": 600, "language": "pl"},
    "dialoteka": {"wav": thelpy / "data/raw/dialoteka/film_bez_18s.wav", "start": 300, "language": "pl"},
}

# base run (the same settings as notebooks/deep_exp/full_results.ipynb in audio_thelpy)
order = "firstDIAR"
base_model = "whisper_large_v3_turbo"
speakers = None
params = None

# models compared with the base model on the same pieces
compare_models = {
    "whisper_large_v3": {"engine": "whisper", "model": "Systran/faster-whisper-large-v3"},
    "parakeet_tdt_v3": {"engine": "nemo", "model": "nvidia/parakeet-tdt-0.6b-v3"},
}
model_python = {
    "whisper": thelpy / ".venv-whisper" / "bin" / "python",
    "nemo": thelpy / ".venv-nemo" / "bin" / "python",
}

# tempo and word times
rate_low_pct = 5  # segment slower than this percentile of its speaker is flagged
rate_high_pct = 95
rate_min_segments = 10  # speakers with fewer segments get no tempo flags (percentiles need data)
word_min_sec = 0.01  # shorter word = zero length
word_max_sec = 2.0

# repetitions
ngram_sizes = (1, 2, 3)
min_repeats = 3  # the same n-gram this many times in a row is flagged
compression_max = 2.4  # Whisper's own limit of the gzip compression ratio

# junk words
vowels = "aeiouyąęó"
max_consonants = 4
no_vowel_min_letters = 3  # shorter words without a vowel are fine (Polish "w", "z")
max_same_letter = 3
zipf_min = 0.0  # word frequency (wordfreq) not above this in every language = unknown word
trigram_vocab_size = 50000  # most frequent words per language (wordfreq) used to train the character trigram model
trigram_min_logprob = -6.0  # mean log probability of the trigrams of a word below this = junk
wordfreq_languages = ("pl", "en")

# model confidence and disagreement
conf_low = 0.4  # word with lower Whisper probability is uncertain
segment_conf_low = 0.6  # segment with lower mean probability is flagged
wer_high = 0.5  # word error rate between two models above this is flagged

# proposal of removing repeated words in overlapped speech
repeat_min_overlap_sec = 0.2  # only two segments spoken at the same time for at least this long are compared
repeat_short_sec = 0.5  # a segment shorter than this is also compared when ...
repeat_short_share = 0.8  # ... this share of it is covered by the other segment
repeat_window_sec = 1.0  # the same word starting this close in time is a repetition

# echo: the same word of two speakers starting this close is one sound written twice
echo_start_sec = 0.1
echo_gap_sec = 0.5  # echoes of the same speakers this close form one fragment

# audio
frame_sec = 0.05
loud_k = 3.0  # frame louder than median + loud_k * MAD (dB) is a loud moment
clip_level = 0.99  # sample level counted as clipping
energy_margin_db = 6.0  # frame is speech if louder than the noise floor by this much
noise_pct = 10  # quietest frames describe the noise floor
event_labels = ["Laughter", "Crying, sobbing", "Cough", "Shout", "Screaming", "Sigh"]
event_min_score = 0.3
event_window_sec = 1.0
event_batch = 32  # windows on the GPU at once
ast_model = "MIT/ast-finetuned-audioset-10-10-0.4593"

# speakers
speaker_models = "pyannote/speaker-diarization-community-1"  # its segmentation and embedding models are used alone
osd_min_on = 0.1  # shortest overlap found by the OSD model
osd_threshold = 0.5  # speaker activity above this counts as active
short_turn_sec = 0.5
sentence_end = (".", "?", "!", "…")
embedding_min_sec = 1.0  # shorter segments get no embedding
embedding_max_distance = 0.5  # cosine distance to the speaker centroid above this is flagged
f0_jump_semitones = 4.0  # segment F0 this far from the speaker median is flagged

# voice features
min_turn_sec = 3.0  # feature_stability: at 3 s every feature has a value
outlier_k = 3.0  # |value - speaker median| / MAD above this = outlier

proposal_labels = {"good": "dobra", "bad": "zła"}

# flags that are no longer shown (nothing to hear without text); old verdicts stay in the files, uncounted
removed_kinds = ["short_turn"]

# voice features are shown on the page for information only: they are not judged
info_kinds = ["feature", "f0_jump"]
voice_names = {
    "f0_mean": "wysokość głosu",
    "f0_var": "zmienność wysokości głosu",
    "loudness_mean": "głośność",
    "loudness_range": "zakres głośności",
    "words_per_min": "tempo (słowa na minutę)",
    "silence_ratio": "udział ciszy",
    "alpha_ratio": "alpha ratio (energia niskich i wysokich częstotliwości)",
    "hammarberg": "indeks Hammarberga (rozkład energii w widmie)",
    "jitter": "jitter (drżenie wysokości)",
    "shimmer": "shimmer (drżenie głośności)",
    "hnr": "HNR (czystość głosu)",
}

# review server: people log in with a name, their ratings, flag verdicts and own flags are saved per clip
annotations_out = root / "data" / "annotations"
# REVIEW_HOST=0.0.0.0 lets other computers in the network open the pages (there is no password)
server_host = os.getenv("REVIEW_HOST", "127.0.0.1")
server_port = int(os.getenv("REVIEW_PORT", "8765"))
rating_labels = {"ok": "OK", "text": "błąd tekstu", "speaker": "zły mówca", "other": "inne"}
verdict_labels = {"confirmed": "trafna", "rejected": "fałszywa"}
# rating a segment OK marks its not yet judged flags of these kinds (text and speaker) as false
ok_rejects = ["tempo", "word_time", "repetition", "junk", "confidence", "disagreement", "text_in_silence", "speaker"]
manual_kinds = {
    "wrong_text": "zły tekst",
    "wrong_speaker": "zły mówca",
    "missed_speech": "pominięta mowa",
    "hallucination": "halucynacja",
    "bad_split": "zły podział segmentu",
    "missed_overlap": "pominięty overlap",
    "sound_event": "zdarzenie (kaszel, śmiech...)",
    "other": "inne",
}

# explanations of the labels, shown on the page (the same texts are described in README.md)
verdict_help = {
    "confirmed": "w tym miejscu naprawdę jest problem, który opisuje flaga",
    "rejected": "fałszywy alarm: wszystko w porządku",
}
rating_help = {
    "ok": "tekst i mówca są poprawne; nieocenione flagi tekstu i mówcy w segmencie stają się fałszywe",
    "text": "tekst jest błędny: złe, brakujące lub dodane słowa",
    "speaker": "wypowiedź przypisana do niewłaściwej osoby",
    "other": "inny problem (opisz w notatce)",
}
manual_help = {
    "wrong_text": "słowa zapisane inaczej, niż padły",
    "wrong_speaker": "wypowiedź przypisana do niewłaściwej osoby",
    "missed_speech": "ktoś mówi, a w transkrypcji tego nie ma",
    "hallucination": "w transkrypcji jest tekst, którego nikt nie powiedział",
    "bad_split": "segment ucięty w złym miejscu albo łączy rzeczy, które powinny być osobno",
    "missed_overlap": "kilka osób mówi naraz, a nie jest to zaznaczone",
    "sound_event": "kaszel, śmiech, westchnienie itp.",
    "other": "inny problem (opisz w notatce)",
}
flag_help = {
    "tempo": f"tempo mowy (znaki na sekundę) poniżej {rate_low_pct}. lub powyżej {rate_high_pct}. percentyla tego mówcy",
    "word_time": f"słowo krótsze niż {word_min_sec} s albo dłuższe niż {word_max_sec} s",
    "repetition": f"to samo co najmniej {min_repeats} razy z rzędu lub compression ratio powyżej {compression_max}",
    "junk": "słowo wygląda na zlepek liter: nie ma go w słowniku, ma nietypowe litery obok siebie lub brak samogłosek",
    "confidence": f"Whisper był niepewny: średnie prawdopodobieństwo słów poniżej {segment_conf_low}",
    "disagreement": f"modele dały różne teksty: WER którejś pary powyżej {wer_high} (także gdy jeden nic nie zapisał)",
    "text_in_silence": "są słowa tam, gdzie detektor mowy (Silero VAD) jej nie słyszy; możliwa halucynacja",
    "loud": "fragment wyraźnie głośniejszy niż reszta nagrania",
    "event": "model wykrył dźwięk (Laughter śmiech, Crying płacz, Cough kaszel, Shout i Screaming krzyk, Sigh westchnienie)",
    "overlap_osd": "model wykrył, że mówią co najmniej dwie osoby naraz",
    "speaker": "podejrzany mówca: głos różni się od reszty tej osoby (speaker_mismatch) "
    "lub mówca zmienia się w środku zdania (mid_sentence)",
    "f0_jump": f"ciekawostka, bez oceny: głos wyższy lub niższy niż zwykle u tego mówcy o ponad {f0_jump_semitones} półtonu",
    "feature": "ciekawostka, bez oceny: cecha głosu (np. głośność, tempo, jitter) wyraźnie wyższa lub niższa niż zwykle u mówcy",
}

# plots
plot_dpi = 300
random_state = 42
