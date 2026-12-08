"""Process recordings from the command line: python run.py ami dialoteka, or one part: python run.py dialoteka_p02"""

import re
import sys

import config
from review.clips import clip_specs, make_clip
from review.pipeline import review_clip
from review.text_checks import TrigramModel


def chosen_clips(names):
    """Return (source, spec) for every asked source or part; stop with a message when something is wrong."""
    chosen = []
    for name in names:
        source = re.sub(r"_p\d+$", "", name)
        if source not in config.sources:
            sys.exit(f"nieznane źródło: {name}; dostępne: {' '.join(config.sources)}")
        if not config.sources[source]["wav"].exists():
            sys.exit(f"brak pliku: {config.sources[source]['wav']}")
        specs = [spec for spec in clip_specs(source) if name in (source, spec[0])]
        if not specs:
            sys.exit(f"nie ma części {name}; dostępne: {' '.join(spec[0] for spec in clip_specs(source))}")
        chosen += [(source, spec) for spec in specs]
    return chosen


def main(names):
    """Transcribe and check every clip, save the results in data/runs and data/review."""
    if not names:
        sys.exit(f"użycie: python run.py {' '.join(config.sources)}")
    chosen = chosen_clips(names)
    trigram = TrigramModel()
    for source, spec in chosen:
        print(f"== {spec[0]}", flush=True)
        checks = review_clip(make_clip(source, *spec), trigram)
        print(f"gotowe: {spec[0]}, segmentów {len(checks['result'].segments)}, flag {len(checks['flags'])}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
