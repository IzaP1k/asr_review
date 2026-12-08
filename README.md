# asr_review

Narzędzie do szukania podejrzanych miejsc w transkrypcji i diaryzacji **bez transkrypcji referencyjnej** oraz do ich ręcznej oceny w przeglądarce.

Praca ma dwa niezależne kroki:

1. **Liczenie** (GPU): transkrypcja, diaryzacja i automatyczne flagi.
2. **Adnotacja** (bez GPU): strona, która czyta zapisane wyniki.

Wszystkie komendy uruchamiaj z katalogu głównego repozytorium.

## Instalacja

Potrzebny jest Python 3.12.

### Nagrania

Nagrań nie ma w repozytorium. Domyślnie są szukane w `../audio_thelpy`, inne miejsce ustawisz przez `export AUDIO_ROOT=/ścieżka`.

### Tylko adnotacja

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-server.txt
```

### Liczenie (GPU NVIDIA)

Są trzy środowiska: główne w repozytorium i dwa dla modeli w katalogu z nagraniami.

```bash
export AUDIO_ROOT=${AUDIO_ROOT:-$PWD/../audio_thelpy}
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
python3.12 -m venv $AUDIO_ROOT/.venv-whisper && $AUDIO_ROOT/.venv-whisper/bin/pip install -r requirements-whisper.txt
python3.12 -m venv $AUDIO_ROOT/.venv-nemo && $AUDIO_ROOT/.venv-nemo/bin/pip install -r requirements-nemo.txt
cp .env.example .env
```

W `.env` wpisz `HF_TOKEN` z dostępem do modelu `pyannote/speaker-diarization-community-1`. Modele pobierają się przy pierwszym uruchomieniu.

## Transkrypcja wybranych plików

Podaj nazwy źródeł po spacji:

```bash
.venv/bin/python run.py ami              # jedno nagranie
.venv/bin/python run.py kemocon ami      # kilka
```

| źródło | język | długość | plik w `AUDIO_ROOT` |
|---|---|---|---|
| `kemocon` | en | 14 min | `data/raw/kemocon/debate_audios/p1.p2.wav` |
| `ami` | en | 14 min | `data/processed/ami_test/IS1009a.wav` |
| `locgov` | pl | 171 min | `data/processed/locgov_audio/45851.wav` |
| `dialoteka` | pl | 52 min | `data/raw/dialoteka/film_bez_18s.wav` |

`run.py` bez argumentów wypisuje dostępne nazwy.

### Własne nagranie

Dodaj wpis do `sources` w `config.py` i uruchom `run.py` z jego nazwą:

```python
"spotkanie": {"wav": Path("/ścieżka/spotkanie.wav"), "start": 0, "language": "pl"},
```

Ten sam wpis musi być w `config.py` na komputerze, na którym działa strona do adnotacji.

### Cały plik czy fragment

W `config.py`:

- `clip_sec = None`: całe nagranie, wynik nazywa się np. `ami_full`;
- `clip_sec = 60`: 60 s od pola `start` danego źródła, wynik nazywa się np. `ami_60_60`.

### Długie nagrania w częściach

`locgov` i `dialoteka` są dzielone na części po 10 minut (`split_sec` w `config.py`), ostatnia jest krótsza. Plików audio nie trzeba ciąć: program czyta kolejne fragmenty z oryginału. Części nazywają się `dialoteka_p01`, `dialoteka_p02` itd.

```bash
.venv/bin/python run.py dialoteka        # wszystkie części
.venv/bin/python run.py dialoteka_p02    # tylko jedna
```

Czasy na stronie liczą się od początku części. Mówcy są rozpoznawani osobno w każdej części, więc `speaker_1` w dwóch częściach to nie musi być ta sama osoba.

`run_sources` w `config.py` dotyczy tylko notebooka. `run.py` bierze nazwy z komendy.

### Wyniki i cache

| folder | zawartość |
|---|---|
| `data/runs/<nazwa>/` | transkrypcje, diaryzacja i wyniki wolnych sprawdzeń |
| `data/review/<nazwa>/` | `flags.csv` i `chat.json` (dane strony) |

Ponowne uruchomienie wczytuje zapisane wyniki, a flagi i progi liczy od nowa.

Cache **nie wykrywa** zmiany pliku audio, kodu ani części ustawień (np. `params` czy modeli porównawczych pod tą samą nazwą). Wtedy usuń `data/runs/<nazwa>/`.

## Narzędzie do adnotacji

```bash
.venv/bin/python -m review.server
```

Otwórz http://localhost:8765/. Serwer zatrzymasz przez `Ctrl+C`.

1. Zaloguj się imieniem lub pseudonimem.
2. Wybierz nagranie. Na liście są te, które mają `data/review/<nazwa>/chat.json`.
3. Oceniaj:
   - **flagi automatyczne:** trafna albo fałszywa;
   - **segmenty:** OK, błąd tekstu, zły mówca, inne;
   - **własne flagi:** błędy, których automat nie znalazł (przy dymku „+ zgłoś błąd” albo w bieżącym miejscu nagrania).

Oceny zapisują się w `data/annotations/<osoba>/<nazwa>.json`, osobno dla każdej osoby. Ostatnia część notebooka zbiera je i liczy trafność flag.

Strona potrzebuje też nagrań, bo odtwarza dźwięk z oryginalnego pliku.

### Dostęp z innych komputerów

```bash
REVIEW_HOST=0.0.0.0 .venv/bin/python -m review.server
```

Inni otwierają `http://<adres-serwera>:8765/`. Strona **nie ma hasła**, więc używaj tego tylko w zaufanej sieci. Port zmienisz przez `REVIEW_PORT`.

## Znaczenie etykiet

Te same objaśnienia są na stronie pod „Objaśnienia etykiet” oraz po najechaniu kursorem na etykietę.

### Flagi automatyczne

Flaga to **podejrzenie**, nie pewny błąd. Progi są w `config.py`, a poniższe liczby to ich obecne wartości.

| flaga | znaczenie |
|---|---|
| `tempo` | tempo mowy (znaki na sekundę) poniżej 5. lub powyżej 95. percentyla tego mówcy |
| `word_time` | słowo krótsze niż 0.01 s albo dłuższe niż 2.0 s |
| `repetition` | to samo co najmniej 3 razy z rzędu lub compression ratio powyżej 2.4 |
| `junk` | słowo wygląda na zlepek liter: nie ma go w słowniku, ma nietypowe litery obok siebie lub brak samogłosek |
| `confidence` | Whisper był niepewny: średnie prawdopodobieństwo słów poniżej 0.6 |
| `disagreement` | modele dały różne teksty: WER którejś pary powyżej 0.5 (także gdy jeden nic nie zapisał) |
| `text_in_silence` | są słowa tam, gdzie detektor mowy (Silero VAD) jej nie słyszy; możliwa halucynacja |
| `loud` | fragment wyraźnie głośniejszy niż reszta nagrania |
| `event` | model wykrył dźwięk (Laughter śmiech, Crying płacz, Cough kaszel, Shout i Screaming krzyk, Sigh westchnienie) |
| `overlap_osd` | model wykrył, że mówią co najmniej dwie osoby naraz |
| `speaker` | podejrzany mówca: głos różni się od reszty tej osoby (speaker_mismatch) lub mówca zmienia się w środku zdania (mid_sentence) |
| `f0_jump` (ciekawostka) | głos wyższy lub niższy niż zwykle u tego mówcy o ponad 4.0 półtonu |
| `feature` (ciekawostka) | cecha głosu (np. głośność, tempo, jitter) wyraźnie wyższa lub niższa niż zwykle u mówcy |

Pozycje oznaczone „ciekawostka” (cechy głosu) nie mają przycisków oceny i nie liczą się w postępie ani w trafności flag.

### Ocena flagi

| przycisk | znaczenie |
|---|---|
| `trafna` | w tym miejscu naprawdę jest problem, który opisuje flaga |
| `fałszywa` | fałszywy alarm: wszystko w porządku |

### Ocena segmentu

| przycisk | znaczenie |
|---|---|
| `OK` | tekst i mówca są poprawne; nieocenione flagi tekstu i mówcy w segmencie stają się fałszywe |
| `błąd tekstu` | tekst jest błędny: złe, brakujące lub dodane słowa |
| `zły mówca` | wypowiedź przypisana do niewłaściwej osoby |
| `inne` | inny problem (opisz w notatce) |

Które flagi odrzuca `OK`: `tempo`, `word_time`, `repetition`, `junk`, `confidence`, `disagreement`, `text_in_silence`, `speaker` (lista `ok_rejects` w `config.py`). Pozostałe oceniasz ręcznie. Twoje wcześniejsze decyzje nie są nadpisywane, a zmiana oceny z `OK` na inną cofa tylko automatyczne odrzucenia.

### Własne flagi

| etykieta | znaczenie |
|---|---|
| `zły tekst` | słowa zapisane inaczej, niż padły |
| `zły mówca` | wypowiedź przypisana do niewłaściwej osoby |
| `pominięta mowa` | ktoś mówi, a w transkrypcji tego nie ma |
| `halucynacja` | w transkrypcji jest tekst, którego nikt nie powiedział |
| `zły podział segmentu` | segment ucięty w złym miejscu albo łączy rzeczy, które powinny być osobno |
| `pominięty overlap` | kilka osób mówi naraz, a nie jest to zaznaczone |
| `zdarzenie (kaszel, śmiech...)` | kaszel, śmiech, westchnienie itp. |
| `inne` | inny problem (opisz w notatce) |

## Propozycja usunięcia powtórek w overlapie

Po prawej stronie wybranych wypowiedzi jest ramka **PROPOZYCJA przetworzenia**: fragment **przed** (przekreślone słowa do usunięcia) i **po**. To tylko podpowiedź: transkrypcja się nie zmienia. Interpunkcja nie liczy się jako słowo, a „Mm -hmm” to jedno słowo.

**1. Echo słów** (ten sam dźwięk zapisany u dwóch mówców):

- to samo słowo (lub ucięte, np. „N” i „No”) u różnych mówców, ze startem w odstępie do 0,1 s (`echo_start_sec`);
- sąsiednie echa tej samej pary mówców łączą się w jeden fragment (przerwa do `echo_gap_sec`);
- cały fragment zostaje u jednego mówcy: tego, który ma więcej pozostałych słów w tych wypowiedziach, potem tego bez flagi `speaker`, potem tego o wyższej pewności;
- słowa drugiego mówcy wypadają, reszta jego wypowiedzi zostaje.

**2. Powtórzona cała wypowiedź** (gdy czasy słów są bardziej rozjechane):

- wypowiedzi nachodzą na siebie co najmniej `repeat_min_overlap_sec` sekund **albo** krótsza trwa mniej niż `repeat_short_sec` i jest przykryta w co najmniej 80% (`repeat_short_share`);
- **każde** słowo krótszej powtarza się w drugiej: oba słowa brzmią jednocześnie albo zaczynają się w odstępie do `repeat_window_sec`;
- zostaje dłuższa, potem ta bez flagi `speaker`, potem ta o wyższej pewności.

Uwaga: gdy dwie osoby naprawdę mówią naraz to samo (np. „yeah”), też powstanie propozycja.

Każdą propozycję oceniasz jako **dobra** albo **zła**, z opcjonalną notatką. `review.annotations.collect_proposals()` zbiera te oceny.

## Wyniki policzone na innym komputerze

Skopiuj oba foldery wyników:

```bash
rsync -av serwer:asr_review/data/runs/ data/runs/
rsync -av serwer:asr_review/data/review/ data/review/
```

Do samej adnotacji wystarczy `data/review/` i nagrania.

## Notebook z analizą

`notebooks/metrics_no_gt.ipynb` pokazuje tabele i wykresy dla źródeł z `run_sources`. Wymaga środowiska do liczenia i nagrań. Wykresy zapisują się w `figures/`.

## Struktura repozytorium

```
config.py        ustawienia: źródła, modele, progi flag, serwer
run.py           liczenie wybranych źródeł z linii komend
review/          flagi i strona do adnotacji
  pipeline.py      cały przebieg dla jednego nagrania
  runs.py          model bazowy i modele porównawcze
  text_checks.py   tempo, powtórzenia, śmieciowe słowa, pewność
  audio_checks.py  wykrywanie mowy, głośność, SNR, zdarzenia dźwiękowe
  speaker_checks.py  overlap, krótkie tury, spójność głosu
  disagreement.py  WER między modelami
  outliers.py      odstające cechy głosu
  cache.py         zapis wyników wolnych kroków
  server.py        serwer strony
  annotations.py   zapis i zbieranie ocen
  plots.py         wykresy do notebooka
core/            transkrypcja, diaryzacja i cechy głosu
page/            szablony HTML strony
notebooks/       analiza wyników
tests/           testy
```

Pozostałe pliki w `review/` to pomocnicze funkcje (klipy, flagi, przedziały czasu, dane strony).

## Testy

```bash
.venv/bin/python -m pytest
```
