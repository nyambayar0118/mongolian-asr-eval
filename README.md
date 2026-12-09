# mongolian-asr-eval

Evaluation of speech recognition (ASR) models on spontaneous Mongolian (Khalkha, Cyrillic) speech.

## Files

| File | What it does |
|---|---|
| `main.py` | Pipeline: BuzzASR + Omnilingual CTC → LLM correction (Claude). Measures CER/WER and speed |
| `run_eval.py` | Runs any single model through the same chunking, normalisation, scoring and timing as `main.py` |
| `asr_kaggle_tests.ipynb` | Kaggle notebook (2× T4) that tests every model with `run_eval.py` |
| `asr_kaggle_bigger_models_lm.ipynb` | Kaggle notebook: bigger Omnilingual models + KenLM language model for CTC models |
| `asr_kaggle_buzzasr_settings.ipynb` | Kaggle notebook: BuzzASR beam size × chunk length comparison |
| `asr_kaggle_gemini.ipynb` | Kaggle notebook: Gemini API (3.8 Flash / 3.5 Transcribe) on the test clips |
| `sample_subset.py` | Picks a balanced ~1 h subset (equal minutes per video, spread over each recording) from a Gemini-transcribed `metadata.csv` |
| `asr_kaggle_top5_1h.ipynb` | Kaggle notebook: re-test the best models on the 1-hour Gemini-transcribed set |
| `analyze_errors.py` | Error analysis across models: error types, ө/ү, letter/word confusions, position in clip, per video, hardest clips → `report.html` |
| `find_suspect_refs.py` | Ranks reference transcripts that good models agree against (likely wrong references) — re-check those by ear |
| `asr_kaggle_long_audio.ipynb` | Kaggle notebook: the long-audio test with local models (Omnilingual LLM 3B, MMS/Omni CTC + KenLM) |
| `long_audio_test.py` | Long-audio test: a whole YouTube video in one request (Chimege long, Speechmatics …), time/RTF/cost + spot-check against the test-set clips of that video |
| `build_lm.py` | Builds Mongolian KenLM models (Wikipedia + HPLT web text, test transcripts excluded) |
| `lm_decode.py` | KenLM beam-search decoding for CTC models (pyctcdecode), used by `run_eval.py --lm` |

## Models (`run_eval.py --model ...`)

| Key | Model | Type |
|---|---|---|
| `buzzasr` | BuzzASR/mongolian | AED |
| `whisper-large-v3` | openai/whisper-large-v3 | AED |
| `whisper-large-v3-turbo` | openai/whisper-large-v3-turbo | AED |
| `blgn94-small` | Blgn94/whisper-small-mn-v3 | AED |
| `mms-1b-all` | facebook/mms-1b-all (adapter `mon`, non-commercial license) | CTC |
| `omni-ctc` | Omnilingual CTC 300M int8 (sherpa-onnx, CPU) | CTC |
| `omni-llm-1b` | omniASR_LLM_1B_v2 (`pip install omnilingual-asr`) | Speech LLM |
| `omni-ctc-300m-v2` | omniASR_CTC_300M_v2 (GPU) | CTC |
| `omni-ctc-1b` | omniASR_CTC_1B_v2 (~3 GB VRAM) | CTC |
| `omni-ctc-3b` | omniASR_CTC_3B_v2 (~8 GB VRAM) | CTC |
| `omni-llm-3b` | omniASR_LLM_3B_v2 (~10 GB VRAM) | Speech LLM |
| `gemini-3.8-flash` | Gemini API, prompted (needs `GEMINI_API_KEY`) | LLM |
| `gemini-3.5-transcribe` | Gemini API, dedicated speech-to-text, `mn-MN` | Speech LLM |
| `speechmatics` | Speechmatics batch API, `mn`, enhanced (needs `SPEECHMATICS_API_KEY`) | Closed ASR |
| `chimege` | Chimege STT API; clips cut at pauses into 8–14 s pieces (15 s limit), needs `CHIMEGE_TOKEN` | Closed ASR |
| `gpt-transcribe` | OpenAI transcription API, `mn` (needs `OPENAI_API_KEY`) | Speech LLM |
| `gemini-3.5-transcribe-live` | Same, over the streaming Live API (`--live-speed` to pace) | Speech LLM |

The 7B Omnilingual models need ~15–17 GB of VRAM and don't fit a 16 GB Kaggle T4.

**Language model:** add `--lm <folder from build_lm.py>` to `mms-1b-all` or `omni-ctc-300m-v2/1b/3b`.
Results go to `outputs/<model>+lm/`, next to the plain (greedy) results.

## Usage

```bash
pip install -r requirements.txt
python run_eval.py --model blgn94-small --audio-dir data/audio --refs-dir data/refs --limit 10 --device-id D01
python main.py --skip-llm --overwrite --device-id D01

# language model (needs KenLM's lmplz/build_binary, pyctcdecode and kenlm)
python build_lm.py --out lm --refs-dir data/refs --hplt-shards 1 --kenlm-bin kenlm/build/bin
python run_eval.py --model omni-ctc-1b --lm lm --audio-dir data/audio --refs-dir data/refs
```

Each run appends one row to `outputs/run_summary.csv`, in the same columns as the results sheet
(Run ID, model, architecture, device, CER, WER, RTF, seconds per clip, precision, chunk, beam, ...).

## How results are measured

- Audio: 16 kHz mono, loudness-normalised; cut at the quietest point (Whisper-type models 6–12 s, CTC 15–25 s)
- CER/WER after normalisation: lowercase, no punctuation, no bracketed tags, fillers (аан, ээ, өө, мм) removed
- Speed: model loading timed separately; one untimed warm-up; GPU synchronised before reading the clock;
  RTF = processing time / audio duration

## Not in this repo

Audio, reference transcripts and model weights (see `.gitignore`). The test set (`mn-yt-spont-120-v1`,
120 clips of 30–35 s from 24 YouTube videos) is kept as a private Kaggle dataset.
The LLM correction step in `main.py` is not used in this project; run it with `--skip-llm`.
