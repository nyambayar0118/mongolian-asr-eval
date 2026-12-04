# mongolian-asr-eval

Evaluation of speech recognition (ASR) models on spontaneous Mongolian (Khalkha, Cyrillic) speech,
plus a pipeline that merges two ASR outputs with an LLM.

## Files

| File | What it does |
|---|---|
| `main.py` | Pipeline: BuzzASR + Omnilingual CTC → LLM correction (Claude). Measures CER/WER and speed |
| `run_eval.py` | Runs any single model through the same chunking, normalisation, scoring and timing as `main.py` |
| `asr_kaggle_tests.ipynb` | Kaggle notebook (2× T4) that tests every model with `run_eval.py` |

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

## Usage

```bash
pip install -r requirements.txt
python run_eval.py --model blgn94-small --audio-dir data/audio --refs-dir data/refs --limit 10 --device-id D01
python main.py --skip-llm --overwrite --device-id D01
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
