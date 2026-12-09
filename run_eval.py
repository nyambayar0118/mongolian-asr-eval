r"""
Model-agnostic ASR test runner. Reuses main.py's audio loading, chunking, text normalisation,
CER/WER scoring and timing helpers, so every model is measured exactly the same way.

Models (--model):
  buzzasr                 BuzzASR/mongolian                     AED   (Whisper large-v3 fine-tune)
  whisper-large-v3        openai/whisper-large-v3               AED   (no Mongolian fine-tune, baseline)
  whisper-large-v3-turbo  openai/whisper-large-v3-turbo         AED   (no Mongolian fine-tune, baseline)
  blgn94-small            Blgn94/whisper-small-mn-v3            AED
  mms-1b-all              facebook/mms-1b-all  (adapter "mon")  CTC
  omni-ctc                Omnilingual CTC 300M int8 (sherpa-onnx, CPU)  CTC
  omni-llm-1b             omniASR_LLM_1B_v2 (pip omnilingual-asr)        Speech LLM
  omni-ctc-300m-v2        omniASR_CTC_300M_v2 (pip omnilingual-asr, GPU)  CTC   (~2 GB VRAM)
  omni-ctc-1b             omniASR_CTC_1B_v2                               CTC   (~3 GB VRAM)
  omni-ctc-3b             omniASR_CTC_3B_v2                               CTC   (~8 GB VRAM)
  omni-llm-3b             omniASR_LLM_3B_v2                               Speech LLM (~10 GB VRAM)
  (7B models need ~15-17 GB and do not fit a 16 GB Kaggle T4.)
  gemini-3.8-flash        Google Gemini API, prompted                     LLM   (needs GEMINI_API_KEY)
  gemini-3.5-transcribe   Google Gemini API, dedicated ASR (mn-MN)        Speech LLM (100 requests/day on Tier 1)
  gemini-3.5-transcribe-live  same model family over the Live API         Speech LLM (no daily limit)
  speechmatics            Speechmatics batch API, language mn, enhanced   (needs SPEECHMATICS_API_KEY)
  chimege                 Chimege STT API, clips cut into 8-14 s pieces   (needs CHIMEGE_TOKEN; 15 s limit)
  chimege-long            Chimege long-audio API, whole clip per job      (needs CHIMEGE_TOKEN of the long service)
  gpt-transcribe          OpenAI transcription API, language mn           (needs OPENAI_API_KEY)

Language model (CTC models only: mms-1b-all, omni-ctc-*-v2/1b/3b):
  --lm DIR   KenLM folder from build_lm.py; results go to "<model>+lm/" so they sit next to greedy ones.

Outputs (in --out-dir):
  <model>/<clip>.txt        transcript per clip
  <model>/timings.csv       per-clip processing time (kept across re-runs)
  <model>/results.csv       per-clip CER/WER
  run_summary.csv           one row per run, in the "Туршилтууд" sheet's columns

Examples:
  python run_eval.py --model blgn94-small --limit 10 --device-id D02
  python run_eval.py --model whisper-large-v3 --device-id D02 --run-id R020 --tester Nyambayar
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from main import (SR, SUMMARY_COLS, cuda_sync, find_cuts, git_commit, hardware_note,
                  load_audio, next_run_id, peak_ram_gb, peak_vram_gb, read, score,
                  speed_stats, timed, write)

WARMUP_S = 5

MODELS = {
    "buzzasr":                dict(family="whisper", id="BuzzASR/mongolian", arch="AED", language=None, chunk=(6, 12)),
    "whisper-large-v3":       dict(family="whisper", id="openai/whisper-large-v3", arch="AED", language="mongolian", chunk=(6, 12)),
    "whisper-large-v3-turbo": dict(family="whisper", id="openai/whisper-large-v3-turbo", arch="AED", language="mongolian", chunk=(6, 12)),
    "blgn94-small":           dict(family="whisper", id="Blgn94/whisper-small-mn-v3", arch="AED", language="mongolian", chunk=(6, 12)),
    "mms-1b-all":             dict(family="mms", id="facebook/mms-1b-all", arch="CTC", lang="mon", chunk=(15, 25)),
    "omni-ctc":               dict(family="omni_ctc", id="Omnilingual CTC 300M", arch="CTC", chunk=(15, 25)),
    "omni-llm-1b":            dict(family="omni_llm", id="omniASR_LLM_1B_v2", arch="Speech LLM", lang="mon_Cyrl", chunk=(15, 25)),
    "omni-ctc-300m-v2":       dict(family="omni_llm", id="omniASR_CTC_300M_v2", arch="CTC", lang=None, chunk=(15, 25)),
    "omni-ctc-1b":            dict(family="omni_llm", id="omniASR_CTC_1B_v2", arch="CTC", lang=None, chunk=(15, 25)),
    "omni-ctc-3b":            dict(family="omni_llm", id="omniASR_CTC_3B_v2", arch="CTC", lang=None, chunk=(15, 25)),
    "omni-llm-3b":            dict(family="omni_llm", id="omniASR_LLM_3B_v2", arch="Speech LLM", lang="mon_Cyrl", chunk=(15, 25)),
    # Commercial API (needs GEMINI_API_KEY; whole clip per request, no chunking)
    "gemini-3.8-flash":       dict(family="gemini", id="gemini-3.8-flash", arch="LLM", chunk=None),
    "gemini-3.5-transcribe":  dict(family="gemini", id="gemini-3.5-transcribe", arch="Speech LLM", chunk=None),
    "gemini-3.5-transcribe-live": dict(family="gemini_live", id="gemini-3.5-transcribe-live", arch="Speech LLM", chunk=None),
    # Speechmatics batch API (needs SPEECHMATICS_API_KEY)
    "speechmatics":           dict(family="speechmatics", id="Speechmatics (mn)", arch="Хаалттай ASR", chunk=None),
    # Chimege STT API: max 15 s per request -> clips are cut at pauses into 8-14 s pieces (needs CHIMEGE_TOKEN)
    "chimege":                dict(family="chimege", id="Chimege STT", arch="Хаалттай ASR", chunk=(8, 14)),
    # Chimege long-audio API: whole clip per job (upload -> poll), needs CHIMEGE_TOKEN of the long service
    "chimege-long":           dict(family="chimege_long", id="Chimege STT (урт)", arch="Хаалттай ASR", chunk=None),
    # OpenAI transcription API (needs OPENAI_API_KEY): whole clip per request
    "gpt-transcribe":         dict(family="openai", id="gpt-transcribe", arch="Speech LLM (хаалттай)", chunk=None),
}

OMNI_CTC_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
                "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12.tar.bz2")


def segments(audio, chunk):
    cuts = find_cuts(audio, *chunk)
    return [audio[a:b] for a, b in zip(cuts[:-1], cuts[1:])]


def batched(items, n):
    for i in range(0, len(items), max(1, n)):
        yield items[i:i + n]


# --------------------------------------------------------------------------- #
# Backends: each has load_s, precision, accel, note, transcribe(audio) -> str
# --------------------------------------------------------------------------- #
class WhisperBackend:
    def __init__(self, cfg, args):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.precision = "fp16" if self.device == "cuda" else "fp32"
        self.accel = "GPU" if self.device == "cuda" else "CPU"
        self.cfg, self.chunk = cfg, args.chunk or cfg["chunk"]
        self.beams = args.beams
        self.batch = args.batch or (8 if self.device == "cuda" else 1)
        cuda_sync()
        t0 = time.perf_counter()
        self.model = WhisperForConditionalGeneration.from_pretrained(
            cfg["id"], dtype=self.dtype).to(self.device).eval()
        self.proc = WhisperProcessor.from_pretrained(cfg["id"])
        cuda_sync()
        self.load_s = time.perf_counter() - t0
        self.note = f"beam {self.beams}, batch {self.batch}, language={cfg['language']}"

    def transcribe(self, audio):
        gen = dict(num_beams=self.beams, max_new_tokens=440,
                   no_repeat_ngram_size=0, repetition_penalty=1.0)
        if self.cfg["language"]:  # BuzzASR replaced the tokenizer and takes no language token
            gen.update(language=self.cfg["language"], task="transcribe")
        out = []
        for group in batched(segments(audio, self.chunk), self.batch):
            feats = self.proc.feature_extractor(group, sampling_rate=SR, return_tensors="pt") \
                .input_features.to(self.device, self.dtype)
            with self.torch.no_grad():
                ids = self.model.generate(feats, **gen)
            out += [t.strip() for t in self.proc.batch_decode(ids, skip_special_tokens=True)]
        return "\n".join(t for t in out if t)


class MMSBackend:
    def __init__(self, cfg, args):
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.precision, self.accel = "fp32", ("GPU" if self.device == "cuda" else "CPU")
        self.chunk = args.chunk or cfg["chunk"]
        cuda_sync()
        t0 = time.perf_counter()
        self.proc = AutoProcessor.from_pretrained(cfg["id"])
        self.model = Wav2Vec2ForCTC.from_pretrained(cfg["id"])
        self.proc.tokenizer.set_target_lang(cfg["lang"])
        self.model.load_adapter(cfg["lang"])
        self.model.to(self.device).eval()
        cuda_sync()
        self.load_s = time.perf_counter() - t0
        self.note = f"adapter {cfg['lang']}, greedy CTC"
        self.lm = None
        if args.lm:
            from lm_decode import LMDecoder, make_labels
            tok = self.proc.tokenizer
            n = self.model.lm_head.out_features
            inv = {i: t for t, i in tok.get_vocab().items()}
            strings = [inv.get(i, "<x>") for i in range(n)]
            space = next((i for i, t in enumerate(strings) if t == tok.word_delimiter_token), None)
            labels = make_labels(strings, blank_id=tok.pad_token_id, space_id=space)
            self.lm = LMDecoder(labels, args.lm, args.lm_alpha, args.lm_beta, args.lm_beam)
            self.note = f"adapter {cfg['lang']}, {self.lm.desc}"

    def transcribe(self, audio):
        out = []
        for seg in segments(audio, self.chunk):
            inputs = self.proc(seg, sampling_rate=SR, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                logits = self.model(**inputs).logits
            if self.lm:
                lp = self.torch.log_softmax(logits[0].float(), dim=-1).cpu().numpy()
                out.append(self.lm.decode(lp))
            else:
                out.append(self.proc.decode(self.torch.argmax(logits, dim=-1)[0]).strip())
        return "\n".join(t for t in out if t)


class OmniCTCBackend:
    """Same model and settings as main.py (sherpa-onnx int8, CPU)."""
    def __init__(self, cfg, args):
        import sherpa_onnx
        model_dir = Path(args.omni_dir) if args.omni_dir else download_omni_ctc(Path(args.out_dir).parent)
        threads = max(1, (os.cpu_count() or 2) - 1)
        t0 = time.perf_counter()
        self.rec = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
            model=str(model_dir / "model.int8.onnx"), tokens=str(model_dir / "tokens.txt"),
            num_threads=threads)
        self.load_s = time.perf_counter() - t0
        self.chunk = args.chunk or cfg["chunk"]
        self.precision, self.accel, self.note = "int8", "CPU", f"sherpa-onnx, {threads} CPU thread"

    def transcribe(self, audio):
        out = []
        for seg in segments(audio, self.chunk):
            s = self.rec.create_stream()
            s.accept_waveform(SR, seg)
            self.rec.decode_stream(s)
            out.append(s.result.text.strip())
        return "\n".join(t for t in out if t)


def download_omni_ctc(base: Path) -> Path:
    import tarfile
    import urllib.request
    base.mkdir(parents=True, exist_ok=True)
    name = OMNI_CTC_URL.rsplit("/", 1)[1].replace(".tar.bz2", "")
    found = list(base.rglob("model.int8.onnx"))
    if found:
        return found[0].parent
    archive = base / "omni_ctc.tar.bz2"
    print("Downloading Omnilingual CTC model...")
    urllib.request.urlretrieve(OMNI_CTC_URL, archive)
    with tarfile.open(archive) as tf:
        try:
            tf.extractall(base / name, filter="data")
        except TypeError:  # Python without the extraction filter
            tf.extractall(base / name)
    archive.unlink()
    return next((base / name).rglob("model.int8.onnx")).parent


class OmniLLMBackend:
    """Meta Omnilingual CTC / LLM-ASR via pip omnilingual-asr. Max 40 s per input."""
    def __init__(self, cfg, args):
        import torch
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
        self.torch = torch
        gpu = torch.cuda.is_available()
        # T4 has no fast bf16 (the library default), so use fp16 on GPU, fp32 on CPU
        dtype = torch.float16 if gpu else torch.float32
        self.precision, self.accel = ("fp16", "GPU") if gpu else ("fp32", "CPU")
        self.chunk = args.chunk or cfg["chunk"]
        self.lang, self.batch = cfg["lang"], args.batch or 4
        cuda_sync()
        t0 = time.perf_counter()
        self.pipe = ASRInferencePipeline(model_card=cfg["id"], device="cuda" if gpu else "cpu", dtype=dtype)
        cuda_sync()
        self.load_s = time.perf_counter() - t0
        self.note = f"lang={self.lang}, batch {self.batch}" if self.lang else f"greedy CTC, batch {self.batch}"
        self.lm, self.lm_args = None, None
        if args.lm:
            if cfg["arch"] != "CTC":
                raise SystemExit("--lm only works with CTC models")
            self.lm_args = (args.lm, args.lm_alpha, args.lm_beta, args.lm_beam)
            self.pipe._apply_model_wav2vec2asr = self._apply_ctc_with_lm  # replaces greedy decoding

    def _setup_lm(self, log_probs):
        """Build decoder labels from the model's own tokenizer (needs one real batch to find blank)."""
        from lm_decode import LMDecoder, make_labels
        torch, dec = self.torch, self.pipe.token_decoder
        n = log_probs.shape[-1]
        strings = [dec(torch.tensor([i])) for i in range(n)]
        counts = torch.bincount(log_probs.argmax(-1).flatten().cpu(), minlength=n)
        blank = next(int(i) for i in counts.argsort(descending=True) if strings[int(i)] == "")
        a = strings.index("а") if "а" in strings else strings.index("a")
        space = next((i for i, t in enumerate(strings)
                      if i != blank and t.strip() in ("", "▁") and " " in dec(torch.tensor([a, i, a]))), None)
        if space is None:
            raise RuntimeError("could not find the word-separator token")
        self.lm = LMDecoder(make_labels(strings, blank, space), *self.lm_args)
        self.note = f"{self.lm.desc}, batch {self.batch}"

    def _apply_ctc_with_lm(self, batch):
        import omnilingual_asr.models.inference.pipeline as P
        torch = self.torch
        with torch.inference_mode():
            layout = P.BatchLayout(batch.source_seqs.shape, seq_lens=batch.source_seq_lens,
                                   device=batch.source_seqs.device)
            logits, layout_out = self.pipe.model(batch.source_seqs, layout)
            lp = torch.log_softmax(logits.float(), dim=-1)
        if self.lm is None:
            self._setup_lm(lp)
        lp = lp.cpu().numpy()
        return [self.lm.decode(lp[i][: layout_out.seq_lens[i]]) for i in range(lp.shape[0])]

    def transcribe(self, audio):
        segs = [{"waveform": self.torch.from_numpy(np.ascontiguousarray(s)), "sample_rate": SR}
                for s in segments(audio, self.chunk)]
        lang = [self.lang] * len(segs) if self.lang else None
        texts = self.pipe.transcribe(segs, lang=lang, batch_size=self.batch)
        return "\n".join(t.strip() for t in texts if t and t.strip())


GEMINI_PROMPT = """You are creating reference transcripts for evaluating a Mongolian speech recognition model.

Transcribe the speech in this audio clip exactly as spoken, in Mongolian Cyrillic script.
Rules:
- Verbatim: do not translate, summarize, paraphrase, or correct grammar.
- Write numbers as spoken words (e.g. "хоёр мянга хорин дөрөв", not "2024").
- Foreign words spoken in another language: write them in their usual script as heard.
- Do not add speaker labels, timestamps, notes, or explanations.
- If a word is truly unintelligible, write [?] in its place.
- If the clip has no intelligible speech (only music, noise, silence), output exactly: <NO_SPEECH>

Output only the transcript text."""


class GeminiBackend:
    """Google Gemini API: gemini-3.8-flash (prompted) or gemini-3.5-transcribe (dedicated ASR, mn-MN, verbatim).
    Sends each whole clip as one request. Needs GEMINI_API_KEY (paid tier: free tier allows ~20-25 requests/day)."""
    skip_warmup = True

    def __init__(self, cfg, args):
        import os
        from google import genai
        from google.genai import types
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise SystemExit("Set GEMINI_API_KEY")
        t0 = time.perf_counter()
        self.asr = "transcribe" in cfg["id"]
        # the Interactions API (used by gemini-3.5-transcribe) is only on v1beta
        http = types.HttpOptions(api_version="v1beta") if self.asr else None
        self.client, self.types, self.model = genai.Client(http_options=http), types, cfg["id"]
        self.model_names = [cfg["id"], cfg["id"] + "-preview"] if self.asr else [cfg["id"]]
        self.load_s = time.perf_counter() - t0
        self.precision, self.accel = "—", "API"
        self.thinking = not self.asr  # try thinking_level="low"; dropped if the model rejects it
        self.tokens = {"in": 0, "out": 0, "thinking": 0}
        self.quota_gone = False

    @property
    def note(self):
        mode = "Interactions API, verbatim (default), mn-MN, incl. file upload time" if self.asr else "prompted (numbers as words), temperature 0"
        t = self.tokens
        return (f"Gemini API, {mode}, whole clip per request; tokens in {t['in']}, out {t['out']}, "
                f"thinking {t['thinking']}; хугацаанд сүлжээний саатал орсон")

    def _config(self):
        T = self.types
        if self.thinking:
            return T.GenerateContentConfig(temperature=0.0, thinking_config=T.ThinkingConfig(thinking_level="low"))
        return T.GenerateContentConfig(temperature=0.0)

    def transcribe(self, audio):
        import io
        import soundfile as sf
        if self.quota_gone:
            raise RuntimeError("daily quota exhausted - rerun later (finished clips are kept)")
        buf = io.BytesIO()
        sf.write(buf, audio, SR, format="WAV", subtype="PCM_16")
        if self.asr:
            return self._transcribe_asr(buf)
        part = self.types.Part.from_bytes(data=buf.getvalue(), mime_type="audio/wav")
        contents = [GEMINI_PROMPT, part]
        delay = 5.0
        for attempt in range(6):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents,
                                                           config=self._config())
                break
            except Exception as ex:
                msg = f"{type(ex).__name__}: {ex}"
                if self.thinking and "thinking" in msg.lower() and ("400" in msg or "INVALID" in msg):
                    self.thinking = False          # model doesn't take thinking_level: retry without
                    continue
                if "PerDay" in msg or "per day" in msg.lower():
                    self.quota_gone = True
                    raise RuntimeError("daily quota exhausted: " + msg[:300])
                if attempt == 5:
                    raise
                time.sleep(60 if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) else delay)
                delay = min(delay * 2, 60)
        u = getattr(resp, "usage_metadata", None)
        if u:
            self.tokens["in"] += u.prompt_token_count or 0
            self.tokens["out"] += u.candidates_token_count or 0
            self.tokens["thinking"] += getattr(u, "thoughts_token_count", 0) or 0
        text = (resp.text or "").strip()
        return "" if text == "<NO_SPEECH>" else text

    def _transcribe_asr(self, buf):
        """gemini-3.5-transcribe: Interactions API, uploaded file, language mn-MN, default (verbatim) mode."""
        if not hasattr(self.client, "interactions"):
            raise SystemExit("google-genai is too old for gemini-3.5-transcribe: pip install -U google-genai")
        buf.seek(0)
        f = self.client.files.upload(file=buf, config={"mime_type": "audio/wav"})
        for _ in range(30):                      # wait until the upload is processed
            state = str(getattr(f, "state", "ACTIVE"))
            if "PROCESSING" not in state:
                break
            time.sleep(1)
            f = self.client.files.get(name=f.name)
        delay = 5.0
        try:
            for attempt in range(6):
                try:
                    it = self.client.interactions.create(
                        model=self.model_names[0],
                        input=[{"type": "audio", "uri": f.uri, "mime_type": f.mime_type or "audio/wav"}],
                        generation_config={"transcription_config": {"language_codes": ["mn-MN"]}},
                    )
                    break
                except Exception as ex:
                    msg = f"{type(ex).__name__}: {ex}"
                    if "PerDay" in msg or "per day" in msg.lower():
                        self.quota_gone = True
                        raise RuntimeError("daily quota exhausted: " + msg[:300])
                    if ("404" in msg or "not_found" in msg.lower()) and len(self.model_names) > 1:
                        print(f"  {self.model_names[0]} not found, trying {self.model_names[1]}", flush=True)
                        self.model_names.pop(0)    # e.g. gemini-3.5-transcribe-preview
                        continue
                    if attempt == 5 or "400" in msg or "404" in msg:
                        raise
                    time.sleep(60 if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) else delay)
                    delay = min(delay * 2, 60)
        finally:
            try:
                self.client.files.delete(name=f.name)
            except Exception:
                pass
        u = getattr(it, "usage", None) or getattr(it, "usage_metadata", None)
        if u:
            self.tokens["in"] += getattr(u, "total_input_tokens", 0) or getattr(u, "prompt_token_count", 0) or 0
            self.tokens["out"] += getattr(u, "total_output_tokens", 0) or getattr(u, "candidates_token_count", 0) or 0
        return (getattr(it, "output_text", "") or "").strip()


class GeminiLiveBackend:
    """gemini-3.5-transcribe-live over the Live API (WebSocket). Streams each clip as 16 kHz PCM in 100 ms
    chunks (as fast as possible unless --live-speed is set), collects the finalized transcript segments.
    Time per clip = until the last transcript segment arrives (the idle wait afterwards is not counted)."""
    skip_warmup = True
    IDLE_S = 4.0       # stop listening this long after the last message once all audio is sent
    MAX_S = 120.0

    def __init__(self, cfg, args):
        import os
        from google import genai
        from google.genai import types
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise SystemExit("Set GEMINI_API_KEY")
        t0 = time.perf_counter()
        self.genai, self.types, self.model = genai, types, cfg["id"]
        # (API version, model name) to try; the WebSocket returns HTTP 404 for a wrong combination
        self.routes = [("v1beta", cfg["id"]), ("v1alpha", cfg["id"]),
                       ("v1beta", cfg["id"] + "-preview"), ("v1alpha", cfg["id"] + "-preview")]
        self._set_route()
        self.load_s = time.perf_counter() - t0
        self.precision, self.accel = "—", "API"
        self.speed = args.live_speed
        self.measured_s = None

    def _set_route(self):
        ver, self.model = self.routes[0]
        self.client = self.genai.Client(http_options=self.types.HttpOptions(api_version=ver))

    @property
    def note(self):
        pace = f"streamed at {self.speed:g}x real time" if self.speed else "streamed as fast as possible"
        return f"Gemini Live API ({self.routes[0][0]}, {self.model}), mn-MN, {pace}, 100 ms PCM chunks; хугацаанд сүлжээний саатал орсон"

    def transcribe(self, audio):
        import asyncio
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        last_err = None
        for attempt in range(7):
            try:
                text, secs = asyncio.run(self._run(pcm))
                self.measured_s = secs
                return text
            except Exception as ex:
                last_err = ex
                msg = str(ex)
                if "404" in msg and len(self.routes) > 1:
                    self.routes.pop(0)
                    self._set_route()
                    print(f"  WebSocket 404 - trying API {self.routes[0][0]}, model {self.model}", flush=True)
                    continue
                time.sleep(60 if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) else 5 * (attempt + 1))
        raise last_err

    async def _run(self, pcm):
        import asyncio
        T = self.types
        cfg = T.LiveConnectConfig(response_modalities=["TEXT"],
                                  input_audio_transcription=T.AudioTranscriptionConfig(language_codes=["mn-MN"]))
        parts, state = [], {"last": time.perf_counter()}
        async with self.client.aio.live.connect(model=self.model, config=cfg) as session:
            t0 = time.perf_counter()

            async def send():
                step = 3200                       # 100 ms of 16 kHz 16-bit mono
                for i in range(0, len(pcm), step):
                    await session.send_realtime_input(
                        audio=T.Blob(data=pcm[i:i + step], mime_type="audio/pcm;rate=16000"))
                    await asyncio.sleep(0.1 / self.speed if self.speed else 0)
                await session.send_realtime_input(audio_stream_end=True)
                state["last"] = time.perf_counter()

            async def receive():
                while True:                       # receive() ends at each turn; keep listening
                    async for resp in session.receive():
                        sc = getattr(resp, "server_content", None)
                        tr = getattr(sc, "input_transcription", None) if sc else None
                        if tr is not None and getattr(tr, "text", None):
                            parts.append(tr.text.strip())
                            state["got"] = time.perf_counter()
                        state["last"] = time.perf_counter()

            sender, receiver = asyncio.create_task(send()), asyncio.create_task(receive())
            while True:
                await asyncio.sleep(0.25)
                now = time.perf_counter()
                if receiver.done() and receiver.exception():
                    raise receiver.exception()
                if sender.done() and now - state["last"] > self.IDLE_S or now - t0 > self.MAX_S:
                    break
            receiver.cancel()
            if sender.done() and sender.exception():
                raise sender.exception()
            secs = state.get("got", state["last"]) - t0
        return " ".join(p for p in parts if p), secs


class SpeechmaticsBackend:
    """Speechmatics batch API: one job per clip (upload WAV -> poll -> plain-text transcript).
    Time per clip = upload + queue + processing + download. Needs SPEECHMATICS_API_KEY."""
    skip_warmup = True

    def __init__(self, cfg, args):
        import os
        import requests
        self.key = os.environ.get("SPEECHMATICS_API_KEY")
        if not self.key:
            raise SystemExit("Set SPEECHMATICS_API_KEY")
        t0 = time.perf_counter()
        self.http = requests.Session()
        self.http.headers["Authorization"] = f"Bearer {self.key}"
        self.url = args.sm_url.rstrip("/")
        self.op = args.sm_operating_point
        self.config = {"type": "transcription",
                       "transcription_config": {"language": "mn", "operating_point": self.op}}
        self.load_s = time.perf_counter() - t0
        self.precision, self.accel = "—", "API"
        self.jobs = 0

    @property
    def note(self):
        return (f"Speechmatics batch API, language mn, operating_point {self.op}, {self.url}; "
                f"{self.jobs} jobs; хугацаанд илгээх, дараалал, сүлжээний саатал орсон")

    def _request(self, method, path, **kw):
        delay = 5
        for attempt in range(6):
            r = self.http.request(method, self.url + path, timeout=getattr(self, "timeout", 120), **kw)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"Speechmatics {method} {path}: HTTP {r.status_code} {r.text[:300]}")
            return r

    def transcribe(self, audio):
        import io
        import json
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, audio, SR, format="WAV", subtype="PCM_16")
        r = self._request("POST", "/jobs", files={"data_file": ("clip.wav", buf.getvalue(), "audio/wav")},
                          data={"config": json.dumps(self.config)})
        job = r.json()["id"]
        self.jobs += 1
        wait, t0 = 1.0, time.perf_counter()
        while True:
            time.sleep(wait)
            st = self._request("GET", f"/jobs/{job}").json()["job"]["status"]
            if st == "done":
                break
            if st in ("rejected", "deleted", "expired"):
                raise RuntimeError(f"Speechmatics job {job} {st}")
            if time.perf_counter() - t0 > getattr(self, "max_wait", 900):
                raise RuntimeError(f"Speechmatics job {job} still '{st}' after 15 min")
            wait = min(wait * 1.5, 5.0)
        # the txt response has no charset header, so requests would guess Latin-1: decode as UTF-8 ourselves
        text = self._request("GET", f"/jobs/{job}/transcript", params={"format": "txt"}).content.decode("utf-8")
        try:
            self._request("DELETE", f"/jobs/{job}")        # don't keep the audio on their side
        except Exception:
            pass
        return " ".join(text.split())


class ChimegeBackend:
    """Chimege speech-to-text API (Mongolian). It accepts up to 15 s per request, so each clip is cut at the
    quietest points into pieces of --chunk seconds (default 8-14 s, safely under 15 s), every piece is sent as
    16 kHz mono 16-bit WAV, and the texts are joined. Needs CHIMEGE_TOKEN (from console.chimege.com).
    URL / header names follow Chimege's public examples; check them against the console docs (--chimege-url)."""
    skip_warmup = True

    def __init__(self, cfg, args):
        import os
        import requests
        token = os.environ.get("CHIMEGE_TOKEN")
        if not token:
            raise SystemExit("Set CHIMEGE_TOKEN")
        t0 = time.perf_counter()
        self.http = requests.Session()
        self.http.headers.update({"Token": token, "Content-Type": "application/octet-stream",
                                  "Punctuate": "true"})
        self.url = args.chimege_url
        self.chunk = args.chunk or cfg["chunk"]
        if self.chunk[1] > 14.5:
            raise SystemExit("Chimege accepts at most 15 s per request: use --chunk with a max of 14 or less")
        self.load_s = time.perf_counter() - t0
        self.precision, self.accel = "—", "API"
        self.requests = 0

    @property
    def note(self):
        return (f"Chimege API ({self.url}), {self.chunk[0]:g}-{self.chunk[1]:g} s pieces cut at pauses, "
                f"{self.requests} requests; хугацаанд сүлжээний саатал орсон")

    def _send(self, wav_bytes):
        delay = 3
        for attempt in range(6):
            r = self.http.post(self.url, data=wav_bytes, timeout=60)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"Chimege HTTP {r.status_code}: {r.text[:300]}")
            self.requests += 1
            r.encoding = "utf-8"
            body = r.text.strip()
            if body.startswith("{"):
                try:
                    j = r.json()
                    return str(j.get("text") or j.get("transcription") or j.get("result") or "")
                except ValueError:
                    pass
            return body

    def transcribe(self, audio):
        import io
        import soundfile as sf
        out = []
        for seg in segments(audio, self.chunk):
            if len(seg) > 15 * SR:                  # safety: never send more than 15 s
                seg = seg[: 15 * SR]
            buf = io.BytesIO()
            sf.write(buf, seg, SR, format="WAV", subtype="PCM_16")
            text = self._send(buf.getvalue())
            if text:
                out.append(" ".join(text.split()))
        return " ".join(out)


class ChimegeLongBackend:
    """Chimege long-audio speech-to-text: upload the whole clip, get a job id (uuid), poll until done.
    Endpoint and field names follow Chimege's public examples and are configurable
    (--chimege-long-url, --chimege-poll-url); the response parsing accepts several common field names."""
    skip_warmup = True

    def __init__(self, cfg, args):
        import os
        import requests
        token = os.environ.get("CHIMEGE_TOKEN")
        if not token:
            raise SystemExit("Set CHIMEGE_TOKEN (token of the long-audio service)")
        t0 = time.perf_counter()
        self.http = requests.Session()
        self.http.headers.update({"Token": token, "Punctuate": "true"})
        self.up_url, self.poll_url = args.chimege_long_url, args.chimege_poll_url
        self.load_s = time.perf_counter() - t0
        self.precision, self.accel = "—", "API"
        self.jobs = 0

    @property
    def note(self):
        return (f"Chimege long-audio API ({self.up_url}), whole clip per job, {self.jobs} jobs; "
                f"хугацаанд илгээх, дараалал, сүлжээний саатал орсон")

    def _call(self, method, url, **kw):
        delay = 3
        for attempt in range(6):
            r = self.http.request(method, url, timeout=getattr(self, "timeout", 120), **kw)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            r.encoding = "utf-8"
            if r.status_code >= 400:
                raise RuntimeError(f"Chimege {method} {url}: HTTP {r.status_code} {r.text[:300]}")
            try:
                return r.json()
            except ValueError:
                return r.text.strip()

    @staticmethod
    def _text(j):
        for k in ("transcription", "text", "result", "transcript"):
            if isinstance(j, dict) and isinstance(j.get(k), str):
                return j[k]
        return None

    @staticmethod
    def _done(j):
        if not isinstance(j, dict):
            return False
        if "done" in j:
            return bool(j["done"])
        st = str(j.get("status", "")).lower()
        return st in ("done", "finished", "completed", "success", "complete")

    def transcribe(self, audio):
        import io
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, audio, SR, format="WAV", subtype="PCM_16")
        j = self._call("POST", self.up_url, data=buf.getvalue(),
                       headers={"Content-Type": "application/octet-stream"})
        self.jobs += 1
        if self._done(j) and self._text(j) is not None:          # answered directly
            return " ".join(self._text(j).split())
        uuid = (j.get("uuid") or j.get("id") or j.get("UUID")) if isinstance(j, dict) else str(j).strip('"')
        if not uuid:
            raise RuntimeError(f"Chimege upload: no job id in response {str(j)[:200]}")
        wait, t0 = 1.0, time.perf_counter()
        while True:
            time.sleep(wait)
            j = self._call("GET", self.poll_url, headers={"UUID": uuid})
            if self._done(j):
                return " ".join((self._text(j) or "").split())
            if isinstance(j, dict) and str(j.get("status", "")).lower() in ("failed", "error"):
                raise RuntimeError(f"Chimege job {uuid} failed: {str(j)[:200]}")
            if time.perf_counter() - t0 > getattr(self, "max_wait", 900):
                raise RuntimeError(f"Chimege job {uuid} not done after 15 min: {str(j)[:200]}")
            wait = min(wait * 1.5, 5.0)


class OpenAIBackend:
    """OpenAI /v1/audio/transcriptions (gpt-transcribe). Whole clip per request, language hint "mn".
    Needs OPENAI_API_KEY (API account with prepaid credit; the free tier can't use it)."""
    skip_warmup = True
    URL = "https://api.openai.com/v1/audio/transcriptions"

    def __init__(self, cfg, args):
        import os
        import requests
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise SystemExit("Set OPENAI_API_KEY")
        t0 = time.perf_counter()
        self.http = requests.Session()
        self.http.headers["Authorization"] = f"Bearer {key}"
        self.model = cfg["id"]
        self.use_lang = True
        self.load_s = time.perf_counter() - t0
        self.precision, self.accel = "—", "API"
        self.requests = 0

    @property
    def note(self):
        return (f"OpenAI {self.model}, /v1/audio/transcriptions, "
                f"{'language=mn' if self.use_lang else 'auto language'}, whole clip per request, "
                f"{self.requests} requests; хугацаанд сүлжээний саатал орсон")

    def transcribe(self, audio):
        import io
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, audio, SR, format="WAV", subtype="PCM_16")
        wav = buf.getvalue()
        delay = 3
        for attempt in range(7):
            data = {"model": self.model, "response_format": "json"}
            if self.use_lang:
                data["language"] = "mn"
            r = self.http.post(self.URL, files={"file": ("clip.wav", wav, "audio/wav")}, data=data, timeout=120)
            if r.status_code == 400 and self.use_lang and "language" in r.text.lower():
                self.use_lang = False                 # model doesn't take the language hint: retry without
                continue
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 6:
                if "insufficient_quota" in r.text:
                    raise SystemExit("OpenAI: insufficient_quota - add credit (Billing -> Add to credit balance)")
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"OpenAI HTTP {r.status_code}: {r.text[:300]}")
            self.requests += 1
            return " ".join(str(r.json().get("text", "")).split())
        raise RuntimeError("OpenAI: too many retries")


BACKENDS = {"whisper": WhisperBackend, "mms": MMSBackend,
            "omni_ctc": OmniCTCBackend, "omni_llm": OmniLLMBackend, "gemini": GeminiBackend,
            "gemini_live": GeminiLiveBackend, "speechmatics": SpeechmaticsBackend, "chimege": ChimegeBackend,
            "chimege_long": ChimegeLongBackend, "openai": OpenAIBackend}


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def load_timings(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return {r["file"]: r for r in csv.DictReader(fh)}


def save_csv(path: Path, rows: list, cols: list, append=False):
    new = not path.exists() or not append
    with path.open("a" if append else "w", encoding="utf-8-sig" if new else "utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--refs-dir", default="", help="reference <clip>.txt files ('' = no scoring)")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--limit", type=int, default=0, help="only the first N clips")
    p.add_argument("--overwrite", action="store_true", help="redo clips that already have a transcript")
    p.add_argument("--beams", type=int, default=4, help="Whisper-type models only")
    p.add_argument("--batch", type=int, default=0, help="chunks per forward pass (0 = auto)")
    p.add_argument("--chunk", type=float, nargs=2, default=None, metavar=("MIN", "MAX"))
    p.add_argument("--omni-dir", default="", help="extracted sherpa-onnx Omnilingual CTC folder")
    p.add_argument("--lm", default="", help="KenLM folder from build_lm.py (CTC models only)")
    p.add_argument("--lm-alpha", type=float, default=0.5, help="LM weight")
    p.add_argument("--lm-beta", type=float, default=1.0, help="word insertion bonus")
    p.add_argument("--lm-beam", type=int, default=64)
    p.add_argument("--tag", default="", help="suffix for the output folder, e.g. b1_c6-12 (settings tests)")
    p.add_argument("--live-speed", type=float, default=0,
                   help="gemini-3.5-transcribe-live: stream at N x real time (0 = as fast as possible)")
    p.add_argument("--sm-url", default="https://asr.api.speechmatics.com/v2",
                   help="Speechmatics batch endpoint (EU default; US: https://us1.asr.api.speechmatics.com/v2)")
    p.add_argument("--sm-operating-point", default="enhanced", choices=["standard", "enhanced"],
                   help="Speechmatics accuracy level")
    p.add_argument("--chimege-url", default="https://api.chimege.com/v1.2/transcribe",
                   help="Chimege speech-to-text endpoint (check console.chimege.com docs)")
    p.add_argument("--chimege-long-url", default="https://api.chimege.com/v1.2/stt-long",
                   help="Chimege long-audio upload endpoint")
    p.add_argument("--chimege-poll-url", default="https://api.chimege.com/v1.2/stt-long-transcript",
                   help="Chimege long-audio result endpoint (job id sent in the UUID header)")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--device-id", default="")
    p.add_argument("--run-id", default="")
    p.add_argument("--tester", default="")
    p.add_argument("--test-set", default="mn-yt-spont-120-v1")
    args = p.parse_args()

    cfg = MODELS[args.model]
    name = args.model + ("+lm" if args.lm else "") + (f"_{args.tag}" if args.tag else "")
    if args.lm and (cfg["arch"] != "CTC" or cfg["family"] == "omni_ctc"):
        raise SystemExit(f"--lm works with mms-1b-all and omni-ctc-300m-v2/1b/3b, not {args.model}")
    out = Path(args.out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    exts = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".webm"}
    files = sorted(f for f in Path(args.audio_dir).iterdir() if f.suffix.lower() in exts)
    files = files[: args.limit] if args.limit else files
    todo = [f for f in files if args.overwrite or not (out / f"{f.stem}.txt").exists()]
    print(f"{name}: {len(files)} clips, {len(todo)} to transcribe")

    timings = load_timings(out / "timings.csv")
    backend = None
    if todo:
        print(f"Loading {cfg['id']}...")
        backend = BACKENDS[cfg["family"]](cfg, args)
        print(f"  loaded in {backend.load_s:.1f}s ({backend.accel}, {backend.precision})")
        if not args.no_warmup and not getattr(backend, "skip_warmup", False):
            backend.transcribe(load_audio(todo[0])[: WARMUP_S * SR])
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except ImportError:
                pass

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    for i, f in enumerate(todo, 1):
        try:
            audio = load_audio(f)
            text, secs = timed(backend.transcribe, audio)
            if getattr(backend, "measured_s", None) is not None:   # backend's own timing (e.g. Live API)
                secs, backend.measured_s = backend.measured_s, None
            if text and sum(text.count(ch) for ch in "ÐÑÒÓ") > 0.2 * len(text):   # UTF-8 read as Latin-1
                raise RuntimeError("output looks like garbled encoding (Ð/Ñ characters) - not saved; "
                                   f"first chars: {text[:40]!r}")
            write(out / f"{f.stem}.txt", text)
            audio_s = len(audio) / SR
            timings[f.stem] = {"file": f.stem, "audio_s": round(audio_s, 3), "seconds": round(secs, 3),
                               "device_id": args.device_id, "run": stamp}
            print(f"[{i}/{len(todo)}] {f.name}  {secs:.1f}s  RTF {secs / audio_s:.3f}", flush=True)
        except Exception as e:  # keep going
            print(f"[{i}/{len(todo)}] {f.name}  [error] {type(e).__name__}: {e}", flush=True)
        if i % 10 == 0 or i == len(todo):
            save_csv(out / "timings.csv", list(timings.values()),
                     ["file", "audio_s", "seconds", "device_id", "run"])

    # Scoring
    cer_wer, rows = None, []
    if args.refs_dir and Path(args.refs_dir).is_dir():
        for f in files:
            ref, hyp = read(Path(args.refs_dir) / f"{f.stem}.txt"), read(out / f"{f.stem}.txt")
            if ref and hyp is not None:
                c, w = score(ref, hyp)
                rows.append({"file": f.stem, "cer": round(c, 4), "wer": round(w, 4)})
        if rows:
            save_csv(out / "results.csv", rows, ["file", "cer", "wer"])
            cer_wer = (float(np.mean([r["cer"] for r in rows])), float(np.mean([r["wer"] for r in rows])))
            print(f"\n{name}: CER {cer_wer[0]:.2%}  WER {cer_wer[1]:.2%}  ({len(rows)} clips)")

    # Summary row (only timings from this run's clips)
    per = [(float(timings[f.stem]["seconds"]), float(timings[f.stem]["audio_s"]))
           for f in files if f.stem in timings]
    if not per or backend is None:
        print("No new timings in this run (use --overwrite for a full timing run).")
        return
    st = speed_stats(per)
    vram = peak_vram_gb() if backend.accel == "GPU" else None
    mem = vram if vram is not None else peak_ram_gb()
    chunk = args.chunk or cfg["chunk"]
    row = {
        "Run ID": next_run_id(args.run_id, 0), "Огноо": datetime.now().strftime("%Y-%m-%d"),
        "Загвар": cfg["id"] + (" + KenLM" if args.lm else ""), "Архитектур": cfg["arch"], "Төхөөрөмж": args.device_id,
        "CER (%)": round(cer_wer[0] * 100, 2) if cer_wer else "",
        "WER (%)": round(cer_wer[1] * 100, 2) if cer_wer else "",
        "RTF": round(st["rtf"], 4), "Сек / клип": round(st["mean_s"], 2),
        "Хурдасгуур": backend.accel, "Нарийвчлал": backend.precision,
        "Chunk (сек)": f"{chunk[0]:g}–{chunk[1]:g}" if chunk else "бүтэн клип",
        "Beam": args.beams if cfg["family"] == "whisper" else "—",
        "Тест өгөгдөл": args.test_set, "Клипийн тоо": st["clips"],
        "Аудио нийт (сек)": round(st["audio_s"], 1), "Боловсруулалт нийт (сек)": round(st["proc_s"], 1),
        "Ачаалах хугацаа (сек)": round(backend.load_s, 1), "p90 (сек/клип)": round(st["p90_s"], 2),
        "Санах ой оргил (GB)": round(mem, 2) if mem else "", "Git commit": git_commit(),
        "Тестлэгч": args.tester,
        "Тэмдэглэл": (f"median {st['median_s']:.2f} сек/клип; {backend.note}; "
                      f"санах ой: {'GPU VRAM' if vram is not None else 'процессын нийт RAM'}; {hardware_note()}"),
    }
    save_csv(Path(args.out_dir) / "run_summary.csv", [row], SUMMARY_COLS, append=True)
    print(f"RTF {row['RTF']}  {row['Сек / клип']} сек/клип  p90 {row['p90 (сек/клип)']}  "
          f"load {row['Ачаалах хугацаа (сек)']}s  → {Path(args.out_dir) / 'run_summary.csv'}")


if __name__ == "__main__":
    main()
