"""
Mongolian ASR pipeline: BuzzASR + Omnilingual CTC -> LLM correction.

For every audio file:
  1. prepare audio      16 kHz mono, loudness-normalised
  2. ASR model 1        BuzzASR/mongolian (Whisper large-v3 fine-tune), chunked at quiet points
  3. ASR model 2        Omnilingual CTC 300M int8 (sherpa-onnx), chunked at quiet points
  4. LLM correction     both transcripts + prompts/correction_prompt.md -> Claude -> final text
                        (default: via the `claude` CLI on your Claude Pro/Max plan, no API cost)
  5. (optional) scoring if a reference transcript with the same name exists, the CER/WER
                        of each stage is written to outputs/results.csv
  6. speed metrics      per-file processing time of every stage, model load time, RTF,
                        seconds per clip (mean / median / p90) and peak memory

Outputs (one .txt per audio file in each folder):
  outputs/buzzasr/      transcript from model 1
  outputs/omnilingual/  transcript from model 2
  outputs/llm/          corrected transcript from the LLM
  outputs/results.csv   per-file CER/WER (only when references are found)
  outputs/timings.csv   per-file, per-stage processing time (kept across re-runs)
  outputs/run_summary.csv  one row per stage per run, in the same columns as the
                        "Туршилтууд" results sheet (appended on every run)

How speed is measured (same rules for every model):
  - model loading is timed separately and NOT included in processing time
  - each ASR model does one untimed warm-up on 5 s of audio before timing starts
  - on GPU, torch.cuda.synchronize() is called before reading the clock
  - processing time = chunking + inference for that stage (audio loading/normalising
    is timed once per file as "prep" and added only to the pipeline total)
  - RTF = processing time / audio duration; sec/clip = processing time / number of clips
  - LLM: time per call; calls run in parallel, so the LLM step's wall time is also reported

Already-finished steps are skipped on re-run (use --overwrite to redo them).
Speed is only measured for stages that actually ran, so use --overwrite for a full timing run.

Setup (inside the mn-asr virtualenv):
  pip install torch transformers librosa soundfile numpy sherpa-onnx
  Claude Code installed and logged in with your Claude account (`claude`, then /login)
  Only for --llm-backend api: pip install anthropic, and set ANTHROPIC_API_KEY

Examples:
  python main.py                                   # all mp3s in ../youtube-data/audio-files
  python main.py clip1.mp3 clip2.mp3
  python main.py --audio-dir some/folder --skip-llm
  python main.py --only llm                        # re-run just the LLM step on existing ASR outputs
  python main.py --overwrite --device-id D01       # full timing run, tagged with the device ID
"""

import argparse
import csv
import os
import platform
import re
import subprocess
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_AUDIO_DIR = HERE.parent / "youtube-data" / "audio-files"
DEFAULT_REFS_DIR = HERE.parent / "youtube-data" / "audio-subtitles"
DEFAULT_OMNI_DIR = (HERE / "ASR-models" / "OmnilingualCTC"
                    / "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12")
DEFAULT_PROMPT = HERE / "prompts" / "correction_prompt.md"
OUT_DIR = HERE / "outputs"
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".webm"}
SR = 16000
STAGES = ("buzzasr", "omnilingual", "llm")
WARMUP_S = 5

# Column names of the "Туршилтууд" sheet, so run_summary.csv can be pasted straight in.
SUMMARY_COLS = [
    "Run ID", "Огноо", "Загвар", "Архитектур", "Төхөөрөмж", "CER (%)", "WER (%)", "RTF",
    "Сек / клип", "Хурдасгуур", "Нарийвчлал", "Chunk (сек)", "Beam", "Тест өгөгдөл",
    "Клипийн тоо", "Аудио нийт (сек)", "Боловсруулалт нийт (сек)", "Ачаалах хугацаа (сек)",
    "p90 (сек/клип)", "Санах ой оргил (GB)", "Git commit", "Тестлэгч", "Тэмдэглэл",
]


# --------------------------------------------------------------------------- #
# Timing / environment helpers
# --------------------------------------------------------------------------- #
def cuda_sync() -> None:
    """Wait for queued GPU work, so the clock measures real compute time."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def timed(fn, *args, **kwargs):
    """Run fn and return (result, seconds), with GPU synchronisation around it."""
    cuda_sync()
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    cuda_sync()
    return result, time.perf_counter() - t0


def peak_ram_gb() -> float | None:
    """Peak RAM of this Python process so far (whole process, all models)."""
    try:
        import psutil
        mem = psutil.Process().memory_info()
        peak = getattr(mem, "peak_wset", None)  # Windows
        if peak:
            return peak / 1e9
    except ImportError:
        pass
    try:
        import resource  # Linux / macOS
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / (1e9 if sys.platform == "darwin" else 1e6)
    except ImportError:
        return None


def peak_vram_gb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e9
    except ImportError:
        pass
    return None


def git_commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                           capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=HERE,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (r.stdout.strip() + ("-dirty" if dirty else "")) if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def hardware_note() -> str:
    cpu = platform.processor() or platform.machine()
    note = f"{platform.system()} {platform.release()}, CPU: {cpu}, {os.cpu_count()} threads"
    try:
        import torch
        if torch.cuda.is_available():
            note += f", GPU: {torch.cuda.get_device_name(0)}"
    except ImportError:
        pass
    return note


# --------------------------------------------------------------------------- #
# Audio preparation
# --------------------------------------------------------------------------- #
def load_audio(path: Path, target_dbfs: float = -20.0) -> np.ndarray:
    """Load any format as 16 kHz mono float32 and normalise loudness (RMS)."""
    import librosa

    audio, _ = librosa.load(str(path), sr=SR, mono=True)
    audio = audio.astype(np.float32)
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    if rms > 1e-6:
        audio *= 10 ** (target_dbfs / 20) / rms
        peak = float(np.max(np.abs(audio)))
        if peak > 0.99:  # never clip
            audio *= 0.99 / peak
    return audio


def find_cuts(audio: np.ndarray, min_s: float, max_s: float) -> list[int]:
    """Split points at the quietest 50 ms frame between min_s and max_s, so words aren't cut."""
    frame = SR // 20
    cuts, pos = [0], 0
    while len(audio) - pos > max_s * SR:
        lo, hi = pos + int(min_s * SR), pos + int(max_s * SR)
        energy = [np.mean(audio[j:j + frame] ** 2) for j in range(lo, hi, frame)]
        pos = lo + int(np.argmin(energy)) * frame + frame // 2
        cuts.append(pos)
    cuts.append(len(audio))
    return cuts


# --------------------------------------------------------------------------- #
# ASR model 1: BuzzASR (Whisper)
# --------------------------------------------------------------------------- #
class BuzzASR:
    def __init__(self, model_id: str, beams: int, min_s: float, max_s: float):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.precision = "fp16" if self.device == "cuda" else "fp32"
        print(f"Loading BuzzASR ({model_id}) on {self.device}...")
        cuda_sync()
        t0 = time.perf_counter()
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, dtype=self.dtype).to(self.device).eval()
        self.proc = WhisperProcessor.from_pretrained(model_id)
        cuda_sync()
        self.load_s = time.perf_counter() - t0
        print(f"  loaded in {self.load_s:.1f}s")
        self.beams, self.min_s, self.max_s = beams, min_s, max_s

    def warm_up(self, audio: np.ndarray) -> None:
        self.transcribe(audio[: WARMUP_S * SR])
        if self.device == "cuda":  # peak VRAM should reflect the timed run only
            self.torch.cuda.reset_peak_memory_stats()

    def transcribe(self, audio: np.ndarray) -> str:
        cuts = find_cuts(audio, self.min_s, self.max_s)
        parts = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            feats = self.proc(audio[a:b], sampling_rate=SR, return_tensors="pt") \
                .input_features.to(self.device, self.dtype)
            with self.torch.no_grad():
                ids = self.model.generate(
                    feats,
                    num_beams=self.beams,
                    no_repeat_ngram_size=0,   # explicitly off (overrides model default)
                    repetition_penalty=1.0,
                )
            parts.append(self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip())
        return "\n".join(p for p in parts if p)


# --------------------------------------------------------------------------- #
# ASR model 2: Omnilingual CTC (sherpa-onnx)
# --------------------------------------------------------------------------- #
class OmnilingualCTC:
    def __init__(self, model_dir: Path, min_s: float, max_s: float):
        import sherpa_onnx

        model, tokens = model_dir / "model.int8.onnx", model_dir / "tokens.txt"
        for p in (model, tokens):
            if not p.exists():
                sys.exit(f"Omnilingual model file not found: {p}\nUse --omni-dir to point at it.")
        threads = max(1, (os.cpu_count() or 2) - 1)
        print(f"Loading Omnilingual CTC ({threads} threads)...")
        t0 = time.perf_counter()
        self.rec = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
            model=str(model), tokens=str(tokens), num_threads=threads)
        self.load_s = time.perf_counter() - t0
        print(f"  loaded in {self.load_s:.1f}s")
        self.min_s, self.max_s = min_s, max_s
        self.precision, self.threads = "int8", threads

    def warm_up(self, audio: np.ndarray) -> None:
        self.transcribe(audio[: WARMUP_S * SR])

    def transcribe(self, audio: np.ndarray) -> str:
        cuts = find_cuts(audio, self.min_s, self.max_s)
        parts = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            stream = self.rec.create_stream()
            stream.accept_waveform(SR, audio[a:b])
            self.rec.decode_stream(stream)
            parts.append(stream.result.text.strip())
        return "\n".join(p for p in parts if p)


# --------------------------------------------------------------------------- #
# LLM correction (Claude)
# --------------------------------------------------------------------------- #
def build_user_message(buzz_text: str, omni_text: str) -> str:
    return (
        "<transcript_a model=\"BuzzASR\">\n" + (buzz_text or "(empty)") + "\n</transcript_a>\n\n"
        "<transcript_b model=\"Omnilingual CTC\">\n" + (omni_text or "(empty)") + "\n</transcript_b>"
    )


def extract_transcript(text: str) -> str:
    m = re.search(r"<transcript>(.*?)</transcript>", text, re.S)
    return (m.group(1) if m else text).strip()


class ClaudeCodeCorrector:
    """Calls the Claude Code CLI (`claude -p`), so usage counts against your
    Claude Pro/Max subscription instead of paid API credits."""

    def __init__(self, prompt_path: Path, model: str, effort: str, timeout: int):
        import shutil
        import tempfile

        self.exe = shutil.which("claude")
        if not self.exe:
            sys.exit("The `claude` command (Claude Code) was not found on PATH.")
        self.system = read_prompt(prompt_path)
        self.model, self.effort, self.timeout = model, effort, timeout
        # Run from an empty folder so no CLAUDE.md / project context is loaded.
        self.cwd = tempfile.mkdtemp(prefix="asr_llm_")
        # Without ANTHROPIC_API_KEY, Claude Code uses your claude.ai login (subscription).
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}

    def correct(self, buzz_text: str, omni_text: str) -> str:
        import json
        import subprocess

        cmd = [self.exe, "-p",
               "--system-prompt", self.system,
               "--tools", "",                  # pure text task: no file/shell access
               "--output-format", "json",
               "--no-session-persistence",
               "--strict-mcp-config"]          # don't start any MCP servers
        if self.model:
            cmd += ["--model", self.model]
        if self.effort:
            cmd += ["--effort", self.effort]
        r = subprocess.run(cmd, input=build_user_message(buzz_text, omni_text),
                           capture_output=True, text=True, encoding="utf-8",
                           cwd=self.cwd, env=self.env, timeout=self.timeout)
        try:
            out = json.loads(r.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"claude exited with code {r.returncode}: "
                               f"{(r.stderr or r.stdout).strip()[:500]}")
        if out.get("is_error") or r.returncode != 0:
            raise RuntimeError(f"claude reported an error: {str(out.get('result'))[:500]}")
        return extract_transcript(out.get("result", ""))


class APICorrector:
    """Calls the Anthropic API directly (billed per token; needs ANTHROPIC_API_KEY)."""

    def __init__(self, prompt_path: Path, model: str, effort: str, timeout: int):
        import anthropic

        self.client = anthropic.Anthropic(timeout=timeout)  # reads ANTHROPIC_API_KEY
        self.system = read_prompt(prompt_path)
        self.model, self.effort = model or "claude-opus-5-5", effort or "medium"

    def correct(self, buzz_text: str, omni_text: str) -> str:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            # The prompt is identical for every file, so cache it.
            system=[{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": build_user_message(buzz_text, omni_text)}],
            output_config={"effort": self.effort},
            # If a safety classifier declines, retry on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise RuntimeError(f"LLM declined the request (request id {response._request_id})")
        if response.stop_reason == "max_tokens":
            raise RuntimeError("LLM output was cut off (max_tokens reached)")
        return extract_transcript("".join(b.text for b in response.content if b.type == "text"))


def read_prompt(path: Path) -> str:
    if not path.exists():
        sys.exit(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


# --------------------------------------------------------------------------- #
# Scoring (CER / WER against a reference transcript)
# --------------------------------------------------------------------------- #
# Pure hesitation sounds, removed from both reference and hypothesis before scoring
# (the rule written on the "Тайлбар" sheet). Discourse markers such as "за", "тэгээд"
# and "шүү" are kept. Edit this set if your reference transcripts follow another rule.
FILLERS = {"аан", "ааан", "ээ", "эээ", "өө", "өөө", "мм", "ммм"}


def normalize(text: str) -> str:
    """Lowercase, drop punctuation, bracketed annotations and fillers, collapse whitespace."""
    text = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text)
    text = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text)
    return " ".join(w for w in text.split() if w not in FILLERS)


def edit_distance(ref: list, hyp: list) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def score(ref: str, hyp: str) -> tuple[float, float]:
    ref_n, hyp_n = normalize(ref), normalize(hyp)
    ref_w, ref_c = ref_n.split(), list(ref_n.replace(" ", ""))
    wer = edit_distance(ref_w, hyp_n.split()) / max(len(ref_w), 1)
    cer = edit_distance(ref_c, list(hyp_n.replace(" ", ""))) / max(len(ref_c), 1)
    return cer, wer


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def collect_audio(args) -> list[Path]:
    if args.files:
        files = [Path(f) for f in args.files]
    else:
        d = Path(args.audio_dir)
        if not d.is_dir():
            sys.exit(f"Audio folder not found: {d}")
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in AUDIO_EXTS)
    missing = [f for f in files if not f.exists()]
    if missing:
        sys.exit(f"File not found: {missing[0]}")
    return files[: args.limit] if args.limit else files


def read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8", errors="replace").strip() if path.exists() else None


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def main():
    if hasattr(sys.stdout, "reconfigure"):  # Cyrillic output on Windows consoles
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(description="BuzzASR + Omnilingual CTC -> LLM-corrected Mongolian transcripts.")
    p.add_argument("files", nargs="*", help="audio files (default: every audio file in --audio-dir)")
    p.add_argument("--audio-dir", default=str(DEFAULT_AUDIO_DIR))
    p.add_argument("--refs-dir", default=str(DEFAULT_REFS_DIR),
                   help="folder with reference <name>.txt transcripts for scoring ('' to disable)")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--limit", type=int, default=0, help="process only the first N files")
    p.add_argument("--only", choices=STAGES, action="append",
                   help="run only these stages (repeatable); default: all")
    p.add_argument("--skip-llm", action="store_true", help="run the two ASR models only")
    p.add_argument("--overwrite", action="store_true", help="redo stages whose output already exists")
    p.add_argument("--score-only", action="store_true",
                   help="run no models, just score the transcripts that already exist")
    # BuzzASR
    p.add_argument("--buzz-model", default="BuzzASR/mongolian", help="Hugging Face id or local folder")
    p.add_argument("--buzz-beams", type=int, default=4)
    p.add_argument("--buzz-chunk", type=float, nargs=2, default=(6, 12), metavar=("MIN", "MAX"),
                   help="BuzzASR chunk length range in seconds (default 6 12)")
    # Omnilingual
    p.add_argument("--omni-dir", default=str(DEFAULT_OMNI_DIR))
    p.add_argument("--omni-chunk", type=float, nargs=2, default=(15, 25), metavar=("MIN", "MAX"),
                   help="Omnilingual chunk length range in seconds (default 15 25)")
    # LLM
    p.add_argument("--prompt", default=str(DEFAULT_PROMPT), help="system prompt file for the LLM")
    p.add_argument("--llm-backend", default="claude-code", choices=["claude-code", "api"],
                   help="claude-code: use your Claude Pro/Max login via the `claude` CLI (default); "
                        "api: Anthropic API, billed per token, needs ANTHROPIC_API_KEY")
    p.add_argument("--llm-model", default="",
                   help="model name or alias, e.g. opus, sonnet, haiku "
                        "(default: Claude Code's default model; claude-opus-5-5 for the API)")
    p.add_argument("--llm-effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--llm-timeout", type=int, default=300, help="seconds to wait per LLM call")
    p.add_argument("--llm-workers", type=int, default=4,
                   help="LLM calls to run in parallel (default 4; 1 = one at a time)")
    # Run metadata for run_summary.csv (matches the results sheet)
    p.add_argument("--device-id", default="", help="device ID from the Төхөөрөмжүүд sheet, e.g. D01")
    p.add_argument("--run-id", default="", help="first Run ID of this run, e.g. R004 (stages get R004, R005, ...)")
    p.add_argument("--tester", default="", help="who ran the test")
    p.add_argument("--test-set", default="", help="name of the test set, e.g. '120 клип / 24 бичлэг'")
    p.add_argument("--no-warmup", action="store_true", help="skip the untimed warm-up run")
    args = p.parse_args()

    stages = set(args.only or STAGES)
    if args.score_only:
        stages = set()
    if args.skip_llm:
        stages.discard("llm")
    out = Path(args.out_dir)
    dirs = {s: out / s for s in STAGES}
    files = collect_audio(args)
    print(f"{len(files)} audio files, stages: {', '.join(s for s in STAGES if s in stages)}\n")
    if not files:
        return

    def todo(stage: str, name: str) -> bool:
        return stage in stages and (args.overwrite or not (dirs[stage] / f"{name}.txt").exists())

    # Load each model only if some file actually needs it.
    names = [f.stem for f in files]
    buzz = (BuzzASR(args.buzz_model, args.buzz_beams, *args.buzz_chunk)
            if any(todo("buzzasr", n) for n in names) else None)
    omni = (OmnilingualCTC(Path(args.omni_dir), *args.omni_chunk)
            if any(todo("omnilingual", n) for n in names) else None)
    corrector = ClaudeCodeCorrector if args.llm_backend == "claude-code" else APICorrector
    llm = (corrector(Path(args.prompt), args.llm_model, args.llm_effort, args.llm_timeout)
           if any(todo("llm", n) for n in names) else None)

    # Per-file timings, kept across re-runs: {(file, stage): row}
    timings = load_timings(out / "timings.csv")
    ran = set()  # stages that actually ran in this run
    run_stamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    def record(name: str, stage: str, audio_s: float | None, secs: float) -> None:
        timings[(name, stage)] = {"file": name, "stage": stage,
                                  "audio_s": round(audio_s, 3) if audio_s else "",
                                  "seconds": round(secs, 3), "device_id": args.device_id,
                                  "run": run_stamp}
        ran.add(stage)

    # Untimed warm-up on the first file, so first-call overhead isn't counted.
    if (buzz or omni) and not args.no_warmup:
        print("Warm-up (not timed)...")
        first_audio = load_audio(files[0])
        for model in (buzz, omni):
            if model:
                model.warm_up(first_audio)

    # ASR models run one file at a time (they already use all CPU/GPU).
    if buzz or omni:
        for i, f in enumerate(files, 1):
            name = f.stem
            if not (todo("buzzasr", name) or todo("omnilingual", name)):
                continue
            print(f"[{i}/{len(files)}] {f.name}")
            try:
                audio, prep_s = timed(load_audio, f)
                audio_s = len(audio) / SR
                record(name, "prep", audio_s, prep_s)
                for stage, model in (("buzzasr", buzz), ("omnilingual", omni)):
                    if todo(stage, name):
                        text, secs = timed(model.transcribe, audio)
                        write(dirs[stage] / f"{name}.txt", text)
                        record(name, stage, audio_s, secs)
                        print(f"  {stage:<12} done ({secs:.1f}s, RTF {secs / audio_s:.3f})")
            except Exception as e:  # keep going with the next file
                print(f"  [error] {type(e).__name__}: {e}")
        save_timings(out / "timings.csv", timings)

    # LLM calls mostly wait on the network, so run several at once.
    llm_names = [n for n in names if todo("llm", n)]
    llm_wall_s = None
    if llm and llm_names:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def run_llm(name: str) -> str:
            buzz_text = read(dirs["buzzasr"] / f"{name}.txt")
            omni_text = read(dirs["omnilingual"] / f"{name}.txt")
            if buzz_text is None or omni_text is None:
                return "skipped (needs both ASR transcripts first)"
            text, secs = timed(llm.correct, buzz_text, omni_text)
            write(dirs["llm"] / f"{name}.txt", text)
            prev_audio = timings.get((name, "prep"), {}).get("audio_s")
            record(name, "llm", float(prev_audio) if prev_audio not in (None, "") else None, secs)
            return f"done ({secs:.1f}s)"

        workers = max(1, args.llm_workers)
        print(f"\nLLM correction: {len(llm_names)} files, {workers} at a time")
        t_wall = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_llm, n): n for n in llm_names}
            for i, fut in enumerate(as_completed(futures), 1):
                name = futures[fut]
                try:
                    msg = fut.result()
                except Exception as e:  # keep going with the other files
                    msg = f"[error] {type(e).__name__}: {e}"
                print(f"[{i}/{len(llm_names)}] {name}  llm {msg}", flush=True)
        llm_wall_s = time.perf_counter() - t_wall
        save_timings(out / "timings.csv", timings)

    # Score everything that has a reference transcript.
    means = {}  # stage -> (mean CER, mean WER), used in run_summary.csv
    if args.refs_dir and Path(args.refs_dir).is_dir():
        rows = []
        for name in names:
            ref = read(Path(args.refs_dir) / f"{name}.txt")
            if not ref:
                continue
            row = {"file": name}
            for s in STAGES:
                hyp = read(dirs[s] / f"{name}.txt")
                if hyp is not None:
                    row[f"{s}_cer"], row[f"{s}_wer"] = (round(x, 4) for x in score(ref, hyp))
            rows.append(row)
        if rows:
            cols = ["file"] + [f"{s}_{m}" for s in STAGES for m in ("cer", "wer")]
            with (out / "results.csv").open("w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
            print(f"\nScores vs. reference ({len(rows)} files), mean:")
            for s in STAGES:
                vals = [(r[f"{s}_cer"], r[f"{s}_wer"]) for r in rows if f"{s}_cer" in r]
                if vals:
                    cer, wer = np.mean(vals, axis=0)
                    means[s] = (float(cer), float(wer))
                    print(f"  {s:<12} CER {cer:6.2%}   WER {wer:6.2%}   ({len(vals)} files)")
            # Fair comparison: only the files every stage has finished.
            full = [r for r in rows if all(f"{s}_cer" in r for s in STAGES)]
            if 0 < len(full) < len(rows):
                print(f"\nSame {len(full)} files for every stage, mean:")
                for s in STAGES:
                    cer, wer = np.mean([(r[f"{s}_cer"], r[f"{s}_wer"]) for r in full], axis=0)
                    print(f"  {s:<12} CER {cer:6.2%}   WER {wer:6.2%}")
            print(f"Per-file scores: {out / 'results.csv'}")

    # Speed metrics + one summary row per stage that ran, in the results-sheet columns.
    if ran - {"prep"}:
        write_summary(args, out, names, timings, ran, means, buzz, omni, llm_wall_s)

    print(f"\nTranscripts: {out}")


# --------------------------------------------------------------------------- #
# Speed metrics and run summary
# --------------------------------------------------------------------------- #
TIMING_COLS = ["file", "stage", "audio_s", "seconds", "device_id", "run"]


def load_timings(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return {(r["file"], r["stage"]): r for r in csv.DictReader(fh)}


def save_timings(path: Path, timings: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TIMING_COLS)
        w.writeheader()
        w.writerows(sorted(timings.values(), key=lambda r: (r["file"], r["stage"])))


def speed_stats(per_file: list[tuple[float, float]]) -> dict:
    """per_file: [(processing seconds, audio seconds)] -> speed metrics."""
    secs = np.array([s for s, _ in per_file], dtype=float)
    audio = np.array([a for _, a in per_file], dtype=float)
    return {"clips": len(secs), "audio_s": audio.sum(), "proc_s": secs.sum(),
            "rtf": secs.sum() / audio.sum() if audio.sum() else None,
            "mean_s": secs.mean(), "median_s": float(np.median(secs)),
            "p90_s": float(np.percentile(secs, 90))}


def next_run_id(run_id: str, k: int) -> str:
    m = re.fullmatch(r"(\D*)(\d+)", run_id or "")
    return f"{m.group(1)}{int(m.group(2)) + k:0{len(m.group(2))}d}" if m else ""


def write_summary(args, out: Path, names, timings, ran, means, buzz, omni, llm_wall_s) -> None:
    def per_file(stage):
        rows = []
        for n in names:
            r = timings.get((n, stage))
            if r and r["seconds"] != "" and r["audio_s"] not in ("", None):
                rows.append((float(r["seconds"]), float(r["audio_s"])))
        return rows

    def fmt(x, nd):
        return "" if x is None else round(x, nd)

    ram = peak_ram_gb()
    vram = peak_vram_gb()
    commit, hw = git_commit(), hardware_note()
    rows = []

    def add(model, arch, stage_for_score, stats, accel, precision, chunk, beam, load_s, mem, note):
        cer_wer = means.get(stage_for_score)
        rows.append({
            "Run ID": next_run_id(args.run_id, len(rows)),
            "Огноо": datetime.now().strftime("%Y-%m-%d"),
            "Загвар": model, "Архитектур": arch, "Төхөөрөмж": args.device_id,
            "CER (%)": fmt(cer_wer and cer_wer[0] * 100, 2),
            "WER (%)": fmt(cer_wer and cer_wer[1] * 100, 2),
            "RTF": fmt(stats["rtf"], 4), "Сек / клип": fmt(stats["mean_s"], 2),
            "Хурдасгуур": accel, "Нарийвчлал": precision, "Chunk (сек)": chunk, "Beam": beam,
            "Тест өгөгдөл": args.test_set, "Клипийн тоо": stats["clips"],
            "Аудио нийт (сек)": fmt(stats["audio_s"], 1),
            "Боловсруулалт нийт (сек)": fmt(stats["proc_s"], 1),
            "Ачаалах хугацаа (сек)": fmt(load_s, 1), "p90 (сек/клип)": fmt(stats["p90_s"], 2),
            "Санах ой оргил (GB)": fmt(mem, 2), "Git commit": commit, "Тестлэгч": args.tester,
            "Тэмдэглэл": f"median {stats['median_s']:.2f} сек/клип; {note}; {hw}",
        })

    print("\nSpeed (processing time only, model loading excluded):")
    if "buzzasr" in ran and (pf := per_file("buzzasr")):
        st = speed_stats(pf)
        gpu = buzz is not None and buzz.device == "cuda"
        add(args.buzz_model, "AED", "buzzasr", st, "GPU" if gpu else "CPU",
            buzz.precision if buzz else "", f"{args.buzz_chunk[0]:g}–{args.buzz_chunk[1]:g}",
            args.buzz_beams, buzz.load_s if buzz else None, vram if gpu else ram,
            "санах ой: GPU VRAM" if gpu else "санах ой: процессын нийт RAM")
    if "omnilingual" in ran and (pf := per_file("omnilingual")):
        st = speed_stats(pf)
        add("Omnilingual CTC 300M", "CTC", "omnilingual", st, "CPU", "int8",
            f"{args.omni_chunk[0]:g}–{args.omni_chunk[1]:g}", "—",
            omni.load_s if omni else None, ram,
            f"{omni.threads if omni else '?'} CPU thread; санах ой: процессын нийт RAM")
    # Pipeline = prep + BuzzASR + Omnilingual + LLM per file (files that have all four).
    if "llm" in ran:
        both = []
        for n in names:
            parts = [timings.get((n, s)) for s in ("prep", "buzzasr", "omnilingual", "llm")]
            if all(parts) and parts[0]["audio_s"] not in ("", None):
                both.append((sum(float(p["seconds"]) for p in parts), float(parts[0]["audio_s"])))
        if both:
            st = speed_stats(both)
            llm_st = speed_stats(per_file("llm")) if per_file("llm") else None
            llm_note = (f"LLM: {llm_st['mean_s']:.1f} сек/клип дундаж" if llm_st else "LLM: —")
            if llm_wall_s:
                llm_note += f", {args.llm_workers} зэрэг ажиллахад нийт {llm_wall_s:.0f} сек"
            model = f"Pipeline (BuzzASR + Omnilingual + LLM: {args.llm_model or 'default'}, {args.llm_backend})"
            add(model, "Pipeline", "llm", st, "GPU" if buzz is not None and buzz.device == "cuda" else "CPU",
                "—", "—", "—", None, None,
                f"дараалсан нийлбэр хугацаа; {llm_note}")

    for r in rows:
        print(f"  {r['Загвар'][:40]:<40} RTF {r['RTF']}  {r['Сек / клип']} сек/клип  "
              f"p90 {r['p90 (сек/клип)']}  load {r['Ачаалах хугацаа (сек)'] or '—'} сек")
    if not rows:
        return
    path = out / "run_summary.csv"
    new = not path.exists()
    with path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_COLS)
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"Run summary (paste into the results sheet): {path}")


if __name__ == "__main__":
    main()
