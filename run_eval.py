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

    def transcribe(self, audio):
        out = []
        for seg in segments(audio, self.chunk):
            inputs = self.proc(seg, sampling_rate=SR, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                logits = self.model(**inputs).logits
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
    """Meta Omnilingual LLM-ASR (pip install omnilingual-asr). Max 40 s per input."""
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
        self.note = f"lang={self.lang}, batch {self.batch}"

    def transcribe(self, audio):
        segs = [{"waveform": self.torch.from_numpy(np.ascontiguousarray(s)), "sample_rate": SR}
                for s in segments(audio, self.chunk)]
        texts = self.pipe.transcribe(segs, lang=[self.lang] * len(segs), batch_size=self.batch)
        return "\n".join(t.strip() for t in texts if t and t.strip())


BACKENDS = {"whisper": WhisperBackend, "mms": MMSBackend,
            "omni_ctc": OmniCTCBackend, "omni_llm": OmniLLMBackend}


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
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--device-id", default="")
    p.add_argument("--run-id", default="")
    p.add_argument("--tester", default="")
    p.add_argument("--test-set", default="mn-yt-spont-120-v1")
    args = p.parse_args()

    cfg = MODELS[args.model]
    out = Path(args.out_dir) / args.model
    out.mkdir(parents=True, exist_ok=True)
    exts = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".webm"}
    files = sorted(f for f in Path(args.audio_dir).iterdir() if f.suffix.lower() in exts)
    files = files[: args.limit] if args.limit else files
    todo = [f for f in files if args.overwrite or not (out / f"{f.stem}.txt").exists()]
    print(f"{args.model}: {len(files)} clips, {len(todo)} to transcribe")

    timings = load_timings(out / "timings.csv")
    backend = None
    if todo:
        print(f"Loading {cfg['id']}...")
        backend = BACKENDS[cfg["family"]](cfg, args)
        print(f"  loaded in {backend.load_s:.1f}s ({backend.accel}, {backend.precision})")
        if not args.no_warmup:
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
            print(f"\n{args.model}: CER {cer_wer[0]:.2%}  WER {cer_wer[1]:.2%}  ({len(rows)} clips)")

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
        "Загвар": cfg["id"], "Архитектур": cfg["arch"], "Төхөөрөмж": args.device_id,
        "CER (%)": round(cer_wer[0] * 100, 2) if cer_wer else "",
        "WER (%)": round(cer_wer[1] * 100, 2) if cer_wer else "",
        "RTF": round(st["rtf"], 4), "Сек / клип": round(st["mean_s"], 2),
        "Хурдасгуур": backend.accel, "Нарийвчлал": backend.precision,
        "Chunk (сек)": f"{chunk[0]:g}–{chunk[1]:g}",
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
