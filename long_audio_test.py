#!/usr/bin/env python3
r"""
Long-audio test: can a model transcribe a whole video (not 30-second clips) in one go?

1. Downloads the audio of a YouTube video (yt-dlp + ffmpeg) or takes a local file.
2. Converts it to 16 kHz mono WAV and sends the WHOLE recording to the model
   (split at quiet points only if it is bigger than the service limit, default 250 MB ~ 2 h 10 min).
3. Measures: total processing time, RTF, number of requests/parts, estimated cost.
4. Accuracy spot check: the 120-clip test set already has hand-made references for a few clips of
   this video. Each reference is located inside the long transcript (fuzzy alignment) and scored with
   CER/WER - and compared with the same model's clip-by-clip result, if those outputs exist.
   So you see whether accuracy drops when the model gets one long file instead of short clips.

Usage (PowerShell, same environment as run_eval.py; needs yt-dlp + ffmpeg):
  $env:CHIMEGE_TOKEN = "..."
  python long_audio_test.py https://youtu.be/VYBtlGHKEmE --model chimege-long `
      --refs-dir "C:\...\audio-subtitles" --clip-outputs outputs\chimege-long

Local models (e.g. on Kaggle) work the same way; they cut the audio at pauses into their usual chunks
internally (Omnilingual 15-25 s, Whisper 6-12 s), so any length works:
  python long_audio_test.py VYBtlGHKEmE.wav --model omni-llm-3b --refs-dir refs
  python long_audio_test.py VYBtlGHKEmE.wav --model mms-1b-all --lm lm_dir --refs-dir refs

Outputs (in long_test/<video id>/):
  <id>.wav  <model>.txt (full transcript)  report.txt  spot_check.csv
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from main import SR, cuda_sync, hardware_note, normalize, peak_ram_gb, peak_vram_gb, score
from run_eval import MODELS, BACKENDS, segments

PRICE_PER_HOUR = {"chimege-long": (3000, "₮"), "speechmatics": (0.77, "$"), "gpt-transcribe": (0.27, "$"),
                  "gemini-3.8-flash": (0.20, "$")}
API_FAMILIES = {"chimege", "chimege_long", "speechmatics", "openai", "gemini", "gemini_live"}


def download(url, out_dir):
    """yt-dlp best audio -> 16 kHz mono 16-bit WAV. Returns (video_id, wav_path, title)."""
    import yt_dlp
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = {"format": "bestaudio/best", "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
            "quiet": True, "no_warnings": True, "noplaylist": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
        vid = info["id"]
        wav = out_dir / vid / f"{vid}.wav"
        if not wav.exists():
            info = ydl.extract_info(url, download=True)
            raw = Path(ydl.prepare_filename(info))
            wav.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ac", "1", "-ar", str(SR),
                            "-sample_fmt", "s16", str(wav)], check=True)
            raw.unlink(missing_ok=True)
    return vid, wav, info.get("title", "")


def locate(ref_norm, hyp_norm):
    """Best-matching stretch of the long transcript for one reference (word-aligned)."""
    from rapidfuzz import fuzz
    al = fuzz.partial_ratio_alignment(ref_norm, hyp_norm)
    s, e = al.dest_start, al.dest_end
    while s > 0 and hyp_norm[s - 1] != " ":        # extend to whole words
        s -= 1
    while e < len(hyp_norm) and hyp_norm[e] != " ":
        e += 1
    return hyp_norm[s:e].strip(), al.score


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="YouTube URL or local audio file")
    p.add_argument("--model", default="chimege-long", choices=sorted(MODELS))
    p.add_argument("--lm", default="", help="KenLM folder (CTC models only), as in run_eval.py")
    p.add_argument("--lm-alpha", type=float, default=0.5)
    p.add_argument("--lm-beta", type=float, default=1.0)
    p.add_argument("--lm-beam", type=int, default=64)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--beams", type=int, default=4)
    p.add_argument("--chunk", type=float, nargs=2, default=None)
    p.add_argument("--omni-dir", default="")
    p.add_argument("--out", default="long_test")
    p.add_argument("--refs-dir", default="", help="reference .txt folder of the 120-clip test set")
    p.add_argument("--clip-outputs", default="", help="the same model's clip-by-clip outputs (for comparison)")
    p.add_argument("--max-mb", type=float, default=250, help="split if the WAV is bigger than this")
    p.add_argument("--max-part-min", type=float, default=60, help="part length when splitting (minutes)")
    p.add_argument("--chimege-long-url", default="https://api.chimege.com/v1.2/stt-long")
    p.add_argument("--chimege-poll-url", default="https://api.chimege.com/v1.2/stt-long-transcript")
    p.add_argument("--sm-url", default="https://asr.api.speechmatics.com/v2")
    p.add_argument("--sm-operating-point", default="enhanced")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    out_root = Path(args.out)
    if args.source.startswith("http"):
        if not shutil.which("ffmpeg"):
            raise SystemExit("ffmpeg not found on PATH")
        print("Downloading audio ...", flush=True)
        vid, wav, title = download(args.source, out_root)
    else:
        src = Path(args.source)
        vid, title = src.stem, ""
        wav = out_root / vid / f"{vid}.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        if not wav.exists():
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", str(SR),
                            "-sample_fmt", "s16", str(wav)], check=True)
    out = wav.parent
    import soundfile as sf
    audio, sr = sf.read(str(wav), dtype="float32")
    assert sr == SR
    dur = len(audio) / SR
    size_mb = wav.stat().st_size / 1e6
    print(f"{vid}: {dur / 60:.1f} min, WAV {size_mb:.0f} MB  {title}")

    # backend (whole file per request; longer network timeouts for big uploads)
    cfg = MODELS[args.model]
    is_api = cfg["family"] in API_FAMILIES
    name = args.model + ("+lm" if args.lm else "")
    bargs = SimpleNamespace(chimege_long_url=args.chimege_long_url, chimege_poll_url=args.chimege_poll_url,
                            chimege_url="https://api.chimege.com/v1.2/transcribe",
                            sm_url=args.sm_url, sm_operating_point=args.sm_operating_point,
                            beams=args.beams, batch=args.batch, chunk=args.chunk, lm=args.lm,
                            lm_alpha=args.lm_alpha, lm_beta=args.lm_beta, lm_beam=args.lm_beam,
                            live_speed=0, omni_dir=args.omni_dir, out_dir=str(out / "outputs"))
    print(f"Loading {name} ...", flush=True)
    backend = BACKENDS[cfg["family"]](cfg, bargs)
    backend.timeout, backend.max_wait = 1800, 3 * 3600
    if not is_api and not getattr(backend, "skip_warmup", False):
        backend.transcribe(audio[: 5 * SR])          # warm-up, not timed
        cuda_sync()

    if is_api and size_mb > args.max_mb:
        part = args.max_part_min * 60
        parts = segments(audio, (part * 0.8, part))
        print(f"WAV > {args.max_mb:.0f} MB -> {len(parts)} parts of up to {args.max_part_min:.0f} min (cut at pauses)")
    else:
        parts = [audio]
    texts, t0 = [], time.perf_counter()
    for i, seg in enumerate(parts, 1):
        ts = time.perf_counter()
        print(f"  part {i}/{len(parts)} ({len(seg) / SR / 60:.1f} min) uploading + transcribing ...", flush=True)
        texts.append(backend.transcribe(seg))
        cuda_sync()
        print(f"    done in {time.perf_counter() - ts:.0f} s, {len(texts[-1])} characters", flush=True)
    proc = time.perf_counter() - t0
    full = "\n".join(t for t in texts if t)
    (out / f"{name}.txt").write_text(full + "\n", encoding="utf-8")

    price, cur = PRICE_PER_HOUR.get(args.model, (None, ""))
    cost = f"{price * dur / 3600:,.2f} {cur}" if price else ("— (own hardware)" if not is_api else "—")
    mem = peak_vram_gb() if not is_api and cfg["family"] != "omni_ctc" else peak_ram_gb()
    how = (f"sent as {len(parts)} request(s)" if is_api else
           f"processed locally in {getattr(backend, 'chunk', cfg['chunk'])} s chunks cut at pauses")
    lines = [
        f"Video: {vid}  {title}",
        f"Model: {name}   ({getattr(backend, 'note', '')})",
        f"Audio: {dur / 60:.1f} min ({size_mb:.0f} MB WAV), {how}",
        (f"Processing (upload + queue + transcription): {proc:.0f} s  ->  RTF {proc / dur:.3f}" if is_api else
         f"Processing: {proc:.0f} s  ->  RTF {proc / dur:.3f}   (model load {backend.load_s:.0f} s, not included)"),
        f"Peak memory: {mem:.2f} GB" if mem else "Peak memory: —",
        f"Hardware: {hardware_note()}",
        f"Transcript: {len(full)} characters, {len(full.split())} words  ({len(full.split()) / (dur / 60):.0f} words/min)",
        f"Estimated cost: {cost}  (from the per-hour price measured in the 120-clip test)",
    ]

    # accuracy spot check against the clips of this video that have references
    rows = []
    if args.refs_dir:
        hyp_norm = normalize(full)
        for rf in sorted(Path(args.refs_dir).glob(f"{vid}_*.txt")):
            ref = rf.read_text(encoding="utf-8", errors="replace")
            ref_norm = normalize(ref)
            seg_text, match = locate(ref_norm, hyp_norm)
            cer_l, wer_l = score(ref, seg_text)
            row = {"clip": rf.stem, "match_%": round(match, 1),
                   "long CER %": round(100 * cer_l, 1), "long WER %": round(100 * wer_l, 1)}
            if args.clip_outputs and (Path(args.clip_outputs) / f"{rf.stem}.txt").exists():
                c_text = (Path(args.clip_outputs) / f"{rf.stem}.txt").read_text(encoding="utf-8")
                cer_c, wer_c = score(ref, c_text)
                row.update({"clip CER %": round(100 * cer_c, 1), "clip WER %": round(100 * wer_c, 1)})
            row["long transcript (matched part)"] = seg_text[:300]
            rows.append(row)
        if rows:
            with open(out / f"spot_check_{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                w.writeheader()
                w.writerows(rows)
            lines.append("")
            lines.append(f"Spot check on {len(rows)} reference clips of this video "
                         "(reference located inside the long transcript):")
            lines.append(f"  {'clip':<22}{'match':>6}{'long CER':>10}{'long WER':>10}{'clip CER':>10}{'clip WER':>10}")
            for r in rows:
                lines.append(f"  {r['clip']:<22}{r['match_%']:>6}{r['long CER %']:>10}{r['long WER %']:>10}"
                             f"{str(r.get('clip CER %', '—')):>10}{str(r.get('clip WER %', '—')):>10}")
            mean = lambda k: np.mean([r[k] for r in rows if k in r]) if any(k in r for r in rows) else float("nan")
            lines.append(f"  {'MEAN':<22}{'':>6}{mean('long CER %'):>10.1f}{mean('long WER %'):>10.1f}"
                         f"{mean('clip CER %'):>10.1f}{mean('clip WER %'):>10.1f}")
            lines.append("  match < 60 % = the reference text was not found in the long transcript "
                         "(part skipped or badly wrong).")
        else:
            lines.append(f"(no references named {vid}_*.txt in {args.refs_dir})")

    report = "\n".join(lines)
    (out / "report.txt").write_text(report + "\n", encoding="utf-8")
    (out / f"report_{name}.txt").write_text(report + "\n", encoding="utf-8")
    (out / f"report_{name}.json").write_text(json.dumps({"video": vid, "model": name, "minutes": dur / 60,
                                                 "processing_s": proc, "rtf": proc / dur, "parts": len(parts),
                                                 "spot_check": rows}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print("\n" + report)
    print(f"\nFiles: {out}")


if __name__ == "__main__":
    main()
