#!/usr/bin/env python3
r"""
Find reference transcripts that are probably wrong, so you only re-check those by ear.

Idea: if several good models (e.g. Gemini, Speechmatics, Chimege, Omnilingual LLM) AGREE with each
other but all DISAGREE with the reference, the reference is the likely problem (missing words,
paraphrased subtitles, wrong spelling, text from a neighbouring clip ...).

For every clip it computes (after the same normalisation as the CER/WER scoring):
  ref_cer      median CER of the models against the reference
  agree_cer    median CER between the models themselves
  gap          ref_cer - agree_cer   -> high = models agree, reference doesn't  (main sort key)
  len_ratio    reference length / median model output length  (<0.8 = words missing in the reference)
  chars_per_s  reference characters per second of audio (very low = reference too short)
  flags        digits, Latin letters, [?] / brackets, repeated words, empty reference

Writes suspects.csv (all clips, most suspicious first) with the reference and the model output closest
to the others ("closest model output"), so you can listen and fix.

Usage:
  python find_suspect_refs.py --outputs ..\comparison --refs <refs folder> --audio <audio folder>
         --models gemini-3.8-flash speechmatics chimege-long omni-llm-3b
"""
import argparse
import csv
import re
import statistics
from pathlib import Path

from rapidfuzz.distance import Levenshtein as Lev

from main import normalize

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".webm"}


def read(p):
    return p.read_text(encoding="utf-8", errors="replace").strip() if p.exists() else None


def cer(a, b):
    a, b = a.replace(" ", ""), b.replace(" ", "")
    return Lev.distance(a, b) / max(len(a), 1)


def duration(path):
    try:
        import soundfile as sf
        return sf.info(str(path)).duration
    except Exception:
        try:
            import librosa
            return librosa.get_duration(path=str(path))
        except Exception:
            return None


def flags(raw, norm):
    f = []
    if not norm:
        f.append("empty")
    if re.search(r"\d", raw or ""):
        f.append("digits")
    if re.search(r"[A-Za-z]", raw or ""):
        f.append("latin")
    if re.search(r"[\[\]()]|\?\]", raw or ""):
        f.append("brackets")
    w = norm.split()
    if any(w[i] == w[i + 1] for i in range(len(w) - 1)):
        f.append("repeated word")
    return f


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", nargs="+", required=True, help="folders with <model>/<clip>.txt (or model folders)")
    p.add_argument("--refs", required=True)
    p.add_argument("--audio", default="", help="audio folder (for chars/second and the file path in the CSV)")
    p.add_argument("--models", nargs="+", required=True,
                   help="3+ of your BEST models (their agreement is what flags a reference)")
    p.add_argument("-o", "--out", default="suspects.csv")
    p.add_argument("--top", type=int, default=25, help="how many to print")
    args = p.parse_args()

    dirs = {}
    for root in args.outputs:
        root = Path(root)
        for d in [root] + [x for x in root.iterdir() if x.is_dir()]:
            if d.name in args.models:
                dirs[d.name] = d
    missing = [m for m in args.models if m not in dirs]
    if missing:
        raise SystemExit(f"Model folders not found: {missing}")
    if len(dirs) < 3:
        print("Warning: with fewer than 3 models 'agreement' is weak; 3-5 good models work best.")

    audio = {}
    if args.audio:
        audio = {f.stem: f for f in Path(args.audio).iterdir() if f.suffix.lower() in AUDIO_EXTS}

    rows = []
    for rf in sorted(Path(args.refs).glob("*.txt")):
        c = rf.stem
        raw = read(rf)
        ref = normalize(raw or "")
        hyps = {m: normalize(read(d / f"{c}.txt") or "") for m, d in dirs.items()}
        hyps = {m: h for m, h in hyps.items() if h}
        if len(hyps) < 2:
            continue
        ref_cers = [cer(ref, h) for h in hyps.values()]
        names = list(hyps)
        pair = [cer(hyps[a], hyps[b]) for i, a in enumerate(names) for b in names[i + 1:]]
        # the output closest to all other outputs = best guess of what was said
        central = min(names, key=lambda a: sum(cer(hyps[a], hyps[b]) for b in names if b != a))
        med_len = statistics.median(len(h.replace(" ", "")) for h in hyps.values())
        dur = duration(audio[c]) if c in audio else None
        rows.append({
            "clip": c,
            "gap": round(100 * (statistics.median(ref_cers) - statistics.median(pair)), 1),
            "ref_cer": round(100 * statistics.median(ref_cers), 1),
            "agree_cer": round(100 * statistics.median(pair), 1),
            "len_ratio": round(len(ref.replace(" ", "")) / max(med_len, 1), 2),
            "chars_per_s": round(len(ref.replace(" ", "")) / dur, 1) if dur else "",
            "flags": ", ".join(flags(raw, ref)),
            "audio": str(audio.get(c, "")),
            "reference": raw,
            "models compared": len(names),
            "closest model": central,
            "closest model output": read(dirs[central] / f"{c}.txt"),
        })
    if not rows:
        raise SystemExit("No clips with references and model outputs found.")
    rows.sort(key=lambda r: -r["gap"])
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    gaps = [r["gap"] for r in rows]
    print(f"{len(rows)} clips. gap: median {statistics.median(gaps):.1f}, "
          f"clips with gap > 15: {sum(g > 15 for g in gaps)}, short references (len_ratio < 0.8): "
          f"{sum(r['len_ratio'] < 0.8 for r in rows)}")
    print(f"\nMost suspicious {args.top} (listen to these first):")
    print(f"{'clip':<22} {'gap':>5} {'refCER':>6} {'agree':>6} {'len':>5}  flags")
    for r in rows[: args.top]:
        print(f"{r['clip']:<22} {r['gap']:>5} {r['ref_cer']:>6} {r['agree_cer']:>6} {r['len_ratio']:>5}  {r['flags']}")
    print(f"\nFull list with texts: {args.out}  (open in Excel)")


if __name__ == "__main__":
    main()
