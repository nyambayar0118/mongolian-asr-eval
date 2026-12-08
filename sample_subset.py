#!/usr/bin/env python3
"""
Sample a balanced ~1 hour subset from the Gemini-transcribed dataset (metadata.csv).

How it picks clips:
  1. Only clean clips: status "ok", no [?], no digits, not forced_split (cut mid-speech)
     - forced splits are used only if a video has too few clean clips
  2. Every video gets about the same number of minutes (target / number of videos);
     a video with less than its share gives all it has, and the rest is shared by the others.
     So the 199-minute video can't dominate.
  3. Inside a video, clips are spread evenly across the whole recording (not one stretch),
     so different moments/speakers are covered.

Output (same layout run_eval.py expects):
  <out>/audio/<clip_id>.wav   <out>/refs/<clip_id>.txt   <out>/subset.csv   <out>/rest.csv
rest.csv = all other ok clips (e.g. for training). If the subset is used as a TEST set, keep its
videos out of training entirely (--whole-videos-out-of-rest).

Usage:
  python sample_subset.py dataset\\metadata.csv -o subset_1h
  python sample_subset.py dataset\\metadata.csv -o subset_1h --minutes 60 --seed 1
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path


def clean(r):
    t = r["text"] or ""
    return r["status"] == "ok" and "[?]" not in t and not any(c.isdigit() for c in t)


def resolve(path_str, meta_path):
    p = Path(path_str.replace("\\", "/"))
    for cand in (p, meta_path.parent / p, meta_path.parent.parent / p, meta_path.parent / "clips" / p.parent.name / p.name):
        if cand.exists():
            return cand
    return None


def fair_shares(avail, total):
    """Water-filling: equal minutes per video, capped by what each video has."""
    share, left, todo = {}, total, dict(avail)
    while todo:
        each = left / len(todo)
        small = {v: a for v, a in todo.items() if a <= each}
        if not small:
            share.update({v: each for v in todo})
            break
        for v, a in small.items():
            share[v] = a
            left -= a
            del todo[v]
    return share


def spread_pick(clips, minutes, rng):
    """Pick clips spread evenly over the recording until `minutes` is reached."""
    clips = sorted(clips, key=lambda r: float(r["start"]))
    if not clips:
        return []
    mean = sum(float(r["duration"]) for r in clips) / len(clips)
    n = max(1, min(len(clips), round(minutes * 60 / mean)))
    step = len(clips) / n
    offset = rng.random() * step
    idx = sorted({min(len(clips) - 1, int(offset + i * step)) for i in range(n)})
    picked = [clips[i] for i in idx]
    # top up / trim to get close to the target
    rest = [c for c in clips if c not in picked]
    rng.shuffle(rest)
    while rest and sum(float(c["duration"]) for c in picked) < minutes * 60 - mean / 2:
        picked.append(rest.pop())
    while len(picked) > 1 and sum(float(c["duration"]) for c in picked) > minutes * 60 + mean / 2:
        picked.pop(rng.randrange(len(picked)))
    return picked


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("metadata", help="dataset/metadata.csv")
    p.add_argument("-o", "--out", default="subset_1h")
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--whole-videos-out-of-rest", action="store_true",
                   help="leave the subset's videos out of rest.csv entirely (use when the subset is a test set)")
    p.add_argument("--no-copy", action="store_true", help="only write the CSVs, don't copy audio/refs")
    args = p.parse_args()

    meta = Path(args.metadata)
    rows = list(csv.DictReader(open(meta, encoding="utf-8")))
    rng = random.Random(args.seed)

    by_vid_clean, by_vid_forced = defaultdict(list), defaultdict(list)
    for r in rows:
        if clean(r):
            (by_vid_forced if r["forced_split"] == "True" else by_vid_clean)[r["video_id"]].append(r)
    vids = sorted(set(by_vid_clean) | set(by_vid_forced))
    avail = {v: sum(float(r["duration"]) for r in by_vid_clean[v] + by_vid_forced[v]) / 60 for v in vids}
    share = fair_shares(avail, args.minutes)

    picked = []
    print(f"{'video':<14} {'has (min)':>9} {'target':>7} {'picked':>7} {'clips':>6} {'forced':>6}")
    for v in vids:
        pool = by_vid_clean[v]
        if sum(float(r["duration"]) for r in pool) / 60 < share[v] * 0.95:   # not enough clean clips
            pool = pool + by_vid_forced[v]
        sel = spread_pick(pool, share[v], rng)
        picked += sel
        mins = sum(float(r["duration"]) for r in sel) / 60
        print(f"{v:<14} {avail[v]:>9.1f} {share[v]:>7.1f} {mins:>7.1f} {len(sel):>6} "
              f"{sum(r['forced_split'] == 'True' for r in sel):>6}")
    total = sum(float(r["duration"]) for r in picked) / 60
    print(f"{'TOTAL':<14} {sum(avail.values()):>9.1f} {args.minutes:>7.1f} {total:>7.1f} {len(picked):>6}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    picked.sort(key=lambda r: r["clip_id"])
    with open(out / "subset.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(picked)
    ids = {r["clip_id"] for r in picked}
    sub_vids = {r["video_id"] for r in picked}
    rest = [r for r in rows if r["status"] == "ok" and r["clip_id"] not in ids
            and not (args.whole_videos_out_of_rest and r["video_id"] in sub_vids)]
    with open(out / "rest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rest)
    print(f"rest.csv: {len(rest)} clips, {sum(float(r['duration']) for r in rest) / 3600:.2f} h")

    if not args.no_copy:
        (out / "audio").mkdir(exist_ok=True)
        (out / "refs").mkdir(exist_ok=True)
        missing = 0
        for r in picked:
            src = resolve(r["path"], meta)
            if src is None:
                missing += 1
                continue
            shutil.copy2(src, out / "audio" / f"{r['clip_id']}.wav")
            (out / "refs" / f"{r['clip_id']}.txt").write_text(r["text"].strip() + "\n", encoding="utf-8")
        print(f"copied {len(picked) - missing} clips to {out / 'audio'} and {out / 'refs'}"
              + (f" ({missing} audio files not found - run from the folder that contains 'dataset')" if missing else ""))


if __name__ == "__main__":
    main()
