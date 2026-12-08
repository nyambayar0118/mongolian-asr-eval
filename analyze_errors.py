#!/usr/bin/env python3
r"""
Error analysis: where does each model (incl. Gemini) go wrong on the test set?

Reads transcripts written by run_eval.py / main.py (<outputs>/<model>/<clip>.txt) and the
reference .txt files, normalises both exactly like the CER/WER scoring (main.normalize), aligns
them, and writes:

  report.html          one page to read: summary, error types, ө/ү, confusions, position, videos,
                       hardest clips, model-vs-model agreement, aligned examples
  summary.csv          per model: CER, WER, substitutions / insertions / deletions, near-miss share ...
  char_confusions.csv  per model: reference letter -> output letter (or deleted / inserted), counts
  word_errors.csv      per model: reference word -> output word, counts
  per_clip.csv         per model and clip: CER, WER
  per_video.csv        per model and video: CER, WER
  agreement.csv        CER between every pair of models' outputs

Usage:
  pip install rapidfuzz
  python analyze_errors.py --outputs outputs outputs_big outputs_gemini --refs data/refs -o error_report
  python analyze_errors.py --outputs outputs --refs data/refs --models gemini-3.8-flash omni-llm-3b buzzasr

Video titles and types (optional):
  --metadata dataset/metadata.csv        adds titles + links (from mn-asr-dataset.py)
  --video-types video_types.csv          columns video_id,type -> adds a "by video type" table.
  Every run writes <out>/video_types_template.csv: fill in the "type" column and pass it back.
"""
import argparse
import csv
import html
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from rapidfuzz.distance import Levenshtein as Lev

from main import normalize

SPECIAL = {"ө": "о", "ү": "у"}          # letters Whisper-type tokenizers lack, and what they tend to become
POS_BINS = 5


def video_of(clip):
    return clip.rsplit("_", 1)[0] if "_" in clip else clip


def read(p):
    return p.read_text(encoding="utf-8", errors="replace").strip() if p.exists() else None


def find_models(outputs, refs, wanted):
    """Every sub-folder with transcripts for at least half of the reference clips."""
    models = {}
    for root in outputs:
        root = Path(root)
        cands = [root] + sorted(x for x in root.iterdir() if x.is_dir())   # a model folder itself, or its parent
        for d in cands:
            if wanted and d.name not in wanted:
                continue
            have = {f.stem for f in d.glob("*.txt")} & set(refs)
            if len(have) >= max(1, len(refs) // 2):
                models[d.name] = d            # later --outputs folders win on name clashes
    return models


def align_words(ref_w, hyp_w):
    """Returns list of (op, ref_word|None, hyp_word|None, ref_index) for every error."""
    errs = []
    for op, i, j in Lev.editops(ref_w, hyp_w).as_list():
        if op == "replace":
            errs.append(("S", ref_w[i], hyp_w[j], i))
        elif op == "delete":
            errs.append(("D", ref_w[i], None, i))
        else:
            errs.append(("I", None, hyp_w[j], min(i, max(len(ref_w) - 1, 0))))
    return errs


def align_chars(ref_c, hyp_c):
    out = []
    for op, i, j in Lev.editops(ref_c, hyp_c).as_list():
        if op == "replace":
            out.append((ref_c[i], hyp_c[j]))
        elif op == "delete":
            out.append((ref_c[i], "∅"))
        else:
            out.append(("∅", hyp_c[j]))
    return out


def near_miss(a, b):
    return Lev.normalized_similarity(a, b) >= 0.6


def aligned_html(ref_w, hyp_w):
    """Word-level alignment as coloured HTML: deletions red, insertions blue, substitutions orange."""
    out, i, j = [], 0, 0
    eops = Lev.editops(ref_w, hyp_w).as_list()
    k = 0
    while i < len(ref_w) or j < len(hyp_w):
        if k < len(eops) and eops[k][1] == i and eops[k][2] == j:
            op = eops[k][0]
            k += 1
            if op == "replace":
                out.append(f'<span class="s" title="{html.escape(ref_w[i])}">{html.escape(hyp_w[j])}'
                           f'<sub>{html.escape(ref_w[i])}</sub></span>')
                i, j = i + 1, j + 1
            elif op == "delete":
                out.append(f'<span class="d">{html.escape(ref_w[i])}</span>')
                i += 1
            else:
                out.append(f'<span class="i">{html.escape(hyp_w[j])}</span>')
                j += 1
        else:
            out.append(html.escape(ref_w[i]) if i < len(ref_w) else "")
            i, j = i + 1, j + 1
    return " ".join(out)


def table(rows, cols, fmt=None, cls=""):
    fmt = fmt or {}
    h = [f'<table class="{cls}"><tr>' + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr>"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            v = fmt[c](v) if c in fmt and v != "" else v
            cells.append(f"<td>{v if str(v).startswith('<') else html.escape(str(v))}</td>")
        h.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(h) + "</table>"


def bar(v, vmax, width=120):
    w = 0 if not vmax else int(width * v / vmax)
    return f'<span class="bar" style="width:{w}px"></span> {v:.1f}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", nargs="+", required=True, help="folders containing <model>/<clip>.txt")
    p.add_argument("--refs", required=True, help="reference <clip>.txt folder")
    p.add_argument("--models", nargs="*", default=[], help="only these model folders (default: all found)")
    p.add_argument("-o", "--out", default="error_report")
    p.add_argument("--examples", type=int, default=5, help="worst clips shown aligned per model")
    p.add_argument("--metadata", nargs="*", default=[],
                   help="metadata.csv from mn-asr-dataset.py (or subset.csv): adds video titles and links")
    p.add_argument("--video-types", default="",
                   help="CSV with columns video_id,type (e.g. news, interview, podcast) - adds a 'by type' table. "
                        "A template is written to <out>/video_types_template.csv")
    args = p.parse_args()

    info = {}                                            # video_id -> title, url
    for mp in args.metadata:
        with open(mp, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                if r.get("video_id"):
                    info.setdefault(r["video_id"], {"title": r.get("title", ""), "url": r.get("url", "")})
    vtype = {}
    if args.video_types:
        with open(args.video_types, encoding="utf-8-sig") as fh:
            vtype = {r["video_id"].strip(): r["type"].strip() for r in csv.DictReader(fh) if r.get("type", "").strip()}
    refs = {f.stem: normalize(read(f)) for f in Path(args.refs).glob("*.txt")}
    refs = {k: v for k, v in refs.items() if v}
    models = find_models(args.outputs, refs, set(args.models))
    if not models:
        raise SystemExit("No model folders with transcripts for these references found.\n"
                         f"  references: {len(refs)} .txt files, e.g. {sorted(refs)[:3]}\n"
                         "  Check that --refs is the matching test set and the output .txt names match "
                         "(same clip names).")
    print(f"{len(refs)} reference clips, {len(models)} models: {', '.join(models)}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary, per_clip, per_video_rows = [], [], []
    char_conf, word_err = {}, {}
    hyps_all, pos_rates, special_rows, examples = {}, {}, [], {}

    for name, d in models.items():
        hyps = {c: normalize(read(d / f"{c}.txt") or "") for c in refs}
        hyps_all[name] = hyps
        cc, wc = Counter(), Counter()
        W = Counter()                                   # word-level S/I/D
        C = Counter()                                   # char-level S/I/D
        n_ref_w = n_ref_c = 0
        near = 0
        pos_err, pos_tot = [0] * POS_BINS, [0] * POS_BINS
        sp = {ch: Counter() for ch in SPECIAL}
        vid_scores = defaultdict(list)
        clip_scores = []
        digits = 0
        for c, ref in refs.items():
            hyp = hyps[c]
            rw, hw = ref.split(), hyp.split()
            rc, hc = list(ref.replace(" ", "")), list(hyp.replace(" ", ""))
            errs = align_words(rw, hw)
            for op, a, b, i in errs:
                W[op] += 1
                wc[(op, a or "∅", b or "∅")] += 1
                if op == "S" and near_miss(a, b):
                    near += 1
                if rw:
                    pos_err[min(POS_BINS - 1, i * POS_BINS // len(rw))] += 1
            for i in range(len(rw)):
                pos_tot[min(POS_BINS - 1, i * POS_BINS // len(rw))] += 1
            chs = align_chars(rc, hc)
            for a, b in chs:
                C["S" if a != "∅" and b != "∅" else ("D" if b == "∅" else "I")] += 1
                cc[(a, b)] += 1
            for ch in SPECIAL:
                sp[ch]["ref"] += rc.count(ch)
            for a, b in chs:
                if a in SPECIAL:
                    sp[a][b] += 1
            digits += sum(any(x.isdigit() for x in w) for w in hw)
            n_ref_w += len(rw)
            n_ref_c += len(rc)
            cer = Lev.distance(rc, hc) / max(len(rc), 1)
            wer = Lev.distance(rw, hw) / max(len(rw), 1)
            clip_scores.append((c, cer, wer))
            vid_scores[video_of(c)].append((cer, wer))
            per_clip.append({"model": name, "clip": c, "video": video_of(c),
                             "cer": round(cer * 100, 2), "wer": round(wer * 100, 2)})
        for v, sc in sorted(vid_scores.items()):
            per_video_rows.append({"model": name, "video": v, "clips": len(sc),
                                   "cer": round(statistics.mean(s[0] for s in sc) * 100, 2),
                                   "wer": round(statistics.mean(s[1] for s in sc) * 100, 2)})
        sw = sum(W.values())
        row = {
            "model": name, "clips": len(refs),
            "CER %": round(statistics.mean(s[1] for s in clip_scores) * 100, 2),
            "WER %": round(statistics.mean(s[2] for s in clip_scores) * 100, 2),
            "word subs %": round(100 * W["S"] / max(n_ref_w, 1), 1),
            "word dels %": round(100 * W["D"] / max(n_ref_w, 1), 1),
            "word ins %": round(100 * W["I"] / max(n_ref_w, 1), 1),
            "near-miss subs %": round(100 * near / max(W["S"], 1), 1),
            "char subs %": round(100 * C["S"] / max(n_ref_c, 1), 1),
            "char dels %": round(100 * C["D"] / max(n_ref_c, 1), 1),
            "char ins %": round(100 * C["I"] / max(n_ref_c, 1), 1),
            "words with digits": digits,
            "empty outputs": sum(1 for c in refs if not hyps[c]),
        }
        summary.append(row)
        char_conf[name], word_err[name] = cc, wc
        pos_rates[name] = [100 * e / max(t, 1) for e, t in zip(pos_err, pos_tot)]
        for ch, alt in SPECIAL.items():
            n = sp[ch]["ref"]
            wrong = sum(v for k, v in sp[ch].items() if k != "ref")
            special_rows.append({"model": name, "letter": ch, "in references": n,
                                 "correct %": round(100 * (n - wrong) / max(n, 1), 1),
                                 "→ о / у %": round(100 * sp[ch][alt] / max(n, 1), 1),
                                 "→ other %": round(100 * (wrong - sp[ch][alt] - sp[ch]["∅"]) / max(n, 1), 1),
                                 "dropped %": round(100 * sp[ch]["∅"] / max(n, 1), 1)})
        worst = sorted(clip_scores, key=lambda x: -x[1])[: args.examples]
        examples[name] = [(c, cer, wer, aligned_html(refs[c].split(), hyps[c].split())) for c, cer, wer in worst]
        print(f"  {name:<34} CER {row['CER %']:6.2f}  WER {row['WER %']:6.2f}")

    summary.sort(key=lambda r: r["CER %"])
    order = [r["model"] for r in summary]

    # ---------------- CSV files
    def save(fname, rows, cols):
        with open(out / fname, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    save("summary.csv", summary, list(summary[0]))
    all_vids = sorted({video_of(c) for c in refs})
    save("video_types_template.csv",
         [{"video_id": v, "title": info.get(v, {}).get("title", ""), "url": info.get(v, {}).get("url", ""),
           "type": vtype.get(v, "")} for v in all_vids], ["video_id", "title", "url", "type"])
    save("per_clip.csv", per_clip, ["model", "clip", "video", "cer", "wer"])
    save("per_video.csv", per_video_rows, ["model", "video", "clips", "cer", "wer"])
    save("char_confusions.csv",
         [{"model": m, "reference": a, "output": b, "count": n}
          for m in order for (a, b), n in char_conf[m].most_common()],
         ["model", "reference", "output", "count"])
    save("word_errors.csv",
         [{"model": m, "type": op, "reference": a, "output": b, "count": n}
          for m in order for (op, a, b), n in word_err[m].most_common()],
         ["model", "type", "reference", "output", "count"])
    agree = []
    for a in order:
        r = {"model": a}
        for b in order:
            r[b] = "" if a == b else round(100 * statistics.mean(
                Lev.distance(list(hyps_all[a][c].replace(" ", "")), list(hyps_all[b][c].replace(" ", "")))
                / max(len(hyps_all[a][c].replace(" ", "")), 1) for c in refs), 1)
        agree.append(r)
    save("agreement.csv", agree, ["model"] + order)

    # ---------------- HTML report
    clip_mean = defaultdict(list)
    for r in per_clip:
        clip_mean[r["clip"]].append(r["cer"])
    hardest = sorted(clip_mean.items(), key=lambda kv: -statistics.mean(kv[1]))[:15]
    best_of = {}
    for r in per_clip:
        if r["clip"] not in best_of or r["cer"] < best_of[r["clip"]][1]:
            best_of[r["clip"]] = (r["model"], r["cer"])

    parts = [f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>ASR error analysis</title>
<style>
body{{font-family:Arial,sans-serif;margin:24px;max-width:1300px;color:#222}}
h1{{font-size:22px}} h2{{font-size:18px;margin-top:32px;border-bottom:1px solid #ccc}}
table{{border-collapse:collapse;margin:8px 0;font-size:13px}}
th,td{{border:1px solid #ddd;padding:4px 8px;text-align:left;vertical-align:top}} th{{background:#f3f3f3}}
.bar{{display:inline-block;height:10px;background:#4a78c2;vertical-align:middle}}
.s{{background:#ffe2b3}} .d{{background:#ffc9c9;text-decoration:line-through}} .i{{background:#cfe0ff}}
sub{{color:#888;font-size:10px}} .note{{color:#555;font-size:13px}} details{{margin:6px 0}}
</style></head><body>
<h1>ASR error analysis — {len(refs)} clips, {len(models)} models</h1>
<p class="note">Both reference and output are normalised exactly as in the CER/WER scoring (lowercase, no punctuation,
fillers removed, ё→е). CER/WER are clip averages (same as the results sheet).</p>"""]

    parts.append("<h2>1. Summary and error types</h2>")
    parts.append('<p class="note"><b>Substitutions</b> = wrong word, <b>deletions</b> = word missed, '
                 '<b>insertions</b> = extra word (all as % of reference words). <b>Near-miss</b> = share of wrong words that '
                 'are spelled almost right (≥60 % similar) — high means spelling problems rather than mis-hearing.</p>')
    parts.append(table(summary, list(summary[0])))

    parts.append("<h2>2. ө and ү</h2>")
    parts.append('<p class="note">How often the special Mongolian letters come out right, and what they turn into.</p>')
    cols = ["model", "letter", "in references", "correct %", "→ о / у %", "→ other %", "dropped %"]
    parts.append(table(sorted(special_rows, key=lambda r: (order.index(r["model"]), r["letter"])), cols))

    parts.append("<h2>3. Most common letter errors</h2>")
    for m in order:
        top = [{"reference → output": f"{a} → {b}", "count": n} for (a, b), n in char_conf[m].most_common(12)]
        parts.append(f"<details><summary><b>{html.escape(m)}</b></summary>"
                     + table(top, ["reference → output", "count"]) + "</details>")

    parts.append("<h2>4. Most common word errors</h2>")
    for m in order:
        wc = word_err[m]
        subs = [{"reference → output": f"{a} → {b}", "count": n} for (op, a, b), n in wc.most_common() if op == "S"][:12]
        dels = [{"missed word": a, "count": n} for (op, a, b), n in wc.most_common() if op == "D"][:12]
        ins = [{"extra word": b, "count": n} for (op, a, b), n in wc.most_common() if op == "I"][:12]
        parts.append(f"<details><summary><b>{html.escape(m)}</b></summary><table><tr><td>"
                     + table(subs, ["reference → output", "count"]) + "</td><td>"
                     + table(dels, ["missed word", "count"]) + "</td><td>"
                     + table(ins, ["extra word", "count"]) + "</td></tr></table></details>")

    parts.append("<h2>5. Where in the clip errors happen</h2>")
    parts.append('<p class="note">Word errors per 100 reference words, by position in the clip (5 equal parts). '
                 'Higher at the start/end usually means words cut at chunk or clip boundaries.</p>')
    vmax = max(max(v) for v in pos_rates.values())
    rows = [{"model": m, **{f"part {k + 1}": bar(pos_rates[m][k], vmax, 80) for k in range(POS_BINS)}} for m in order]
    parts.append(table(rows, ["model"] + [f"part {k + 1}" for k in range(POS_BINS)]))

    vids = sorted({r["video"] for r in per_video_rows})
    pvw = {(r["model"], r["video"]): r["wer"] for r in per_video_rows}
    pv = {(r["model"], r["video"]): r["cer"] for r in per_video_rows}
    parts.append("<h2>6. By video (CER %)</h2>")
    nclips = {r["video"]: r["clips"] for r in per_video_rows}
    vlink = lambda v: (f'<a href="{html.escape(info[v]["url"])}">{html.escape(v)}</a>'
                       if info.get(v, {}).get("url") else v)
    rows = [{"video": vlink(v), "type": vtype.get(v, ""),
             "title": info.get(v, {}).get("title", "")[:70], "clips": nclips[v],
             **{m: pv.get((m, v), "") for m in order}} for v in vids]
    rows.sort(key=lambda r: -statistics.mean(r[m] for m in order if r[m] != ""))
    vcols = ["video"] + (["type"] if vtype else []) + (["title"] if info else []) + ["clips"] + order
    parts.append('<p class="note">Hardest videos first.</p>' + table(rows, vcols))
    parts.append("<h2>6b. By video (WER %)</h2>")
    rows_w = [{**{k: r[k] for k in ("video", "type", "title", "clips")}, **{m: pvw.get((m, v), "") for m in order}}
              for v, r in ((v, {"video": vlink(v), "type": vtype.get(v, ""),
                                "title": info.get(v, {}).get("title", "")[:70], "clips": nclips[v]}) for v in vids)]
    rows_w.sort(key=lambda r: -statistics.mean(r[m] for m in order if r[m] != ""))
    parts.append('<p class="note">Hardest videos first.</p>' + table(rows_w, vcols))
    if vtype:
        parts.append("<h3>By video type (CER % / WER %)</h3>")
        bytype = defaultdict(lambda: defaultdict(list))
        for r in per_clip:
            bytype[vtype.get(r["video"], "(no type)")][r["model"]].append((r["cer"], r["wer"]))
        rows = []
        for t, d in sorted(bytype.items()):
            row = {"type": t, "videos": sum(1 for v in vids if vtype.get(v, "(no type)") == t),
                   "clips": len(next(iter(d.values())))}
            for m in order:
                if d.get(m):
                    row[m] = f"{statistics.mean(x[0] for x in d[m]):.1f} / {statistics.mean(x[1] for x in d[m]):.1f}"
            rows.append(row)
        parts.append(table(rows, ["type", "videos", "clips"] + order))

    parts.append("<h2>7. Hardest clips for all models</h2>")
    rows = [{"clip": c, "mean CER %": round(statistics.mean(v), 1), "best model": f"{best_of[c][0]} ({best_of[c][1]:.1f})",
             "reference": refs[c][:160] + ("…" if len(refs[c]) > 160 else "")} for c, v in hardest]
    parts.append(table(rows, ["clip", "mean CER %", "best model", "reference"]))

    parts.append("<h2>8. How similar the models' outputs are</h2>")
    parts.append('<p class="note">CER between two models\' outputs (row model as reference). Low = they make similar '
                 'transcripts; models that disagree a lot are good candidates for combining.</p>')
    parts.append(table(agree, ["model"] + order))

    parts.append("<h2>9. Worst clips, aligned</h2>")
    parts.append('<p class="note"><span class="s">wrong word<sub>reference</sub></span> '
                 '<span class="d">missed word</span> <span class="i">extra word</span></p>')
    for m in order:
        parts.append(f"<details><summary><b>{html.escape(m)}</b></summary>")
        for c, cer, wer, al in examples[m]:
            parts.append(f"<p><b>{html.escape(c)}</b> — CER {cer * 100:.1f} %, WER {wer * 100:.1f} %<br>{al}</p>")
        parts.append("</details>")
    parts.append("</body></html>")
    (out / "report.html").write_text("\n".join(parts), encoding="utf-8")
    print(f"\nWrote {out / 'report.html'} and CSV files in {out}")


if __name__ == "__main__":
    main()
