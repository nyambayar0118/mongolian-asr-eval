r"""
Build Mongolian KenLM language models for CTC decoding (used by run_eval.py --lm).

Text sources (downloaded from Hugging Face):
  - Mongolian Wikipedia      wikimedia/wikipedia  20231101.mn   (~40 MB)
  - Mongolian web text       HPLT/HPLT2.0_cleaned khk_Cyrl      (~200 MB per shard, 28 shards)
  - optional: your own .txt files (--extra-text), e.g. training transcripts

Any sentence that shares a 6-word sequence with a test-set reference is removed (--refs-dir),
so the language model never sees the test transcripts.

Writes to --out:
  lm_cased.bin  vocab_cased.txt   capitals + punctuation kept (for Omnilingual v2 "written" output)
  lm_lower.bin  vocab_lower.txt   lowercase letters/digits only (for MMS and lowercase models)
  stats.txt

Needs the KenLM tools (lmplz, build_binary), built from https://github.com/kpu/kenlm.

Example:
  python build_lm.py --out lm --refs-dir refs --hplt-shards 1 --kenlm-bin kenlm/build/bin
"""
import argparse
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

from main import normalize

WIKI = ("wikimedia/wikipedia", "20231101.mn/train-00000-of-00001.parquet")
HPLT = ("HPLT/HPLT2.0_cleaned", "khk_Cyrl/train-{i:05d}-of-00028.parquet")

CYR = re.compile(r"[а-яёөүА-ЯЁӨҮ]")
SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")
KEEP_CASED = re.compile(r"[^0-9A-Za-zа-яёөүА-ЯЁӨҮ.,!?;:()\"«»\-–— ]")
NGRAM = 6


def parquet_texts(repo, filename):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=repo, repo_type="dataset", filename=filename)
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(columns=["text"], batch_size=2000):
        for t in batch.column(0).to_pylist():
            if t:
                yield t


def sentences(text):
    for s in SENT_SPLIT.split(unicodedata.normalize("NFC", text)):
        s = " ".join(s.split())
        if len(s.split()) >= 3:
            letters = [c for c in s if c.isalpha()]
            if letters and sum(bool(CYR.match(c)) for c in letters) / len(letters) >= 0.7:
                yield s


def cased(s):
    return " ".join(KEEP_CASED.sub(" ", s).split())


def ngrams(words, n=NGRAM):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def test_ngrams(refs_dir):
    found = set()
    if refs_dir and Path(refs_dir).is_dir():
        for f in Path(refs_dir).glob("*.txt"):
            found |= ngrams(normalize(f.read_text(encoding="utf-8", errors="replace")).split())
    return found


def run_kenlm(bin_dir, corpus, out_bin, order, prune, mem):
    arpa = out_bin.with_suffix(".arpa")
    cmd = [str(Path(bin_dir) / "lmplz"), "-o", str(order), "-S", mem, "-T", str(out_bin.parent),
           "--discount_fallback", "--prune", *prune.split()]
    with corpus.open("rb") as fin, arpa.open("wb") as fout:
        subprocess.run(cmd, stdin=fin, stdout=fout, check=True)
    subprocess.run([str(Path(bin_dir) / "build_binary"), "trie", str(arpa), str(out_bin)], check=True)
    arpa.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="lm")
    p.add_argument("--refs-dir", default="", help="test references to keep OUT of the LM text")
    p.add_argument("--hplt-shards", type=int, default=1, help="0-28 web-text shards (~200 MB each)")
    p.add_argument("--no-wiki", action="store_true")
    p.add_argument("--extra-text", nargs="*", default=[], help="more .txt files or folders of .txt")
    p.add_argument("--kenlm-bin", required=True, help="folder with lmplz and build_binary")
    p.add_argument("--order", type=int, default=4)
    p.add_argument("--prune", default="0 0 1 1", help="lmplz --prune values (one per order)")
    p.add_argument("--mem", default="40%", help="lmplz memory (-S)")
    p.add_argument("--vocab-size", type=int, default=500_000, help="unigrams passed to the decoder")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    blocked = test_ngrams(args.refs_dir)
    print(f"test-set 6-grams to exclude: {len(blocked)}")

    sources = [] if args.no_wiki else [("wikipedia", WIKI[0], WIKI[1])]
    sources += [(f"hplt-{i}", HPLT[0], HPLT[1].format(i=i)) for i in range(min(args.hplt_shards, 28))]

    def extra_texts():
        for item in args.extra_text:
            paths = sorted(Path(item).rglob("*.txt")) if Path(item).is_dir() else [Path(item)]
            for f in paths:
                yield f.read_text(encoding="utf-8", errors="replace")

    f_cased = (out / "corpus_cased.txt").open("w", encoding="utf-8")
    f_lower = (out / "corpus_lower.txt").open("w", encoding="utf-8")
    vc, vl = Counter(), Counter()
    stats = Counter()
    seen = set()

    def add(text, name):
        for s in sentences(text):
            low = normalize(s)
            words = low.split()
            if len(words) < 3:
                continue
            key = hash(low)
            if key in seen:          # exact duplicates (common in web text)
                stats["duplicate"] += 1
                continue
            seen.add(key)
            if blocked and ngrams(words) & blocked:
                stats["removed (test overlap)"] += 1
                continue
            c = cased(s)
            f_cased.write(c + "\n")
            f_lower.write(low + "\n")
            vc.update(c.split())
            vl.update(words)
            stats[f"sentences: {name}"] += 1
            stats["words"] += len(words)

    for name, repo, fname in sources:
        print(f"reading {name} ...", flush=True)
        try:
            for t in parquet_texts(repo, fname):
                add(t, name)
        except Exception as e:
            print(f"  skipped {name}: {type(e).__name__}: {e}")
    if args.extra_text:
        print("reading extra text ...", flush=True)
        for t in extra_texts():
            add(t, "extra")
    f_cased.close()
    f_lower.close()
    del seen

    for k, v in sorted(stats.items()):
        print(f"  {k}: {v:,}")
    if stats["words"] == 0:
        raise SystemExit("No text collected - check internet access / dataset names.")

    for variant, counter in (("cased", vc), ("lower", vl)):
        (out / f"vocab_{variant}.txt").write_text(
            "\n".join(w for w, _ in counter.most_common(args.vocab_size)), encoding="utf-8")
        print(f"building lm_{variant}.bin (order {args.order}) ...", flush=True)
        run_kenlm(args.kenlm_bin, out / f"corpus_{variant}.txt", out / f"lm_{variant}.bin",
                  args.order, args.prune, args.mem)
        (out / f"corpus_{variant}.txt").unlink()

    (out / "stats.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in sorted(stats.items()))
        + f"\nsources: {', '.join(s[0] for s in sources)}"
        + f"\norder {args.order}, prune {args.prune}\n", encoding="utf-8")
    print("done:", ", ".join(sorted(x.name for x in out.iterdir())))


if __name__ == "__main__":
    main()
