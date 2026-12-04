"""
KenLM beam-search decoding for CTC models (pyctcdecode).

build_lm.py writes two language models into one folder:
  lm_cased.bin + vocab_cased.txt   text with capitals and punctuation (for models that output them)
  lm_lower.bin + vocab_lower.txt   lowercase letters/digits only      (for models that do not)
The right one is picked from the model's own output alphabet.

Needs: pip install pyctcdecode https://github.com/kpu/kenlm/archive/master.zip
"""
from pathlib import Path

PLACEHOLDER0 = 0xE000  # private-use characters stand in for special tokens


def is_placeholder(ch: str) -> bool:
    return PLACEHOLDER0 <= ord(ch) <= 0xF8FF


def clean(text: str) -> str:
    return " ".join("".join(c for c in text if not is_placeholder(c)).split())


def make_labels(token_strings: list[str], blank_id: int, space_id: int | None) -> list[str]:
    """One label per CTC output. blank -> '', space -> ' ', specials/duplicates -> placeholder."""
    labels, seen = [], set()
    for i, s in enumerate(token_strings):
        if i == blank_id:
            lab = ""
        elif i == space_id:
            lab = " "
        elif len(s) == 1 and not s.isspace() and s not in seen:
            lab = s
        else:
            lab = chr(PLACEHOLDER0 + (i % 6400))
            while lab in seen:
                lab = chr(ord(lab) + 1)
        seen.add(lab)
        labels.append(lab)
    return labels


def pick_variant(labels: list[str]) -> str:
    """Cased LM if the model can write capital Cyrillic letters, else the lowercase LM."""
    return "cased" if any(l.isupper() for l in labels if len(l) == 1) else "lower"


class LMDecoder:
    def __init__(self, labels: list[str], lm_dir: str, alpha: float, beta: float, beam: int):
        from pyctcdecode import build_ctcdecoder
        self.variant = pick_variant(labels)
        d = Path(lm_dir)
        lm = d / f"lm_{self.variant}.bin"
        vocab = d / f"vocab_{self.variant}.txt"
        if not lm.exists():
            raise FileNotFoundError(f"{lm} not found - run build_lm.py first")
        unigrams = [w for w in vocab.read_text(encoding="utf-8").split("\n") if w] if vocab.exists() else None
        self.dec = build_ctcdecoder(labels, kenlm_model_path=str(lm), unigrams=unigrams,
                                    alpha=alpha, beta=beta)
        self.beam = beam
        self.desc = f"KenLM {self.variant} (alpha {alpha}, beta {beta}, beam {beam})"

    def decode(self, log_probs) -> str:
        """log_probs: numpy array [frames, vocab] of log-softmax scores."""
        return clean(self.dec.decode(log_probs, beam_width=self.beam))
