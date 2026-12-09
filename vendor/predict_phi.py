"""Standalone PHI NER inference for the ModernBERT-bio (almanach) de-id models. Needs only torch + transformers.

Input  : a .txt file (one note), a folder of .txt files, a .jsonl file ({"doc_id": ..., "text": ...} per line),
         or "-" for stdin.
Output : JSON {doc_id: [{"start", "end", "label", "text", "conf"}, ...]}  (0-indexed, end-exclusive char offsets).
         conf = mean max-softmax over the span's words. --mask also writes a masked copy of each note.

    pip install "torch>=2.2" "transformers>=4.48"
    python predict_phi.py --model-dir ./model --input notes.jsonl --out preds.json
    python predict_phi.py --model-dir ./model --input note.txt --mask        # prints the masked note
    echo "Pt John Smith, MRN 123456, seen 03/04/2021." | python predict_phi.py --model-dir ./model --input - --mask

Long notes are split into <=512-subtoken windows on word boundaries. Device: CUDA > MPS > CPU (override --device).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
from transformers import AutoModelForTokenClassification, AutoTokenizer, PreTrainedTokenizerFast  # noqa: E402


def load_tokenizer(model_dir):
    """AutoTokenizer. A model saved with transformers 5 names "TokenizersBackend" in tokenizer_config.json, which
    transformers 4 doesn't know: then read its tokenizer.json with PreTrainedTokenizerFast (same token ids)."""
    try:
        return AutoTokenizer.from_pretrained(model_dir, add_prefix_space=True)
    except ValueError:
        return PreTrainedTokenizerFast.from_pretrained(model_dir, add_prefix_space=True)

# Same word segmenter the models were evaluated with: keeps 03/04/2021, a.b@c.com, 555-1234 as one word.
_WORD = re.compile(r"\w+(?:[-/.:@'+]\w+)*|[^\w\s]")


class PhiTagger:
    def __init__(self, model_dir, device=None, max_len=512, batch_size=16):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = load_tokenizer(model_dir)
        self.m = AutoModelForTokenClassification.from_pretrained(model_dir).to(device).eval()
        self.id2label = self.m.config.id2label
        self.dev, self.max_len, self.bs = device, max_len, batch_size
        self._nsub = {}

    def _n(self, w):
        if w not in self._nsub:
            self._nsub[w] = max(1, len(self.tok(w, add_special_tokens=False)["input_ids"]))
        return self._nsub[w]

    def _tag_words(self, words):
        out = [("O", 1.0)] * len(words)
        wins, cur, n = [], [], 0
        for i, w in enumerate(words):
            k = self._n(w)
            if cur and n + k > self.max_len - 2:
                wins.append(cur); cur, n = [], 0
            cur.append(i); n += k
        if cur:
            wins.append(cur)
        for b in range(0, len(wins), self.bs):
            batch = wins[b:b + self.bs]
            enc = self.tok([[words[i] for i in w] for w in batch], is_split_into_words=True, truncation=True,
                           max_length=self.max_len, padding=True, return_tensors="pt").to(self.dev)
            with torch.no_grad():
                conf, arg = self.m(**enc).logits.softmax(-1).max(-1)
            conf, arg = conf.cpu().tolist(), arg.cpu().tolist()
            for r, w in enumerate(batch):
                seen = set()
                for pos, wi in enumerate(enc.word_ids(r)):
                    if wi is None or wi in seen:
                        continue
                    seen.add(wi); out[w[wi]] = (self.id2label[arg[r][pos]], conf[r][pos])
        return out

    def predict(self, text):
        ws = [(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)]
        tagged = self._tag_words([w for w, _, _ in ws])
        spans, cur = [], None
        for (_, s, e), (t, p) in zip(ws, tagged):
            lab = t[2:] if t != "O" else None
            if lab and (t.startswith("B-") or cur is None or cur[2] != lab):
                if cur:
                    spans.append(cur)
                cur = [s, e, lab, [p]]
            elif lab:
                cur[1] = e; cur[3].append(p)
            else:
                if cur:
                    spans.append(cur)
                cur = None
        if cur:
            spans.append(cur)
        return [{"start": s, "end": e, "label": lab, "text": text[s:e], "conf": round(sum(ps) / len(ps), 4)}
                for s, e, lab, ps in spans]


def mask(text, spans):
    for sp in sorted(spans, key=lambda x: -x["start"]):
        text = text[:sp["start"]] + f"<{sp['label']}>" + text[sp["end"]:]
    return text


def read_inputs(src):
    if src == "-":
        yield "stdin", sys.stdin.read(); return
    p = Path(src)
    if p.is_dir():
        for f in sorted(p.glob("*.txt")):
            yield f.stem, f.read_text(encoding="utf-8")
    elif p.suffix == ".jsonl":
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                r = json.loads(line); yield str(r.get("doc_id", i)), r["text"]
    else:
        yield p.stem, p.read_text(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", help="JSON output path (default: print to stdout)")
    ap.add_argument("--mask", action="store_true", help="also emit masked text (<LABEL> placeholders)")
    ap.add_argument("--min-conf", type=float, default=0.0, help="drop spans below this confidence (default keep all)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    tg = PhiTagger(a.model_dir, a.device)
    res, masked = {}, {}
    for doc_id, text in read_inputs(a.input):
        sp = [s for s in tg.predict(text) if s["conf"] >= a.min_conf]
        res[doc_id] = sp
        if a.mask:
            masked[doc_id] = mask(text, sp)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
        if a.mask:
            Path(a.out).with_suffix(".masked.json").write_text(json.dumps(masked, indent=1))
        print(f"wrote {a.out}: {len(res)} docs, {sum(map(len, res.values()))} spans", file=sys.stderr)
    else:
        print(json.dumps(masked if a.mask else res, indent=1))


if __name__ == "__main__":
    main()
