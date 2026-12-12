"""Convert character-offset NER annotations from an Annotation Lab export to BIO CoNLL."""
from __future__ import annotations

import argparse
import json
import re
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile

from steps.conllio import DOC

TOKEN_PATTERNS = {
    "keep": re.compile(r"\w+(?:['’/]\w+)*|[^\w\s]"),
    "split": re.compile(r"\w+(?:['’]\w+)*|[^\w\s]"),
}
LINE_BREAK = re.compile(r"[\r\n\u0085\u2028\u2029]")
SELECTIONS = ("prefer_gold", "gold_only", "latest")


def completion_for(task, selection):
    candidates = [
        item for key in ("completions", "annotations") for item in (task.get(key) or [])
        if isinstance(item.get("result"), list)
        and not (item.get("was_cancelled") or item.get("skipped") or item.get("draft"))
    ]
    gold = [item for item in candidates if item.get("honeypot") or item.get("ground_truth")]
    if selection != "latest" and gold:
        return gold[-1]
    return candidates[-1] if candidates and selection != "gold_only" else None


def utf16_indexes(text):
    """Map UTF-16 code-unit boundaries to Python character indexes."""
    indexes = {0: 0}
    offset = 0
    for i, char in enumerate(text, 1):
        offset += 1 + (ord(char) > 0xFFFF)
        indexes[offset] = i
    return indexes


def spans_for(text, result, excluded):
    raw = []
    for row in result:
        if row.get("type") != "labels":
            continue
        value = row["value"]
        labels = {"".join(label.split()) for label in value["labels"]} - excluded
        if not labels:
            continue
        if len(labels) != 1 or "" in labels or "O" in labels:
            raise ValueError("a labeled span must have one valid entity label after exclusions")
        start, end = value["start"], value["end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("a labeled span has invalid start/end offsets")
        surface = value.get("text")
        if surface is not None and not isinstance(surface, str):
            raise ValueError("the text of a labeled span must be a string")
        raw.append((start, end, labels.pop(), surface))

    def aligned(indexes=None):
        spans = []
        whitespace_spans = 0
        for start, end, label, surface in raw:
            a, b = (indexes.get(start), indexes.get(end)) if indexes is not None else (start, end)
            if a is None or b is None or b > len(text):
                return None
            chunk = text[a:b]
            if surface is not None and chunk.strip() != surface.strip():
                return None
            if not chunk.strip():
                whitespace_spans += 1
                continue
            spans.append((a + len(chunk) - len(chunk.lstrip()), b - len(chunk) + len(chunk.rstrip()), label))
        return spans, whitespace_spans

    result = aligned()
    utf16 = False
    if result is None and any(ord(char) > 0xFFFF for char in text):
        result = aligned(utf16_indexes(text))
        utf16 = result is not None
    if result is None:
        raise ValueError("annotation offsets do not match the exported span text")
    spans, whitespace_spans = result
    spans = sorted(set(spans))
    if any(b > next_a for (_, b, _), (next_a, _, _) in zip(spans, spans[1:])):
        raise ValueError("overlapping annotations cannot be represented as a single BIO label per token")
    return spans, utf16, whitespace_spans


def tagged_tokens(text, spans, slash_mode="keep"):
    """Tokenize disjoint unlabeled and labeled ranges using their original offsets."""
    pattern = TOKEN_PATTERNS[slash_mode]
    cursor = 0
    for entity, (start, end, label) in enumerate(spans):
        for token in pattern.finditer(text, cursor, start):
            yield token, "O", None
        for i, token in enumerate(pattern.finditer(text, start, end)):
            yield token, ("I-" if i else "B-") + label, entity
        cursor = end
    for token in pattern.finditer(text, cursor):
        yield token, "O", None


def task_order(item):
    position, task = item
    task_id = str(task.get("id", position)) if isinstance(task, dict) else ""
    return (0, int(task_id)) if task_id.isdecimal() else (1, position)


def clinical_pipeline(cfg):
    from steps.common import C, start_spark
    spark = start_spark(cfg if cfg is not None else C.load())
    from pyspark.ml import PipelineModel
    from sparknlp.annotator import PerceptronModel, RegexTokenizer
    from sparknlp.base import DocumentAssembler

    # Only split on the separators we insert between already aligned tokens.
    doc = DocumentAssembler().setInputCol("text").setOutputCol("document")
    tok = (RegexTokenizer().setInputCols(["document"]).setOutputCol("token")
           .setPattern(r"\s+").setPositionalMask(True))
    pos = (PerceptronModel.pretrained("pos_clinical", "en", "clinical/models")
           .setInputCols(["document", "token"]).setOutputCol("pos"))
    model = PipelineModel(stages=[doc, tok, pos])

    def annotate(sentences):
        frame = spark.createDataFrame(list(enumerate(sentences)), ["idx", "text"])
        result = model.transform(frame).selectExpr("idx", "token.result as token", "pos.result as pos")
        return sorted(result.collect(), key=lambda row: row.idx)

    return annotate


def write_batch(handle, batch, pipeline):
    words = [[word for word, _ in rows] for _, rows in batch]
    if pipeline is not None:
        results = pipeline([" ".join(sentence) for sentence in words])
        if len(results) != len(batch):
            raise ValueError("POS model returned a different number of sentences")
    for i, (header, rows) in enumerate(batch):
        tags = ["X"] * len(rows)
        if pipeline is not None:
            tags = results[i]["pos"]
            if results[i]["token"] != words[i] or len(tags) != len(rows):
                raise ValueError("POS model changed the aligned tokens")
        handle.write(header)
        for (word, bio), tag in zip(rows, tags):
            handle.write(f"{word} {tag} {tag} {bio}\n")
        handle.write("\n")


def convert(source: Path, output: Path, *, selection="prefer_gold", sentences="lines", excluded=(), replace=False, progress=None,
            pos="clinical", cfg=None, slash_mode="keep") -> dict:
    """Write one document per completed task and publish the output only after validation."""
    if slash_mode not in TOKEN_PATTERNS:
        raise ValueError("invalid slash mode")
    if pos not in ("clinical", "none"):
        raise ValueError("invalid POS mode")
    if selection not in SELECTIONS or sentences not in ("lines", "document"):
        raise ValueError("invalid completion selection or sentence mode")
    if source.resolve() == output.resolve():
        raise ValueError("input and output must be different files")
    if output.exists() and not replace:
        raise FileExistsError(f"{output.name} already exists. Choose another output name or enable Replace.")
    with source.open(encoding="utf-8-sig") as handle:
        tasks = json.load(handle)
    if isinstance(tasks, dict):
        tasks = tasks.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("expected an Annotation Lab JSON export with a non-empty list of tasks")

    excluded = {"".join(label.split()) for label in excluded}
    counts = dict(tasks=len(tasks), documents=0, entities=0, tokens=0, gold=0, other_completed=0, skipped=0,
                  utf16_documents=0, whitespace_spans_skipped=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, prefix=".alab-", suffix=".tmp", delete=False) as handle:
            tmp = Path(handle.name)
            batch = []
            pipeline = None
            for number, (position, task) in enumerate(sorted(enumerate(tasks, 1), key=task_order), 1):
                if progress and number % 100 == 0:
                    progress(number - 1, len(tasks))
                try:
                    task_id = task.get("id", position)
                    completion = completion_for(task, selection)
                    if completion is None:
                        counts["skipped"] += 1
                        continue
                    data = task["data"]
                    text = data.get("text", data.get("longText"))
                    if not isinstance(text, str):
                        raise ValueError("missing data.text or data.longText")
                    spans, utf16, whitespace_spans = spans_for(text, completion["result"], excluded)
                    counts["whitespace_spans_skipped"] += whitespace_spans
                    tokens = tagged_tokens(text, spans, slash_mode)
                    first = next(tokens, None)
                    if first is None:
                        counts["skipped"] += 1
                        continue
                except (AttributeError, KeyError, TypeError, ValueError) as exc:
                    reason = str(exc) if isinstance(exc, ValueError) else "invalid task or annotation structure"
                    raise ValueError(f"Task {position} (position in the export): {reason}") from exc

                doc_id = re.sub(r"\s+", "_", str(task_id)) or str(position)
                if pos == "clinical" and pipeline is None:
                    pipeline = clinical_pipeline(cfg)
                header = f"{DOC} -X- -{doc_id}- O\n\n"
                rows = []
                previous_end, previous_entity = 0, None
                for token, tag, entity in chain((first,), tokens):
                    if (sentences == "lines" and rows and (entity is None or entity != previous_entity)
                            and LINE_BREAK.search(text, previous_end, token.start())):
                        batch.append((header, rows))
                        header, rows = "", []
                        if len(batch) >= 4096:
                            write_batch(handle, batch, pipeline)
                            batch.clear()
                    rows.append((token.group(), tag))
                    previous_end, previous_entity = token.end(), entity
                    counts["tokens"] += 1
                batch.append((header, rows))
                if len(batch) >= 4096:
                    write_batch(handle, batch, pipeline)
                    batch.clear()
                counts["documents"] += 1
                counts["entities"] += len(spans)
                counts["utf16_documents"] += utf16
                is_gold = completion.get("honeypot") or completion.get("ground_truth")
                counts["gold" if is_gold else "other_completed"] += 1
            if batch:
                write_batch(handle, batch, pipeline)
        if not counts["documents"]:
            raise ValueError("no completed tasks with text matched the selected completion mode")
        if replace:
            tmp.replace(output)
        else:
            try:
                output.hardlink_to(tmp)
            except FileExistsError as exc:
                raise FileExistsError(f"{output.name} already exists. Choose another output name or enable Replace.") from exc
        return counts
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--selection", choices=SELECTIONS, default="prefer_gold")
    parser.add_argument("--sentences", choices=("lines", "document"), default="lines")
    parser.add_argument("--pos", choices=("clinical", "none"), default="clinical")
    parser.add_argument("--slash-mode", choices=TOKEN_PATTERNS, default="keep",
                        help="keep 2/22/17 and A/B together (default) or split at every slash")
    parser.add_argument("--exclude", action="append", default=[], metavar="LABEL")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    try:
        summary = convert(args.input, args.output, selection=args.selection, sentences=args.sentences,
                          pos=args.pos, slash_mode=args.slash_mode, excluded=args.exclude, replace=args.replace)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
