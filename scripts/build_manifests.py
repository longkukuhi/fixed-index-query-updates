"""Build ordered evaluation IDs from the frozen panel or upstream metadata."""

import argparse
import csv
import gzip
import hashlib
import json
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
GALLERY_COLUMNS = ("gallery_index", "candidate_id")
POSITIVE_COLUMNS = ("query_index", "query_id", "gallery_index", "positive_id")


def open_metadata(path, mode):
    opener = gzip.open if path.suffix == ".gz" else open
    if mode == "rb":
        return opener(path, mode)
    return opener(path, mode, encoding="utf-8")


def verified_input(source_root, spec):
    path = source_root / spec["path"]
    if not path.is_file():
        path = path.with_suffix(path.suffix + ".gz")
    with open_metadata(path, "rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"Input does not match the frozen SHA-256: {path}")
    return path


def jsonl(path):
    with open_metadata(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def mbeir(inputs):
    qrels = None
    if "qrels" in inputs:
        qrels = {}
        with open_metadata(inputs["qrels"], "rt") as stream:
            for line in stream:
                qid, _, did, relevance, *_ = line.split()
                if float(relevance) > 0:
                    qrels.setdefault(qid, set()).add(did)

    def queries():
        for row in jsonl(inputs["queries"]):
            qid = str(row["qid"])
            positives = [
                str(candidate["did"] if isinstance(candidate, dict) else candidate)
                for candidate in row["pos_cand_list"]
            ]
            if qrels is not None and qrels.pop(qid, None) != set(positives):
                raise ValueError(f"M-BEIR qrels do not match the positives for {qid}")
            yield qid, positives
        if qrels:
            raise ValueError("Some qrels have no query in the evaluation split")

    def candidates():
        for row in jsonl(inputs["gallery"]):
            if row["modality"] != "image":
                raise ValueError(f"Expected an image gallery item for {row['did']}")
            yield str(row["did"])

    return candidates(), queries()


def rsicd(path):
    with open_metadata(path, "rt") as stream:
        images = [row for row in json.load(stream)["images"] if row["split"] == "test"]

    def image_id(row):
        return str(row["cocoid"] if "cocoid" in row else row["imgid"])

    candidates = (image_id(row) for row in images)
    queries = ((str(caption["sentid"]), (image_id(row),))
               for row in images for caption in row["sentences"])
    return candidates, queries


def coco(path):
    candidates = {}
    queries = []
    with path.open(newline="", encoding="utf-8") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if i != int(row["query_index"]):
                raise ValueError("COCO query order does not match its frozen index")
            index = int(row["gallery_index"])
            did = row["positive_id"]
            if candidates.setdefault(index, did) != did:
                raise ValueError(f"Conflicting COCO candidate IDs at gallery index {index}")
            queries.append((row["query_id"], (did,)))
    if sorted(candidates) != list(range(len(candidates))):
        raise ValueError("COCO gallery indices are not contiguous")
    return (candidates[i] for i in range(len(candidates))), queries


def write_manifests(folder, candidates, queries, spec):
    candidate_indices = {}
    with (folder / "gallery_ids.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(GALLERY_COLUMNS)
        for did in candidates:
            if did in candidate_indices:
                raise ValueError(f"Duplicate gallery candidate {did}")
            index = len(candidate_indices)
            candidate_indices[did] = index
            writer.writerow((index, did))

    query_ids = set()
    pairs = 0
    with (folder / "positives.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(POSITIVE_COLUMNS)
        for index, (qid, positives) in enumerate(queries):
            if qid in query_ids or not positives or len(positives) != len(set(positives)):
                raise ValueError(f"Duplicate query or invalid positives for {qid}")
            query_ids.add(qid)
            for did in positives:
                writer.writerow((index, qid, candidate_indices[did], did))
                pairs += 1
    counts = len(query_ids), len(candidate_indices), pairs
    expected = spec["queries"], spec["gallery_images"], spec["positive_pairs"]
    if counts != expected:
        raise ValueError(f"Coverage mismatch. Expected {expected}, found {counts}.")
    return counts


def main():
    specs = json.loads((REPO_ROOT / "data_sources.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=specs)
    parser.add_argument("--source-dir", type=Path, help="Directory containing the upstream metadata paths")
    parser.add_argument("--output", type=Path, required=True, help="New output directory for CSV manifests")
    args = parser.parse_args()
    spec = specs[args.dataset]
    if args.output.exists():
        parser.error("Choose a new output directory")
    if args.dataset == "coco_heldout":
        candidates, queries = coco(REPO_ROOT / spec["split"])
    else:
        if args.source_dir is None:
            parser.error("--source-dir is required for this dataset")
        inputs = {role: verified_input(args.source_dir, file) for role, file in spec["inputs"].items()}
        if args.dataset == "rsicd_test":
            candidates, queries = rsicd(inputs["annotations"])
        else:
            candidates, queries = mbeir(inputs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / "manifests"
        staged.mkdir()
        count = write_manifests(staged, candidates, queries, spec)
        staged.rename(args.output)
    print(f"{args.dataset}: {count[0]:,} queries, {count[1]:,} candidates, {count[2]:,} positive pairs")


if __name__ == "__main__":
    main()
