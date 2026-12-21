
import json
import time
from pathlib import Path

from datasets import load_dataset


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_PATH = Path("data/raw/combined_10B.txt")
MANIFEST_PATH = Path("data/raw/combined_10B_manifest.json")

EOS_TEXT = "<|endoftext|>"

# Approximate document allocations, NOT token counts.
TARGET_DOCUMENTS = {
    "fineweb": 7_000_000,
    "fineweb_edu": 1_000_000,
    "dolma": 2_000_000,
}

FINEWEB_ID = "HuggingFaceFW/fineweb"
FINEWEB_CONFIG = "sample-10BT"

FINEWEB_EDU_ID = "HuggingFaceFW/fineweb-edu"
FINEWEB_EDU_CONFIG = "sample-10BT"

DOLMA_ID = "devingulliver/dolma-v1_6-sample"

# Larger batches reduce Python overhead.
BATCH_SIZE = 512

MAX_DOCUMENT_CHARS = 250_000
MIN_DOCUMENT_CHARS = 100

LOG_EVERY_DOCUMENTS = 50_000

# 16 MiB output buffer.
OUTPUT_BUFFER_SIZE = 16 * 1024 * 1024


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_document(text):

    if not isinstance(text, str):
        return ""

    # Only perform cleaning that is actually necessary.
    # Avoid split() and join(), which are expensive on large text.
    if "\x00" in text:
        text = text.replace("\x00", "")

    # Prevent accidental document separators.
    if EOS_TEXT in text:
        text = text.replace(EOS_TEXT, "< |endoftext| >")

    return text.strip()


def get_text(example):

    if not isinstance(example, dict):
        return ""

    text = example.get("text", "")

    return text if isinstance(text, str) else ""


# ============================================================
# LOAD DATASETS
# ============================================================

def load_streams():

    print("Opening FineWeb stream...")

    fineweb = load_dataset(
        FINEWEB_ID,
        name=FINEWEB_CONFIG,
        split="train",
        streaming=True,
    )

    print("Opening FineWeb-Edu stream...")

    fineweb_edu = load_dataset(
        FINEWEB_EDU_ID,
        name=FINEWEB_EDU_CONFIG,
        split="train",
        streaming=True,
    )

    print("Opening Dolma stream...")

    dolma = load_dataset(
        DOLMA_ID,
        split="train",
        streaming=True,
    )

    return {
        "fineweb": iter(fineweb),
        "fineweb_edu": iter(fineweb_edu),
        "dolma": iter(dolma),
    }


# ============================================================
# READ DOCUMENT BATCHES
# ============================================================

def read_document_batch(iterator, batch_size):

    documents = []
    exhausted = False
    documents_seen = 0

    while len(documents) < batch_size:

        try:
            example = next(iterator)

        except StopIteration:
            exhausted = True
            break

        documents_seen += 1

        text = get_text(example)

        if not text:
            continue

        text = clean_document(text)

        if len(text) < MIN_DOCUMENT_CHARS:
            continue

        if len(text) > MAX_DOCUMENT_CHARS:
            continue

        documents.append(text)

    return documents, exhausted, documents_seen


# ============================================================
# BUILD CORPUS
# ============================================================

def main():

    start_time = time.time()

    print("Loading datasets...")

    streams = load_streams()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    documents_seen = {
        name: 0 for name in TARGET_DOCUMENTS
    }

    documents_written = {
        name: 0 for name in TARGET_DOCUMENTS
    }

    characters_written = {
        name: 0 for name in TARGET_DOCUMENTS
    }

    exhausted_sources = []

    total_documents = 0
    total_characters = 0

    last_log_documents = 0

    active_sources = [
        name
        for name in TARGET_DOCUMENTS
        if TARGET_DOCUMENTS[name] > 0
    ]

    print("\nStarting corpus construction...")
    print(f"Batch size: {BATCH_SIZE:,}")
    print(
        f"Target documents: "
        f"{sum(TARGET_DOCUMENTS.values()):,}"
    )
    print(f"Output: {OUTPUT_PATH}\n")

    # Binary writing avoids repeated text encoding and
    # Windows newline translation.
    with open(
        OUTPUT_PATH,
        "wb",
        buffering=OUTPUT_BUFFER_SIZE,
    ) as output_file:

        while active_sources:

            for source_name in list(active_sources):

                remaining = (
                    TARGET_DOCUMENTS[source_name]
                    - documents_written[source_name]
                )

                if remaining <= 0:

                    active_sources.remove(source_name)
                    continue

                batch_size = min(BATCH_SIZE, remaining)

                documents, exhausted, seen = read_document_batch(
                    streams[source_name],
                    batch_size,
                )

                documents_seen[source_name] += seen

                # Build one string for the entire batch.
                # No tokenisation takes place here.
                batch_text = "".join(
                    document + "\n" + EOS_TEXT + "\n"
                    for document in documents
                )

                # Encode and write the batch once.
                if batch_text:
                    output_file.write(
                        batch_text.encode("utf-8")
                    )

                batch_documents = len(documents)
                batch_characters = len(batch_text)

                documents_written[source_name] += batch_documents
                characters_written[source_name] += batch_characters

                total_documents += batch_documents
                total_characters += batch_characters

                # Progress reporting.
                if (
                    total_documents - last_log_documents
                    >= LOG_EVERY_DOCUMENTS
                ):

                    output_file.flush()

                    elapsed = time.time() - start_time

                    documents_per_sec = (
                        total_documents / elapsed
                        if elapsed > 0
                        else 0
                    )

                    print(
                        f"\nDocuments: {total_documents:,}"
                        f" | Characters: {total_characters:,}"
                        f" | Speed: {documents_per_sec:,.0f} docs/sec"
                        f" | Elapsed: {elapsed / 3600:.2f} hours"
                    )

                    for name in TARGET_DOCUMENTS:

                        print(
                            f"  {name}: "
                            f"{documents_written[name]:,} / "
                            f"{TARGET_DOCUMENTS[name]:,}"
                        )

                    last_log_documents = total_documents

                # Handle exhausted datasets.
                if exhausted and source_name in active_sources:

                    active_sources.remove(source_name)
                    exhausted_sources.append(source_name)

                    print(f"{source_name} stream exhausted.")

    # ========================================================
    # FINAL REPORT
    # ========================================================

    elapsed = time.time() - start_time

    documents_per_sec = (
        total_documents / elapsed
        if elapsed > 0
        else 0
    )

    manifest = {
        "target_documents": TARGET_DOCUMENTS,
        "documents_seen": documents_seen,
        "documents_written": documents_written,
        "characters_written": characters_written,
        "total_documents": total_documents,
        "total_characters": total_characters,
        "exhausted_sources": exhausted_sources,
        "batch_size": BATCH_SIZE,
        "elapsed_seconds": elapsed,
        "average_documents_per_second": documents_per_sec,
        "output": str(OUTPUT_PATH),
    }

    with open(
        MANIFEST_PATH,
        "w",
        encoding="utf-8",
    ) as manifest_file:

        json.dump(
            manifest,
            manifest_file,
            indent=4,
        )

    print("\n" + "=" * 60)
    print("CORPUS CONSTRUCTION COMPLETE")
    print("=" * 60)

    for name in TARGET_DOCUMENTS:

        print(
            f"{name}: "
            f"{documents_written[name]:,} / "
            f"{TARGET_DOCUMENTS[name]:,}"
        )

    print(f"\nTotal documents: {total_documents:,}")
    print(f"Total characters: {total_characters:,}")

    print(
        f"Average speed: "
        f"{documents_per_sec:,.0f} documents/sec"
    )

    print(
        f"Elapsed time: "
        f"{elapsed / 3600:.2f} hours"
    )

    print(f"\nCorpus saved to: {OUTPUT_PATH}")
    print(f"Manifest saved to: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
