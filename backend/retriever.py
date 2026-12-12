import logging
import re
import sys
from collections import Counter, defaultdict

from backend.embeddings import embed_texts
from backend.vector_store import VectorStore
from database.db import Database


def _get_terminal_logger() -> logging.Logger:
    logger = logging.getLogger("docunest.terminal")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[DocuNest DEBUG] %(message)s"))
        logger.addHandler(handler)
    return logger


def _log_retrieval_debug(
    doc_ids: list[str] | None,
    faiss_ntotal: int,
    sqlite_chunk_count: int,
    results: list[dict],
) -> None:
    logger = _get_terminal_logger()
    logger.info("selected_doc_ids=%s", doc_ids)
    logger.info("faiss_vectors=%d", faiss_ntotal)
    logger.info("sqlite_chunks_for_selection=%d", sqlite_chunk_count)
    logger.info(
        "top_k_chunks=%s",
        [(row["chunk_id"], round(float(row["score"]), 4)) for row in results],
    )
    for rank, row in enumerate(results, start=1):
        preview = row["text"][:200].replace("\n", " ")
        logger.info(
            "chunk[%d] id=%s score=%.4f text=%r",
            rank,
            row["chunk_id"],
            float(row["score"]),
            preview,
        )


def _query_variants(query: str) -> list[str]:
    """Split comparison questions into focused retrieval queries."""
    variants = [query.strip()]
    difference = re.search(
        r"\bdifference\s+between\s+(.+?)\s+and\s+(.+?)(?:\?|$)",
        query,
        flags=re.IGNORECASE,
    )
    if difference:
        variants.extend((difference.group(1).strip(), difference.group(2).strip()))
    else:
        comparison = re.search(
            r"\b(?:than|compared\s+to|versus|vs\.?)\b",
            query,
            flags=re.IGNORECASE,
        )
        if comparison:
            left = query[: comparison.start()].strip(" ,;:")
            right = query[comparison.end() :].strip(" ,;:")
            if left and right:
                variants.extend((left, right))

    temporal = re.search(
        r"\b(?:now|currently|today)\s*,?\s+and\s+(from|starting|after)\b",
        query,
        flags=re.IGNORECASE,
    )
    if temporal:
        current_part = query[: temporal.start()].strip(" ,;:")
        future_part = f"{temporal.group(1)} {query[temporal.end():].strip(' ,;:')}"
        topic = re.sub(
            r"^(?:what(?:'s| is)?|how(?: long)?(?: is)?|tell me)\s+(?:the\s+)?",
            "",
            current_part,
            flags=re.IGNORECASE,
        )
        topic = re.sub(
            r"\b(?:now|currently|today)\s*$",
            "",
            topic,
            flags=re.IGNORECASE,
        ).strip()
        if topic and future_part:
            variants.extend((current_part, f"{topic} {future_part}"))

    unique = []
    seen = set()
    for variant in variants:
        normalized = variant.casefold().strip()
        if normalized and normalized not in seen:
            unique.append(variant)
            seen.add(normalized)
    return unique


def _retrieve_candidates(
    query: str,
    db: Database,
    store: VectorStore,
    candidate_count: int,
    doc_ids: list[str] | None,
) -> list[dict]:
    sqlite_chunk_count, _ = db.get_chunk_stats(doc_ids)
    if store.index.ntotal == 0 or doc_ids == []:
        return []

    query_vector = embed_texts([query])
    fetch_count = store.index.ntotal if doc_ids is not None else candidate_count
    scores, indices = store.search(query_vector, fetch_count)
    valid_indices = [int(index) for index in indices if int(index) >= 0]
    if not valid_indices:
        return []

    with db.connection() as con:
        if doc_ids is not None:
            placeholders = ",".join("?" for _ in doc_ids)
            rows = con.execute(
                "SELECT chunk_id, doc_id, doc_name, page, chunk_index, text "
                f"FROM chunks WHERE doc_id IN ({placeholders})",
                doc_ids,
            ).fetchall()
        else:
            placeholders = ",".join("?" for _ in valid_indices)
            rows = con.execute(
                "SELECT chunk_id, doc_id, doc_name, page, chunk_index, text "
                f"FROM chunks WHERE chunk_id IN ({placeholders})",
                valid_indices,
            ).fetchall()

    by_id = {int(row["chunk_id"]): dict(row) for row in rows}
    available_per_doc = Counter(row["doc_id"] for row in by_id.values())
    required_per_doc = {
        doc_id: min(2, available_per_doc[doc_id])
        for doc_id in (doc_ids or [])
        if available_per_doc[doc_id]
    }
    found_per_doc: Counter = Counter()
    results = []
    for score, index in zip(scores, indices, strict=False):
        chunk = by_id.get(int(index))
        if chunk:
            chunk["score"] = float(score)
            results.append(chunk)
            found_per_doc[chunk["doc_id"]] += 1
            enough_candidates = len(results) >= candidate_count
            enough_document_coverage = all(
                found_per_doc[doc_id] >= count
                for doc_id, count in required_per_doc.items()
            )
            if enough_candidates and enough_document_coverage:
                break

    if not results:
        _log_retrieval_debug(doc_ids, store.index.ntotal, sqlite_chunk_count, [])
    return results


def _select_results(
    candidates: list[dict],
    top_k: int,
    doc_ids: list[str] | None,
    diverse: bool,
) -> list[dict]:
    ranked = sorted(candidates, key=lambda row: row["score"], reverse=True)
    if not diverse or not doc_ids or len(set(doc_ids)) < 2:
        return ranked[:top_k]

    by_doc: dict[str, list[dict]] = defaultdict(list)
    for row in ranked:
        by_doc[row["doc_id"]].append(row)

    selected_by_id = {}
    for doc_id in dict.fromkeys(doc_ids):
        for row in by_doc.get(doc_id, [])[:2]:
            selected_by_id[row["chunk_id"]] = row

    result_limit = max(top_k, len(selected_by_id))
    for row in ranked:
        if len(selected_by_id) >= result_limit:
            break
        selected_by_id[row["chunk_id"]] = row
    return sorted(selected_by_id.values(), key=lambda row: row["score"], reverse=True)


def retrieve(
    query: str,
    db: Database,
    store: VectorStore,
    top_k: int = 8,
    doc_ids: list[str] | None = None,
    diverse: bool = True,
) -> list[dict]:
    """Retrieve grounded chunks, optionally filtering by document IDs."""
    if top_k <= 0:
        return []
    normalized_doc_ids = [str(doc_id) for doc_id in doc_ids] if doc_ids is not None else None
    sqlite_chunk_count, _ = db.get_chunk_stats(normalized_doc_ids)

    if store.index.ntotal == 0 or normalized_doc_ids == []:
        _log_retrieval_debug(normalized_doc_ids, store.index.ntotal, sqlite_chunk_count, [])
        return []

    candidate_count = max(16, 2 * top_k)
    candidates_by_id = {}
    for variant in _query_variants(query):
        for chunk in _retrieve_candidates(
            variant,
            db,
            store,
            candidate_count,
            normalized_doc_ids,
        ):
            chunk_id = chunk["chunk_id"]
            previous = candidates_by_id.get(chunk_id)
            if previous is None or chunk["score"] > previous["score"]:
                candidates_by_id[chunk_id] = chunk

    results = _select_results(
        list(candidates_by_id.values()),
        top_k,
        normalized_doc_ids,
        diverse,
    )

    _log_retrieval_debug(normalized_doc_ids, store.index.ntotal, sqlite_chunk_count, results)
    return results
