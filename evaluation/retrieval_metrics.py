def context_precision(relevant_ids: set[str], retrieved_ids: list[str]) -> float:
    if not retrieved_ids:
        return 0.0
    hits = sum(chunk_id in relevant_ids for chunk_id in retrieved_ids)
    return hits / len(retrieved_ids)


def context_recall(relevant_ids: set[str], retrieved_ids: list[str]) -> float:
    if not relevant_ids:
        return 0.0
    return len(relevant_ids.intersection(retrieved_ids)) / len(relevant_ids)


def hit_rate_at_k(relevance: list[set[str]], retrieved: list[list[str]]) -> float:
    hits = sum(bool(rel.intersection(rankings)) for rel, rankings in zip(relevance, retrieved, strict=True))
    return hits / len(relevance) if relevance else 0.0


def mean_reciprocal_rank(relevance: list[set[str]], retrieved: list[list[str]]) -> float:
    reciprocal_ranks = []
    for relevant, rankings in zip(relevance, retrieved, strict=True):
        rank = next((i for i, chunk_id in enumerate(rankings, start=1) if chunk_id in relevant), 0)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
    return sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0
