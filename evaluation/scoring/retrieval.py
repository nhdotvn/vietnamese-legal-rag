import math


TARGETS = dict(recall20=.95, recall7=.90, mrr=.80, ndcg10=.85, evidence_recall=.90)


RANKED = ("recall20", "recall7", "recall7_before_threshold", "mrr", "mrr_pool", "ndcg10")


PACKED = ("evidence_recall", "usable_recall", "article_evidence_recall")


def gold(case):
    return {f"{r['document_number']}:{r['article'].split()[1]}:{'-' if c == '-' else c.split()[1]}"
            for r in case["expected_citations"] for c in r["clauses"]}


def ndcg(targets, labels, k=10):
    """Binary relevance. Split chunks of one clause count once, at their first position."""
    seen, gain = set(), 0.0
    for position, label in enumerate(labels[:k], 1):
        if label in targets and label not in seen:
            gain += 1 / math.log2(position + 1)
        seen.add(label)
    return gain / sum(1 / math.log2(i + 1) for i in range(1, min(len(targets), k) + 1))


def first_rank(targets, labels):
    return next((1 / i for i, label in enumerate(labels, 1) if label in targets), 0)


def scores(targets, row):
    """Recall is the union over issues. Rank metrics use the best list of the case."""
    def lists(stage):
        return [r["labels"] for r in row["rankings"] if r["stage"] == stage]

    def recall(found):
        return len(targets & set(found)) / len(targets)

    pool, order, selected = lists("pool"), lists("rerank_order"), lists("selected")
    evidence = [label for _, labels in row["evidence"] for label in labels]
    usable = [label for status, labels in row["evidence"] if status == "ready" for label in labels]
    articles = {t.rsplit(":", 1)[0] for t in targets}
    result = dict(evidence_recall=recall(evidence), usable_recall=recall(usable),
                  article_evidence_recall=len(articles & {e.rsplit(":", 1)[0] for e in evidence}) / len(articles))
    if pool:
        result.update(
            recall20=recall(x for labels in pool for x in labels[:20]),
            recall7=recall(x for labels in selected for x in labels[:7]),
            recall7_before_threshold=recall(x for labels in order for x in labels[:7]),
            mrr=max((first_rank(targets, x) for x in order), default=0),
            mrr_pool=max(first_rank(targets, x) for x in pool),
            ndcg10=max((ndcg(targets, x) for x in order), default=0),
        )
    return result


def path_of(row):
    if any(r["stage"] == "pool" for r in row["rankings"]):
        return "ranked"
    return "direct_lookup" if any(labels for _, labels in row["evidence"]) else "no_retrieval"


def summarize(cases, rows):
    sourced = {c["id"]: c for c in cases if c["expected_citations"]}
    values = {i: scores(gold(c), rows[i]) for i, c in sourced.items()}
    groups = {"all": list(sourced)}
    for i, c in sourced.items():
        tags = ["type:" + c["type"], "difficulty:" + c["difficulty"]]
        tags += ["document:" + d for d in sorted({r["document_number"] for r in c["expected_citations"]})]
        for tag in tags:
            groups.setdefault(tag, []).append(i)

    def mean(ids, metric):
        found = [values[i][metric] for i in ids if metric in values[i]]
        return dict(n=len(found), value=round(sum(found) / len(found), 4) if found else None)

    output = {name: dict(cases=len(ids), paths={p: sum(path_of(rows[i]) == p for i in ids)
                                                for p in ("ranked", "direct_lookup", "no_retrieval")},
                         **{m: mean(ids, m) for m in (*RANKED, *PACKED)})
              for name, ids in groups.items()}
    answerable = [i for i, c in sourced.items()
                  if {"answered", "partially_answered"} & set(c["acceptable_overall_statuses"])]
    return dict(
        sourced_cases=len(sourced),
        cases_without_gold=[c["id"] for c in cases if not c["expected_citations"]],
        groups=output,
        answerable=dict(cases=len(answerable), evidence_recall=mean(answerable, "evidence_recall")),
        excluded_from_ranking={p: [i for i in sourced if path_of(rows[i]) == p]
                               for p in ("direct_lookup", "no_retrieval")},
        missed_evidence={i: sorted(gold(c) - {x for _, labels in rows[i]["evidence"] for x in labels})
                         for i, c in sourced.items() if values[i]["evidence_recall"] < 1},
        targets={m: dict(target=t, value=output["all"][m]["value"], met=output["all"][m]["value"] >= t)
                 for m, t in TARGETS.items()},
    )
