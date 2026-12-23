from common import ratio, require
from retrieval import gold


TARGETS = dict(faithfulness=.95, citation_precision=.95, relevance=.90, citation_recall=.90, issue_coverage=.90)


def citations(cases, rows, level):
    cut = (lambda k: k.rsplit(":", 1)[0]) if level == "article" else (lambda k: k)
    hit = cited = wanted = 0
    for c in cases:
        expected, found = {cut(k) for k in gold(c)}, {cut(k) for k in rows[c["id"]]["citations"]}
        hit += len(expected & found)
        cited += len(found)
        wanted += len(expected)
    return dict(precision=ratio(hit, cited), recall=ratio(hit, wanted))


def summarize(cases, rows, review):
    by_id = {c["id"]: c for c in cases}
    sample = review["cases"]
    require(len({s["id"] for s in sample}) == len(sample) >= 30, "Sample too small or repeated")
    require({by_id[s["id"]]["type"] for s in sample} == {c["type"] for c in cases}, "Sample misses a group")
    for s in sample:
        points = len(by_id[s["id"]]["required_points"])
        require(0 <= s["supported"] <= s["claims"] and s["relevance"] in (0, .5, 1)
                and 0 <= s["points_covered"] <= points, s["id"])
    claims = sum(s["claims"] for s in sample)
    supported = sum(s["supported"] for s in sample)
    status = {}
    for c in cases:
        for name in ("all", c["type"]):
            status.setdefault(name, []).append(rows[c["id"]]["status"] in c["acceptable_overall_statuses"])
    values = dict(
        faithfulness=ratio(supported, claims),
        hallucination=ratio(claims - supported, claims),
        relevance=ratio(sum(s["relevance"] for s in sample), len(sample)),
        issue_coverage=ratio(sum(s["points_covered"] for s in sample),
                             sum(len(by_id[s["id"]]["required_points"]) for s in sample)),
    )
    clause = citations(cases, rows, "clause")
    values.update(citation_precision=clause["precision"], citation_recall=clause["recall"])
    targets = {m: dict(target=t, value=values[m]["value"], met=values[m]["value"] >= t) for m, t in TARGETS.items()}
    targets["hallucination"] = dict(target=.05, value=values["hallucination"]["value"],
                                    met=values["hallucination"]["value"] <= .05)
    return dict(
        sample=dict(cases=len(sample), claims=claims,
                    prohibited=[s["id"] for s in sample if s["prohibited_found"]],
                    **{m: values[m] for m in ("faithfulness", "hallucination", "relevance", "issue_coverage")}),
        status_accuracy={k: ratio(sum(v), len(v)) for k, v in status.items()},
        status_mismatches=[dict(id=c["id"], got=rows[c["id"]]["status"], expected=c["acceptable_overall_statuses"])
                           for c in cases if rows[c["id"]]["status"] not in c["acceptable_overall_statuses"]],
        citations=dict(clause=clause, article=citations(cases, rows, "article"),
                       quote_integrity=ratio(sum(r["quotes_in_context"] for r in rows.values()),
                                             sum(r["quotes"] for r in rows.values()))),
        targets=targets,
    )
