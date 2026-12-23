import math
from statistics import median
from common import ratio, require


def latency(values):
    ordered = sorted(values)
    require(ordered and all(math.isfinite(v) and v >= 0 for v in ordered), "Invalid timings")

    def rank(share):
        return round(ordered[math.ceil(share * len(ordered)) - 1], 3)

    return dict(n=len(ordered), p50=round(median(ordered), 3), p95=rank(.95), p99=rank(.99))


def holdout(traces):
    turns, stages = [], {}
    fallback = reranks = repairs = 0
    for t in traces:
        turns.append(t["seconds"])
        for call in t["calls"]:
            stages.setdefault(call["stage"], []).append(call["seconds"])
        for event in t["retrieval"]:
            if event["stage"] == "rerank" and "elapsed_seconds" in event:
                stages.setdefault("tei_rerank", []).append(event["elapsed_seconds"])
                reranks += 1
                fallback += event["outcome"] != "ranked"
        names = [c["stage"] for c in t["calls"]]
        repairs += max(names.count("grounded_answer") - len(t["issues"]), 0)
    failed = [t["id"] for t in traces if t["error"] or any(i["error"] for i in t["issues"])]
    stats = {k: latency(v) for k, v in sorted(stages.items())}
    return dict(
        turn=latency(turns),
        verified_content=latency(turns),
        stages=stats,
        slowest_by_p95=max(stats, key=lambda k: stats[k]["p95"]),
        answer_regenerations=repairs,
        errors=dict(**ratio(len(failed), len(traces)), ids=failed),
        rerank_fallback=ratio(fallback, reranks),
        targets=dict(p50=dict(target=15, value=latency(turns)["p50"], met=latency(turns)["p50"] < 15),
                     p95=dict(target=30, value=latency(turns)["p95"], met=latency(turns)["p95"] < 30),
                     error_rate=dict(target=.01, value=round(len(failed) / len(traces), 4),
                                     met=len(failed) / len(traces) < .01)),
    )
