"""Opt-in, request-local retrieval artifacts. Never emit raw data to logs."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, is_dataclass


_collector = ContextVar("private_retrieval_trace", default=None)


@contextmanager
def capture_retrieval_trace():
    records = []
    token = _collector.set(records)
    try:
        yield records
    finally:
        _collector.reset(token)


def record_retrieval(stage, **fields):
    records = _collector.get()
    if records is not None:
        records.append({"stage": stage, **fields})


def record_ranking(stage, candidates, **fields):
    if _collector.get() is not None:
        record_retrieval(stage, candidates=[
            {"rank": rank, **(asdict(item) if is_dataclass(item) else item)}
            for rank, item in enumerate(candidates, 1)
        ], **fields)
