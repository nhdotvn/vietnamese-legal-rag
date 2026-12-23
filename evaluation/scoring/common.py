import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "evaluation"


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def require(value, message):
    if not value:
        raise ValueError(message)


def ratio(n, d):
    return dict(numerator=n, denominator=d, value=round(n / d, 6) if d else None)
