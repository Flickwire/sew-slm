import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ARTICLES = [
    {"title": "Volcano", "text": "A volcano is a mountain that has lava coming out of it. Volcanoes are formed by "
                                 "the movement of tectonic plates.\nTypes\nSome volcanoes are extinct."},
    {"title": "Dormant volcano", "text": "Dormant volcanoes are quiet but might erupt again. They are watched."},
    {"title": "Moon", "text": "The Moon is Earth's only natural satellite. It is visible in the night sky."},
    {"title": "Mercury (planet)", "text": "Mercury is the smallest planet in the Solar System. It is closest to the Sun."},
]


@pytest.fixture
def articles_path(tmp_path):
    p = tmp_path / "articles.jsonl"
    p.write_text("".join(json.dumps(a) + "\n" for a in ARTICLES))
    return str(p)
