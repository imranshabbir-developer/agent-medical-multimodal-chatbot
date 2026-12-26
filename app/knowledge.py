"""Local vector store: book passages and their embeddings in one SQLite file."""
import math
import sqlite3
from array import array
from contextlib import closing
from functools import lru_cache
from operator import mul
from pathlib import Path
from app.llm import embed

KB_PATH = Path(__file__).resolve().parent.parent / 'medical_kb.db'


def connect():
    db = sqlite3.connect(KB_PATH)
    db.execute('CREATE TABLE IF NOT EXISTS passages (id TEXT PRIMARY KEY, page INTEGER, text TEXT, vector BLOB)')
    return db


def normalize(vector):
    length = math.sqrt(sum(map(mul, vector, vector))) or 1.0
    return array('f', [x / length for x in vector])


def count():
    if not KB_PATH.exists():
        return 0
    with closing(connect()) as db:
        return db.execute('SELECT count(*) FROM passages').fetchone()[0]


@lru_cache(maxsize=1)
def _load(version):
    with closing(connect()) as db:
        rows = db.execute('SELECT page, text, vector FROM passages').fetchall()
    return [(page, text, array('f', blob)) for page, text, blob in rows]


def search_kb(query, top_k=3, min_score=0.30):
    if not KB_PATH.exists():
        return []
    vector = normalize(embed([query])[0])
    passages = _load(KB_PATH.stat().st_mtime_ns)
    scored = sorted(((sum(map(mul, vector, v)), page, text) for page, text, v in passages), reverse=True)[:top_k]
    return [{'page': page, 'text': text, 'score': round(score, 3), 'source': 'Gale Encyclopedia (2002)'}
            for score, page, text in scored if score >= min_score]
