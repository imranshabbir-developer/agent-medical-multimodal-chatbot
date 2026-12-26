"""Book search in Pinecone, with a local SQLite copy as backup if Pinecone is unreachable."""
import math
import sqlite3
from array import array
from contextlib import closing
from functools import lru_cache
from operator import mul
from pathlib import Path
from pinecone import Pinecone, ServerlessSpec
from app.config import settings
from app.llm import embed

KB_PATH = Path(__file__).resolve().parent.parent / 'medical_kb.db'


DIMENSION = 384  # output size of the all-minilm embedding model


@lru_cache(maxsize=1)
def pinecone_index():
    pc = Pinecone(api_key=settings.pinecone_api_key)
    name = settings.pinecone_index
    if not pc.has_index(name):
        pc.create_index(name=name, dimension=DIMENSION, metric='cosine', spec=ServerlessSpec(cloud='aws', region='us-east-1'))
    size = pc.describe_index(name).dimension
    if size != DIMENSION:
        raise ValueError(f'Pinecone index {name} has {size} dimensions, but {DIMENSION} are needed. Set a new PINECONE_INDEX name.')
    return pc.Index(name)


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
    vector = normalize(embed([query])[0])
    if settings.pinecone_api_key:
        try:
            result = pinecone_index().query(vector=list(vector), top_k=top_k, include_metadata=True)
            return [{'page': int(m.metadata['page']), 'text': m.metadata['text'], 'score': round(m.score, 3), 'store': 'pinecone'}
                    for m in result.matches if m.score >= min_score]
        except Exception as exc:
            print('Pinecone unavailable, using the local copy:', repr(exc)[:300], flush=True)
    return search_local(vector, top_k, min_score)


def search_local(vector, top_k, min_score):
    if not KB_PATH.exists():
        return []
    passages = _load(KB_PATH.stat().st_mtime_ns)
    scored = sorted(((sum(map(mul, vector, v)), page, text) for page, text, v in passages), reverse=True)[:top_k]
    return [{'page': page, 'text': text, 'score': round(score, 3), 'store': 'local copy'}
            for score, page, text in scored if score >= min_score]
