"""Split the PDF into chunks, embed them with Ollama, and store them in Pinecone.

Embeddings are also kept in medical_kb.db, so a stopped run resumes where it left off.
"""
import argparse
import hashlib
import time
from array import array
from contextlib import closing
from pathlib import Path
import pymupdf
from app.config import settings
from app.knowledge import connect, normalize, pinecone_index
from app.llm import embed


def chunks(text, size=900, overlap=150):
    text = ' '.join(text.split())
    step = size - overlap
    return [text[i:i+size] for i in range(0, len(text), step) if len(text[i:i+size]) > 80]


def upload(db):
    index = pinecone_index()
    rows = db.execute('SELECT id, page, text, vector FROM passages').fetchall()
    for start in range(0, len(rows), 100):
        index.upsert(vectors=[{'id': key, 'values': list(array('f', blob)), 'metadata': {'page': page, 'text': text}}
                              for key, page, text, blob in rows[start:start+100]])
    for _ in range(30):  # Pinecone needs a moment before new vectors are visible
        stored = index.describe_index_stats().total_vector_count
        if stored >= len(rows):
            break
        time.sleep(2)
    print(f'Pinecone index "{settings.pinecone_index}": {stored} vectors stored', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdf', default='data/Medical_book.pdf')
    pdf = Path(parser.parse_args().pdf)
    if not pdf.exists():
        raise SystemExit(f'PDF not found: {pdf}')
    items = []
    with pymupdf.open(pdf) as doc:
        for page_number, page in enumerate(doc, start=1):
            for part, content in enumerate(chunks(page.get_text()), start=1):
                key = hashlib.sha256(f'{pdf.name}:{page_number}:{part}:{content}'.encode()).hexdigest()
                items.append((key, page_number, content))
    with closing(connect()) as db:
        done = {row[0] for row in db.execute('SELECT id FROM passages')}
        todo = [item for item in items if item[0] not in done]
        print(f'{len(items)} passages, {len(todo)} to index', flush=True)
        for start in range(0, len(todo), 32):
            batch = todo[start:start+32]
            vectors = embed([item[2] for item in batch])
            db.executemany('INSERT OR REPLACE INTO passages VALUES (?,?,?,?)',
                           [(*item, normalize(v).tobytes()) for item, v in zip(batch, vectors)])
            db.commit()
            if start % 320 == 0:
                print(f'Indexed {start+len(batch)}/{len(todo)}', flush=True)
        if settings.pinecone_api_key:
            upload(db)
        else:
            print('PINECONE_API_KEY is not set: only the local copy was created')
    print('Ingestion complete')


if __name__ == '__main__':
    main()
