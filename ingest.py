"""Load the PDF into the local knowledge base. Safe to stop and run again: it resumes."""
import argparse
import hashlib
from contextlib import closing
from pathlib import Path
import pymupdf
from app.knowledge import connect, normalize
from app.llm import embed


def chunks(text, size=900, overlap=150):
    text = ' '.join(text.split())
    step = size - overlap
    return [text[i:i+size] for i in range(0, len(text), step) if len(text[i:i+size]) > 80]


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
    print('Ingestion complete')


if __name__ == '__main__':
    main()
