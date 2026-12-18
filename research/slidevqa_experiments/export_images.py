"""Validate downloaded HF records against official JSONL and export original bytes."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
from prepare import WORK, OFFICIAL, RESULTS, read_rows, save

parser = argparse.ArgumentParser()
parser.add_argument('--split', choices=['val', 'test'], default='val')
args = parser.parse_args()
split = 'dev' if args.split == 'val' else args.split
official = {r['qa_id']: r for r in read_rows(OFFICIAL/f'annotations/qa/{split}.jsonl')}
seen, decks, mismatches, pages = set(), set(), [], []
downloads = sorted((RESULTS/'downloads').glob(f'{args.split}-*.json'))
for entry in downloads:
    meta = json.loads(entry.read_text())
    source = pq.ParquetFile(meta['local_path'])
    for batch in source.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            qid = row['qa_id']
            assert qid not in seen, f'Duplicate QA {qid}'
            seen.add(qid)
            ref = official[qid]
            for key in ('deck_name', 'question', 'answer', 'evidence_pages', 'arithmetic_expression'):
                if row[key] != ref[key]:
                    mismatches.append({'qa_id': qid, 'field': key})
            deck = row['deck_name']
            if deck in decks:
                continue
            decks.add(deck)
            folder = WORK/'images'/split/deck
            folder.mkdir(parents=True, exist_ok=True)
            for page in range(1, 21):
                source_image = row[f'page_{page}']
                raw = source_image['bytes']
                assert raw, f'Empty image: {deck}/{page}'
                with Image.open(io.BytesIO(raw)) as im:
                    im.verify()
                with Image.open(io.BytesIO(raw)) as im:
                    size = list(im.size)
                path = folder/f'{page:02d}.jpg'
                if path.exists():
                    assert path.read_bytes() == raw, f'Image changed: {path}'
                else:
                    path.write_bytes(raw)
                pages.append({'deck_id': deck, 'page': page, 'size': size,
                    'sha256': hashlib.sha256(raw).hexdigest(), 'hf_image_path': source_image['path']})
    print(json.dumps({'shard': entry.stem, 'qa_checked': len(seen), 'decks_exported': len(decks)}), flush=True)
save(RESULTS/f'image_audit_{split}.json', {'hf_split': args.split, 'official_split': split,
    'qa_checked': len(seen), 'official_qa_count': len(official), 'missing_qa_ids': sorted(set(official)-seen),
    'decks_exported': len(decks), 'image_count': len(pages), 'label_mismatches': mismatches,
    'page_mapping': 'HF page_N mapped directly to original 1-based page N; original encoded image bytes retained.', 'pages': pages})
assert not mismatches, f'{len(mismatches)} mismatches; inspect audit before inference'
