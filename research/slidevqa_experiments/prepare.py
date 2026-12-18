"""Audit official annotations and freeze prediction-independent development IDs."""
import collections
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import random
import re

WORK = Path(__file__).resolve().parent
OFFICIAL = WORK / 'vendor/SlideVQA-main'
RESULTS = WORK / 'results'
SEED = 20261202


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def frozen(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise RuntimeError(f'Frozen configuration changed: {path}')
    save(path, value)


def main():
    splits = {s: read_rows(OFFICIAL / f'annotations/qa/{s}.jsonl') for s in ('train', 'dev', 'test')}
    audit = {}
    for split, rows in splits.items():
        ids = collections.Counter(r['qa_id'] for r in rows)
        duplicates = collections.Counter((r['deck_name'], r['question'].strip(), r['answer'].strip()) for r in rows)
        bad_evidence, bad_order, bad_lengths, missing_images = [], [], [], 0
        for r in rows:
            ev = r['evidence_pages']
            if not ev or len(ev) != len(set(ev)) or any(type(p) is not int or not 1 <= p <= 20 for p in ev):
                bad_evidence.append(r['qa_id'])
            urls = r['image_urls']
            if len(urls) != 20:
                bad_lengths.append(r['qa_id'])
            url_pages = [re.search(r'-(\d+)-1024\.', u) for u in urls]
            if any(m is None for m in url_pages) or [int(m[1]) for m in url_pages if m] != list(range(1, 21)):
                bad_order.append(r['qa_id'])
            missing_images += sum(not (WORK / 'images' / split / r['deck_name'] / f'{p:02d}.jpg').exists() for p in range(1, 21))
        audit[split] = {
            'qa_count': len(rows), 'deck_count': len({r['deck_name'] for r in rows}),
            'duplicate_qa_ids': [k for k, n in ids.items() if n > 1],
            'duplicate_deck_question_answer_groups': sum(n > 1 for n in duplicates.values()),
            'reasoning_types': dict(collections.Counter(r.get('reasoning_type', r.get('resoning_type', 'NOT_PROVIDED')) for r in rows)),
            'answer_types': dict(collections.Counter(r.get('answer_type', 'NOT_PROVIDED') for r in rows)),
            'evidence_page_counts': dict(sorted(collections.Counter(len(r['evidence_pages']) for r in rows).items())),
            'evidence_spans': dict(sorted(collections.Counter(max(r['evidence_pages']) - min(r['evidence_pages']) for r in rows).items())),
            'invalid_evidence_ids': bad_evidence, 'non20_image_url_ids': bad_lengths,
            'unverified_or_nonascending_url_page_ids': bad_order,
            'missing_local_image_references': missing_images,
            'unique_deck_page_references': len({(r['deck_name'], p) for r in rows for p in range(1, 21)}),
        }
    overlap = {}
    for a, b in itertools.combinations(splits, 2):
        overlap[f'{a}-{b}'] = {
            'decks': sorted({r['deck_name'] for r in splits[a]} & {r['deck_name'] for r in splits[b]}),
            'qa_id_overlap': len({r['qa_id'] for r in splits[a]} & {r['qa_id'] for r in splits[b]}),
            'duplicate_question_answer_deck': len({(r['deck_name'], r['question'], r['answer']) for r in splits[a]} & {(r['deck_name'], r['question'], r['answer']) for r in splits[b]}),
        }
    save(RESULTS / 'data_audit.json', {'splits': audit, 'overlap': overlap,
        'field_note': 'test uses resoning_type (official typo); train/dev omit reasoning_type and answer_type. Preserve missing values; do not infer official labels.',
        'images_note': 'Local existence only. Remote availability and image contents are not validated by this audit.'})
    # Reserve disjoint development decks for pilot and subsequent human diagnosis.
    decks = sorted({r['deck_name'] for r in splits['dev']})
    random.Random(SEED).shuffle(decks)
    pilot_decks = set(decks[:40])
    pilot = []
    for deck in decks[:40]:
        choices = sorted((r for r in splits['dev'] if r['deck_name'] == deck), key=lambda r: r['qa_id'])
        # Cycle evidence-count strata when the deck offers them; never use predictions.
        multi = [r for r in choices if len(r['evidence_pages']) > 1]
        pool = multi if len(pilot) % 2 == 0 and multi else choices
        pilot.append(random.Random(SEED + len(pilot)).choice(pool))
    candidates = [r for r in splits['dev'] if r['deck_name'] not in pilot_decks and len(r['evidence_pages']) > 1]
    random.Random(SEED).shuffle(candidates)
    candidates = candidates[:100]
    controls = [r for r in splits['dev'] if r['deck_name'] not in pilot_decks and len(r['evidence_pages']) == 1]
    random.Random(SEED).shuffle(controls)
    controls = controls[:30]
    frozen(RESULTS / 'selection.json', {'seed': SEED, 'split': 'dev',
        'pilot_qa_ids': [r['qa_id'] for r in pilot],
        'pilot_decks': sorted(pilot_decks), 'diagnostic_candidate_qa_ids': [r['qa_id'] for r in candidates],
        'single_page_control_qa_ids': [r['qa_id'] for r in controls],
        'diagnostic_status': 'Unreviewed candidates only; not verified necessary cross-page evidence.',
        'rule': '40 shuffled dev decks, one QA per deck alternating multi-evidence preference; remaining dev decks for 100 multi-evidence candidates and 30 single-page controls. No model outputs used.'})
    for name, selected in [('pilot', pilot), ('diagnostic_candidates', candidates), ('single_page_controls', controls)]:
        frozen(RESULTS / f'{name}_labels.json', selected)
        frozen(RESULTS / f'{name}_payloads.json', [{k: r[k] for k in ('qa_id', 'deck_name', 'question', 'image_urls')} for r in selected])
    review = [{'qa_id': r['qa_id'], 'deck_id': r['deck_name'], 'evidence_pages': r['evidence_pages'],
        'review_status': 'pending', 'classification': None, 'page_facts': {}, 'derivation': None,
        'removal_missing_information': {}, 'alternative_evidence': None, 'reviewer': None} for r in candidates + controls]
    if not (RESULTS / 'human_review.json').exists():
        save(RESULTS / 'human_review.json', review)
    sources = sorted(p for p in OFFICIAL.rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts and p.suffix != '.pyc')
    frozen(RESULTS / 'source_manifest.json', {
        'source_url': 'https://codeload.github.com/nttmdlab-nlp/SlideVQA/zip/refs/heads/main',
        'retrieved_date': '2026-12-02', 'source_commit': 'not resolved; API returned 403; exact files pinned by SHA256',
        'files_sha256': {str(p.relative_to(OFFICIAL)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'model': json.loads((WORK.parent / 'pptbench_reproduction/config/model.json').read_text()),
        'current_versions': {n: importlib.metadata.version(n) for n in ('mlx', 'mlx-vlm', 'transformers', 'huggingface-hub', 'Pillow', 'numpy')},
    })
    print(json.dumps({'counts': {s: {'qa': a['qa_count'], 'decks': a['deck_count']} for s, a in audit.items()},
        'deck_overlap': {k: len(v['decks']) for k, v in overlap.items()},
        'pilot': len(pilot), 'diagnostic_candidates': len(candidates)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
