"""Download pinned official SlideVQA shards using locally stored HF authorization."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
from huggingface_hub import hf_hub_download
from prepare import WORK, RESULTS, save

parser = argparse.ArgumentParser()
parser.add_argument('--split', choices=['val', 'test', 'train'], default='val')
parser.add_argument('--first-only', action='store_true')
args = parser.parse_args()
manifest = json.loads((WORK / 'config/dataset.json').read_text())
repo = manifest['repo_id']
save(RESULTS / 'hf_dataset_manifest.json', manifest)
files = sorted(f['path'] for f in manifest['files'] if f['path'].startswith(f'data/{args.split}-') and f['path'].endswith('.parquet'))
if args.first_only:
    files = files[:1]
for name in files:
    print(json.dumps({'event': 'downloading', 'path': name}), flush=True)
    path = Path(hf_hub_download(repo, name, repo_type='dataset', revision=manifest['revision'], cache_dir=WORK/'hf-cache/hub'))
    save(RESULTS/'downloads'/f'{Path(name).stem}.json', {'path': name, 'local_path': str(path),
        'size': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'revision': manifest['revision']})
    print(json.dumps({'event': 'downloaded', 'path': name, 'size': path.stat().st_size}), flush=True)
