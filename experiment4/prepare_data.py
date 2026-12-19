"""Recreate the exact dataset revision and verify the submitted provenance."""
import argparse, json
from pathlib import Path
from data import load_bundle
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results-dir', type=Path, default=root/'results')
parser.add_argument('--data-dir', type=Path, default=root/'data')
args=parser.parse_args()
record=json.loads((args.results_dir/'environment.json').read_text(encoding='utf-8'))['dataset']
data=args.data_dir;data.mkdir(parents=True,exist_ok=True)
path=data/'provenance.json'
if not path.exists():
    path.write_text(json.dumps({key:record[key] for key in ['repository','revision','direction','files']},indent=2),encoding='utf-8')
bundle=load_bundle(data)
assert bundle['metadata']==record, 'Dataset or tokenizer differs from the measured experiment'
print('Exact dataset revision, file hashes, split sizes and tokenizer verified.')
