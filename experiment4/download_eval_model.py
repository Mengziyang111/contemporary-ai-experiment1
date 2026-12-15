"""Download the exact official model used for BERTScore (not submitted)."""
import hashlib
from pathlib import Path
from huggingface_hub import snapshot_download
path=Path(__file__).resolve().parent/'cache'/'deberta-large-mnli'
snapshot_download('microsoft/deberta-large-mnli',revision='7296194b9009373def4f7c5dad292651e4b5cf4e',local_dir=path,
    allow_patterns=['config.json','tokenizer_config.json','vocab.json','merges.txt','pytorch_model.bin'])
assert hashlib.sha256((path/'pytorch_model.bin').read_bytes()).hexdigest()=='3abd875c9e6dd137a689a1fa1a433f0c2d6bc7462afc42a0095878f88f23be87'
print('Official evaluation model verified.')
