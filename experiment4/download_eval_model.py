"""Reuse a verified local DeBERTa snapshot, or fetch its pinned revision."""
import hashlib
from pathlib import Path
from huggingface_hub import snapshot_download

CACHE = Path(__file__).resolve().parent / 'cache' / 'deberta-large-mnli'
REVISION = '7296194b9009373def4f7c5dad292651e4b5cf4e'
EXPECTED = {
    'config.json': 'd9f6829f2e13bdb4743f97bd4c0866412b91129bfa0195cdd0414d836cc6f130',
    'tokenizer_config.json': '052b1ce2b5b3bf119a72dee8cbb2de441dd4ff8f2255be61cd8aa63fb24d8149',
    'vocab.json': 'ef13b2af772bf95f74e5512265bbe22b786bf25861df22d9f19fde0b3937fdea',
    'merges.txt': '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5',
    'pytorch_model.bin': '3abd875c9e6dd137a689a1fa1a433f0c2d6bc7462afc42a0095878f88f23be87',
}


def main():
    missing = [name for name in EXPECTED if not (CACHE / name).is_file()]
    if missing:
        snapshot_download('microsoft/deberta-large-mnli', revision=REVISION,
                          local_dir=CACHE, allow_patterns=missing)
    for name, expected in EXPECTED.items():
        with (CACHE / name).open('rb') as f:
            sha = hashlib.file_digest(f, 'sha256').hexdigest()
        if sha != expected:
            raise ValueError(f'Unexpected {name}. Use the unmodified snapshot {REVISION} in {CACHE}.')
    print('Evaluation weights, model configuration and tokenizer verified.')


if __name__ == '__main__':
    main()
