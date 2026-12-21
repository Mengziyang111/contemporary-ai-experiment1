"""Re-use the exact released training loop for two seed-42 architecture controls."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import train
from variants import CONTROLS, build_variant

ROOT = Path(__file__).resolve().parent


@contextmanager
def variant_training():
    """Single-process adapter: preserve the original source hashes and restore hooks."""
    factory, identity, record = train.build_model, train.run_provenance, train.record_environment
    extra = {p: train.file_sha256(ROOT / p) for p in ('variants.py', 'train_variants.py')}

    def provenance(bundle):
        info = identity(bundle)
        info['source_sha256'].update(extra)
        return info

    def write_environment(folder, info):
        info['source_sha256'].update(extra)
        info['controls'] = CONTROLS
        record(folder, info)

    try:
        train.build_model = build_variant
        train.run_provenance = provenance
        train.record_environment = write_environment
        yield
    finally:
        train.build_model, train.run_provenance, train.record_environment = factory, identity, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    with variant_training():
        train.main(['--results-dir', str(args.results_dir / 'variants'),
                    '--data-dir', str(args.data_dir), '--models', ','.join(CONTROLS),
                    '--lrs', '0.001', '--seed', '42', '--epochs', '60', '--patience', '10'])


if __name__ == '__main__':
    main()

