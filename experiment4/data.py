"""Official Multi30k splits and train-only joint byte-level BPE."""
from __future__ import annotations
import argparse, hashlib, json, urllib.request
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors

PAD, UNK, BOS, EOS = range(4)
REPO = 'bentrevett/multi30k'
FILES = {'train': 'train.jsonl', 'valid': 'val.jsonl', 'test': 'test.jsonl'}
COUNTS = {'train': 29000, 'valid': 1014, 'test': 1000}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_bundle(data_dir='data', vocab_size=8000):
    root = Path(data_dir); root.mkdir(parents=True, exist_ok=True)
    provenance = root / 'provenance.json'
    if provenance.exists():
        info = json.loads(provenance.read_text(encoding='utf-8'))
    else:
        with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{REPO}', timeout=60) as r:
            revision = json.load(r)['sha']
        info = {'repository': REPO, 'revision': revision, 'direction': 'de->en', 'files': {}}
    raw = {}
    for split, filename in FILES.items():
        path = root / filename
        if not path.exists():
            url = f'https://huggingface.co/datasets/{REPO}/resolve/{info["revision"]}/{filename}'
            with urllib.request.urlopen(url, timeout=120) as r:
                content = r.read()
            path.write_bytes(content)
        digest = sha(path)
        if filename in info['files']:
            assert info['files'][filename]['sha256'] == digest
        raw[split] = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        assert len(raw[split]) == COUNTS[split]
        assert all(isinstance(row['de'], str) and isinstance(row['en'], str) for row in raw[split])
        info['files'][filename] = {'sha256': digest, 'rows': len(raw[split]), 'bytes': path.stat().st_size}
    provenance.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    tokpath = root / f'tokenizer_{vocab_size}.json'
    if tokpath.exists():
        tokenizer = Tokenizer.from_file(str(tokpath))
    else:
        tokenizer = Tokenizer(models.BPE(unk_token='<unk>'))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2,
            special_tokens=['<pad>', '<unk>', '<bos>', '<eos>'], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
        tokenizer.train_from_iterator((row[lang] for row in raw['train'] for lang in ['de','en']), trainer=trainer)
        tokenizer.post_processor = processors.TemplateProcessing(single='<bos> $A <eos>', special_tokens=[('<bos>', BOS), ('<eos>', EOS)])
        tokenizer.save(str(tokpath))
    assert [tokenizer.token_to_id(t) for t in ['<pad>','<unk>','<bos>','<eos>']] == [0,1,2,3]
    bundle = {'raw': raw, 'tokenizer': tokenizer, 'vocab_size': tokenizer.get_vocab_size(), 'metadata': dict(info)}
    for split, rows in raw.items():
        src = tokenizer.encode_batch([r['de'] for r in rows]); tgt = tokenizer.encode_batch([r['en'] for r in rows])
        bundle[split] = [(s.ids, t.ids) for s,t in zip(src,tgt)]
    bundle['metadata'].update({'tokenizer_sha256': sha(tokpath), 'vocab_size': bundle['vocab_size'], 'fit_split': 'train only, both languages',
        'preserve_case': True, 'truncation': False, 'max_token_lengths': {s: {'de': max(len(x) for x,y in bundle[s]), 'en': max(len(y) for x,y in bundle[s])} for s in FILES}})
    return bundle

def collate(examples):
    return tuple(pad_sequence([torch.tensor(pair[i], dtype=torch.long) for pair in examples], batch_first=True, padding_value=PAD) for i in [0,1])

def make_loader(examples, batch_size=128, shuffle=False, seed=42):
    return DataLoader(examples, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      collate_fn=collate, generator=torch.Generator().manual_seed(seed))

def decode(tokenizer, ids):
    if hasattr(ids, 'tolist'): ids=ids.tolist()
    if EOS in ids: ids=ids[:ids.index(EOS)]
    return tokenizer.decode([int(i) for i in ids if int(i) not in [PAD,UNK,BOS,EOS]], skip_special_tokens=True).strip()

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data-dir', default='data'); args=p.parse_args()
    bundle=load_bundle(args.data_dir)
    print(json.dumps(bundle['metadata'],ensure_ascii=False,indent=2))
