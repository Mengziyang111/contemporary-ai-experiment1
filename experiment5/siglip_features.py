"""Optional frozen SigLIP 2 encoder. Read only local, revision-locked model files."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from encode import normalize, signature, torch
from transformers import AutoTokenizer, SiglipImageProcessor, SiglipModel
from fetch import CACHE, valid
from dataset import ROOT, image, load
import numpy as np

SPEC = ROOT/'siglip2.json'
OUTPUT = ROOT/'cache'/'siglip2.npz'


def stamp(data):
    h = hashlib.sha256(signature(data).encode())
    for src in (SPEC, Path(__file__)):
        h.update(src.read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


@torch.inference_mode()
def extract(data, device, folder, limit=None):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    for name, spec in json.loads(SPEC.read_text(encoding='utf8'))['siglip2']['files'].items():
        if not valid(folder/name, spec):
            raise ValueError(f'Missing or changed SigLIP 2 file: {name}')
    net = SiglipModel.from_pretrained(folder, local_files_only=True, attn_implementation='eager',
                                      use_safetensors=True).eval().to(device)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=True)
    processor = SiglipImageProcessor.from_pretrained(folder, local_files_only=True)
    samples=data['ids'][:limit]
    assert net.config.text_config.max_position_embeddings == 64
    values = {}
    def collect(key, features):
        values.setdefault(key, []).append(normalize(features.float()).cpu().numpy())
    with zipfile.ZipFile(data['path']) as z:
        for start in range(0,len(samples),32):
            block=samples[start:start+32]
            strings=[s.lower() for s in data['clean'][start:start+len(block)]]
            tokens=tok(strings, padding='max_length', max_length=64, truncation=True,
                       return_tensors='pt').to(device)
            # The pinned tokenizer emits input_ids only; the text tower pools position 63.
            assert tokens.input_ids.shape==(len(block),64)
            out=net.text_model(**tokens)
            collect('sig_text',out.pooler_output)
            images=[image(z.read(data['prefix']+'data/'+key+'.jpg')) for key in block]
            pixels=processor(images=images, return_tensors='pt').pixel_values.to(device)
            out=net.vision_model(pixel_values=pixels)
            collect('sig_image',out.pooler_output)
            collect('sig_patches',out.last_hidden_state.mean(1))
            if start%320==0 or start+len(block)==len(samples):
                print('SigLIP 2',start+len(block),'/',len(samples),flush=True)
    arrays={k:np.concatenate(v) for k,v in values.items()}
    for x in arrays.values():
        assert x.shape==(len(samples),768) and np.all(np.isfinite(x))
        assert np.allclose(np.linalg.norm(x, axis=1), 1., atol=2e-5)
    return arrays


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--preview', action='store_true')
    p.add_argument('--out', type=Path, default=OUTPUT)
    p.add_argument('--weights', type=Path, default=CACHE/'siglip2')
    args=p.parse_args()
    data=load(args.archive)
    print('SigLIP 2', args.device, flush=True)
    arrays=extract(data,args.device,args.weights,12 if args.preview else None)
    if not args.preview:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        tmp=args.out.with_suffix('.tmp.npz')
        np.savez(tmp, signature=stamp(data),ids=data['ids'], **arrays)
        tmp.replace(args.out)


if __name__ == '__main__':
    main()
