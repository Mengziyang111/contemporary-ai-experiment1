"""Frozen CLIP features of an uncropped, aspect-preserving view with mean-colour borders."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from encode import CLIPModel, normalize, pixel_batch, signature, torch
from fetch import CACHE, MODELS, valid
from dataset import ROOT, load, image
import numpy as np
from PIL import Image, ImageOps

OUTPUT = ROOT/'cache'/'uncropped.npz'


def letterbox(im, config):
    size = config['size']
    background = tuple(round(255*x) for x in config['image_mean'])
    return ImageOps.pad(im, (size, size), method=Image.Resampling.BICUBIC, color=background)


def extra_signature(data):
    source = Path(__file__).read_bytes().replace(b'\r\n', b'\n')
    return hashlib.sha256(signature(data).encode()+source).hexdigest()


@torch.inference_mode()
def extract(data, device, limit=None):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    for file, info in MODELS['clip']['files'].items():
        if not valid(CACHE/'clip'/file, info):
            raise ValueError(f'clip/{file} missing or changed. Run fetch.py first.')
    model = CLIPModel.from_pretrained(
        CACHE/'clip', local_files_only=True, attn_implementation='eager', weights_only=True
    ).eval().to(device)
    config = json.loads((CACHE/'clip'/'preprocessor_config.json').read_text(encoding='utf8'))
    records = data['ids'][:limit]
    ratios, vectors, flipped = [], [], []
    with zipfile.ZipFile(data['path']) as z:
        for start in range(0, len(records), 48):
            block = records[start:start+48]
            imgs = [image(z.read(data['prefix']+'data/'+key+'.jpg')) for key in block]
            ratios.extend(min(im.size)/max(im.size) for im in imgs)
            pixels = pixel_batch([letterbox(im, config) for im in imgs], config).to(device)
            for view, dst in [(pixels, vectors), (pixels.flip(-1), flipped)]:
                output = model.vision_model(pixel_values=view).pooler_output
                dst.append(normalize(model.visual_projection(output)).cpu().numpy())
            if start % 480 == 0 or start+48 >= len(records):
                print('Full image', start+len(block), '/', len(records), flush=True)
    outputs = dict(full_view=np.concatenate(vectors), full_flip=np.concatenate(flipped),
                   retained=np.asarray(ratios))
    assert all(np.isfinite(x).all() and len(x)==len(records) for x in outputs.values())
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--preview', action='store_true')
    p.add_argument('--out', type=Path, default=OUTPUT)
    args = p.parse_args()
    data = load(args.archive)
    print('Uncropped CLIP', args.device, flush=True)
    outputs = extract(data, args.device, 12 if args.preview else None)
    if not args.preview:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix('.tmp.npz')
        np.savez(tmp, signature=extra_signature(data), ids=data['ids'], **outputs)
        tmp.replace(args.out)


if __name__ == '__main__':
    main()
