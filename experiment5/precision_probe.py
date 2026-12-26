"""Optional CPU/CUDA comparison on fixed batches from the training images.

No classifier is trained or selected. No published cache files are changed.
"""
import argparse
import json
import os
from pathlib import Path
import zipfile

from encode import CLIPModel, normalize, pixel_batch, torch
import numpy as np
from transformers import SiglipImageProcessor, SiglipModel

from dataset import ROOT, image, load
from fetch import CACHE, MODELS, valid


def difference(a, b):
    a, b = (x.double().flatten(1) for x in (a, b))
    return {
        'max_abs': float((a - b).abs().max()),
        'min_cosine': float(torch.nn.functional.cosine_similarity(a, b).min()),
    }


@torch.inference_mode()
def compare(data, model_key, source=None):
    clip = model_key == 'clip'
    folder = CACHE / model_key
    spec = MODELS['clip'] if clip else json.loads((ROOT / 'siglip2.json').read_text(encoding='utf8'))[model_key]
    for name, info in spec['files'].items():
        if not valid(folder / name, info):
            raise ValueError(f'Check file: {model_key}/{name}')
    common = dict(local_files_only=True, attn_implementation='eager')
    if clip:
        model = CLIPModel.from_pretrained(folder, weights_only=True, **common).eval()
        config = json.loads((folder / 'preprocessor_config.json').read_text(encoding='utf8'))
    else:
        model = SiglipModel.from_pretrained(folder, use_safetensors=True, **common).eval()
        processor = SiglipImageProcessor.from_pretrained(folder, local_files_only=True)
    batch = 48 if clip else 32
    ref = None
    if source is not None:
        with np.load(source / ('features.npz' if clip else 'siglip2.npz'), allow_pickle=False) as f:
            assert np.array_equal(f['ids'], data['ids'])
            ref = f['center' if clip else 'sig_image']

    def run(pixels, device):
        model.to(device)
        example = pixels.to(device)
        assert torch.equal(example.cpu(), pixels)
        output = {}

        def record_patch(_module, _inputs, result):
            output['patch'] = result.detach().cpu()

        hook = model.vision_model.embeddings.patch_embedding.register_forward_hook(record_patch)
        try:
            result = model.vision_model(pixel_values=example)
        finally:
            hook.remove()
        h = result.pooler_output
        output['pool'] = h.cpu()
        output['embedding'] = normalize(model.visual_projection(h) if clip else h).cpu()
        return output

    results = []
    # First batch and a batch including a row with a large CLIP discrepancy.
    # These are diagnostics selected without looking at any class labels.
    default = torch.backends.cudnn.allow_tf32
    if not default or torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError('This diagnostic requires cuDNN TF32 on and matrix-multiply TF32 off.')
    with zipfile.ZipFile(data['path']) as z:
        for start in (0, 3451 // batch * batch):
            ids = data['ids'][start : start + batch]
            assert start + batch <= 4000
            items = [image(z.read(data['prefix'] + 'data/' + key + '.jpg')) for key in ids]
            pixels = pixel_batch(items, config) if clip else processor(images=items, return_tensors='pt').pixel_values
            cpu = run(pixels, 'cpu')
            baseline = run(pixels, 'cuda')
            try:
                torch.backends.cudnn.allow_tf32 = False
                strict = run(pixels, 'cuda')
            finally:
                torch.backends.cudnn.allow_tf32 = default
            summary = dict(start=start, count=batch, **{
                setting: {name: difference(cpu[name], tensor) for name, tensor in values.items()}
                for setting, values in [('default', baseline), ('no_cudnn_tf32', strict)]
            })
            if ref is not None:
                original = torch.from_numpy(ref[start : start + batch])
                summary['cache_max_abs'] = {
                    name: difference(original, out['embedding'])['max_abs']
                    for name, out in [('default', baseline), ('cpu', cpu)]
                }
            results.append(summary)
            print(model_key, start, summary, flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--cache', type=Path, help='Optional feature directory to compare, read-only.')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    out = a.out.resolve()
    if out.exists() or out.suffix != '.json' or out.is_relative_to((ROOT / 'results').resolve()):
        p.error('Choose a new JSON path outside results.')
    if not torch.cuda.is_available():
        p.error('This optional numerical check needs an NVIDIA GPU and a CPU.')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    meta = {
        'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'device': torch.cuda.get_device_name(), 'cudnn': torch.backends.cudnn.version(),
        'matmul_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_tf32': torch.backends.cudnn.allow_tf32,
        'matmul_precision': torch.get_float32_matmul_precision(),
        'benchmark': torch.backends.cudnn.benchmark,
        'env': {key: os.getenv(key) for key in ('CUBLAS_WORKSPACE_CONFIG', 'NVIDIA_TF32_OVERRIDE')},
    }
    print(meta, flush=True)
    data = load(a.archive)
    for key in ('clip', 'siglip2'):
        meta[key] = compare(data, key, a.cache)
        torch.cuda.empty_cache()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    main()
