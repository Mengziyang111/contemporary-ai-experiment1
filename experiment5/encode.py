"""Frozen language and vision encoders. No fitting, centering or label use here."""
import argparse
import hashlib
import json
import os
import zipfile

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn.functional import normalize
from transformers import CLIPModel, CLIPTokenizerFast, RobertaForSequenceClassification, RobertaTokenizerFast

from dataset import ROOT, image, load
from fetch import CACHE, MODELS, valid

FEATURES = ROOT/'cache'/'features.npz'


def signature(data):
    h = hashlib.sha256(data['digest'].encode())
    for name in ('dataset.py','models.json','encode.py'):
        h.update((ROOT/name).read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def pixel_batch(images, config):
    n = config['size']
    rgb = np.stack([np.asarray(ImageOps.fit(x,(n,n),Image.Resampling.BICUBIC)) for x in images])
    tensor = torch.from_numpy(rgb).permute(0,3,1,2).float()/255
    return (tensor-torch.tensor(config['image_mean'])[None,:,None,None])/torch.tensor(config['image_std'])[None,:,None,None]


@torch.inference_mode()
def encode(data, device, batch=48, limit=None):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    for kind,meta in MODELS.items():
        for file,info in meta['files'].items():
            if not valid(CACHE/kind/file,info):
                raise ValueError(f'{kind}/{file} missing or changed. Run fetch.py first.')
    args = dict(local_files_only=True, attn_implementation='eager', weights_only=True)
    net = RobertaForSequenceClassification.from_pretrained(CACHE/'tweet',**args).eval().to(device)
    tok = RobertaTokenizerFast.from_pretrained(CACHE/'tweet',local_files_only=True)
    assert [net.config.id2label[i] for i in range(3)]==['negative','neutral','positive']
    features = {}
    n = limit or len(data['ids'])
    def keep(key, value):
        features.setdefault(key,[]).append(value.cpu().numpy())
    for field in ('clean','texts'):
        for start in range(0,n,batch):
            strings = data[field][start:min(start+batch,n)]
            inputs = tok(strings, padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)
            hidden = net.roberta(**inputs).last_hidden_state
            keep(field+'_logits',net.classifier(hidden))
            keep(field+'_cls',normalize(hidden[:,0]))
        print('RoBERTa',field,n,flush=True)
    del net,tok
    if device=='cuda':
        torch.cuda.empty_cache()
    model = CLIPModel.from_pretrained(CACHE/'clip',**args).eval().to(device)
    tok = CLIPTokenizerFast.from_pretrained(CACHE/'clip',local_files_only=True)
    config = json.loads((CACHE/'clip'/'preprocessor_config.json').read_text())
    with zipfile.ZipFile(data['path']) as z:
        for start in range(0,n,batch):
            stop = min(start+batch,n)
            tokens = tok(data['clean'][start:stop],padding=True,truncation=True,
                         max_length=77,return_tensors='pt').to(device)
            words = model.text_model(**tokens).pooler_output
            keep('clip_text', normalize(model.text_projection(words)))
            images = [image(z.read(data['prefix']+'data/'+i+'.jpg')) for i in data['ids'][start:stop]]
            pixels = pixel_batch(images, config).to(device)
            for key,x in [('center',pixels),('mirror',pixels.flip(-1))]:
                h = model.vision_model(pixel_values=x).pooler_output
                keep(key,normalize(model.visual_projection(h)))
            if start % (10*batch)==0:
                print('CLIP',stop,'/',n,flush=True)
    arrays = {k:np.concatenate(v) for k,v in features.items()}
    assert all(len(x)==n and np.isfinite(x).all() for x in arrays.values())
    print({k:x.shape for k,x in arrays.items()})
    return arrays


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive')
    p.add_argument('--preview',action='store_true',help='Test 12 records without saving')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    data = load(args.archive)
    print(data['stats'],args.device,flush=True)
    arrays = encode(data,args.device,limit=12 if args.preview else None)
    if not args.preview:
        FEATURES.parent.mkdir(exist_ok=True)
        temp = FEATURES.with_suffix('.tmp.npz')
        np.savez(temp,**arrays,signature=signature(data),ids=data['ids'])
        temp.replace(FEATURES)


if __name__=='__main__':
    main()
