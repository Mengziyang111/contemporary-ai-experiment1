"""Load only the two GUID lists, keeping the archive and its raw examples private."""
import csv
import hashlib
import html
import io
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LABELS = ('negative', 'neutral', 'positive')
ROOT = Path(__file__).resolve().parent


def clean(s):
    s = html.unescape(s).strip()
    s = re.sub(r'(?i)^RT\s+@\w+\s*:\s*', '', s)
    s = re.sub(r'(?i)(?:https?://|www\.)\S+', 'http', s)
    s = re.sub(r'(?<!\w)@\w+', '@user', s)
    return ' '.join(s.split())


def image(raw):
    with Image.open(io.BytesIO(raw)) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def groups(keys):
    """Transitive components: one shared image or informative text suffices."""
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, (text, digest) in enumerate(keys):
        for field, key in enumerate((text, digest)):
            if key:
                j = seen.setdefault((field, key), i)
                a, b = find(i), find(j)
                parent[max(a,b)] = min(a,b)
    return np.array([find(i) for i in range(len(keys))])


def load(path):
    z = zipfile.ZipFile(path)
    prefix, = [s[:-len('test_without_label.txt')] for s in z.namelist()
               if s.endswith('test_without_label.txt') and '__MACOSX' not in s]
    train = z.read(prefix+'train.txt').decode('utf-8-sig')
    test = z.read(prefix+'test_without_label.txt').decode('utf-8-sig')
    labeled = list(csv.DictReader(io.StringIO(train)))
    unlabeled = list(csv.DictReader(io.StringIO(test)))
    assert len(labeled) == 4000 and len(unlabeled) == 511
    assert all(r['tag']=='null' for r in unlabeled)
    ids = [r['guid'] for r in labeled+unlabeled]
    assert len(set(ids)) == len(ids) and all(k.isdigit() for k in ids)
    y = np.array([LABELS.index(r['tag']) for r in labeled])
    texts, hashes, raw_keys, keys = [], [], [], []
    invalid = 0
    h = hashlib.sha256()
    h.update(train.encode())
    h.update(test.encode())
    for guid in ids:
        name = prefix+'data/'+guid
        raw = z.read(name+'.txt')
        try:
            raw.decode('utf8')
        except UnicodeDecodeError:
            invalid += 1
        text = raw.decode('gb18030').strip()
        texts.append(text)
        digest = hashlib.sha256(z.read(name+'.jpg')).hexdigest()
        hashes.append(digest)
        h.update(hashlib.sha256(raw).digest())
        h.update(digest.encode())
        raw_keys.append(raw.strip())
        key = clean(text).casefold()
        keys.append(key if re.search(r'\w',key.replace('@user','').replace('http','')) else text.casefold())
    n = len(y)
    def duplicates(seq):
        return sum(v>1 for v in Counter(seq[:n]).values())
    group = groups(list(zip(keys[:n],hashes[:n])))
    stats = dict(labeled=n, test=len(ids)-n, counts=dict(Counter(r['tag'] for r in labeled)),
                 unused=sum(k.endswith('.jpg') for k in z.namelist())-len(ids),
                 utf8_failures=invalid, empty=sum(not t for t in texts),
                 raw_text_duplicates=duplicates(raw_keys), jpeg_duplicates=duplicates(hashes),
                 cleaned_text_duplicates=duplicates(keys), components=len(set(group)),
                 largest_group=max(Counter(group).values()),
                 shared_images=len(set(hashes[n:]) & set(hashes[:n])),
                 shared_texts=len(set(keys[n:]) & set(keys[:n])))
    z.close()
    return dict(path=Path(path), prefix=prefix, ids=np.array(ids), texts=texts,
                clean=[clean(t) for t in texts], y=y, groups=group, stats=stats,
                digest=h.hexdigest(), template=test)


def write_predictions(data, labels, file):
    assert len(labels)==511
    stream = iter(LABELS[int(i)] for i in labels)
    text,count = re.subn(r'(?<=,)null(?=\r?$)', lambda m:next(stream),
                         data['template'], flags=re.M)
    assert count==511
    Path(file).write_bytes(text.encode('utf8'))
