"""Shared FP32 generation and lexical evaluation for validation and test."""
import time
import numpy as np
from sacrebleu.metrics import BLEU
from rouge_score.rouge_scorer import RougeScorer
import torch
from data import make_loader, decode


@torch.no_grad()
def generate_predictions(model, bundle, split, device, batch_size=64,
                         beam_size=1, length_penalty=0.6, max_len=80):
    model.eval()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    started = time.perf_counter()
    predictions = []
    for src, _ in make_loader(bundle[split], batch_size=batch_size):
        generated = model.generate(src.to(device), max_len=max_len,
                                   beam_size=beam_size, length_penalty=length_penalty)
        predictions.extend(decode(bundle['tokenizer'], ids) for ids in generated.cpu().tolist())
    if device.type == 'cuda':
        torch.cuda.synchronize()
    assert len(predictions) == len(bundle[split])
    return predictions, time.perf_counter() - started


def lexical_metrics(predictions, references):
    rouge = RougeScorer(['rougeL'])
    scores = [rouge.score(ref, pred)['rougeL'].fmeasure
              for pred, ref in zip(predictions, references)]
    metrics = {f'BLEU-{n}': BLEU(max_ngram_order=n).corpus_score(predictions, [references]).score
               for n in (1, 2, 4)}
    metrics['ROUGE-L'] = float(np.mean(scores))
    return metrics, scores
