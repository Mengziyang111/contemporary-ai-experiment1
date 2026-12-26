"""Independently verify histories, frozen choices, repeated seeds and test metrics."""
import argparse, csv, hashlib, json, math
from datetime import datetime
from pathlib import Path
import numpy as np
from sacrebleu.metrics import BLEU
from rouge_score.rouge_scorer import RougeScorer
from data import load_bundle
from analyze_results import compute, CONTROLS, PRIMARY
ROOT=Path(__file__).resolve().parent


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_training(folder, metadata):
    env=read(folder/'environment.json'); selection=read(folder/'selection.json')
    assert env['dataset']==metadata and not selection['test_used_for_selection']
    for name,digest in env['source_sha256'].items(): assert sha(ROOT/name)==digest, name
    for candidate in selection['candidates']:
        assert candidate['config']['seed']==env['fixed_seed']
        run=folder/'runs'/candidate['run_id']
        assert read(run/'metrics.json')==candidate
        assert candidate['provenance']['dataset']==metadata
        assert candidate['provenance']['source_sha256']==env['source_sha256']
        rows=list(csv.DictReader((run/'history.csv').open()))
        assert len(rows)==candidate['epochs_completed']<=candidate['config']['epochs']
        assert [int(r['epoch']) for r in rows]==list(range(1,len(rows)+1))
        assert all(math.isfinite(float(v)) for row in rows for v in row.values())
        assert all(0<=float(r['grad_clip_fraction'])<=1 for r in rows)
        best=min(rows,key=lambda x:(-float(x['val_bleu4']),float(x['val_nll'])))
        assert int(best['epoch'])==candidate['best_epoch']
        assert float(best['val_bleu4'])==candidate['best_val_bleu4']
        assert float(best['val_nll'])==candidate['best_val_nll']
        if (run/'best.pt').exists(): assert sha(run/'best.pt')==candidate['best_checkpoint_sha256']
    for kind,run in selection['selected_runs'].items():
        best=min([r for r in selection['candidates'] if r['model_type']==kind],
                 key=lambda r:(-r['best_val_bleu4'],r['best_val_nll'],r['run_id']))
        assert best['run_id']==run
    return selection


def verify_evaluation(results, bundle, selection, summary):
    assert set(summary['models'])==set(selection['selected_runs'])
    assert summary['evaluation_model']['sha256']=='3abd875c9e6dd137a689a1fa1a433f0c2d6bc7462afc42a0095878f88f23be87'
    decoding=read(results/'decoding_selection.json')
    assert decoding==summary['decoding_selection'] and not decoding['test_used_for_selection']
    assert decoding['split']=='valid' and decoding['count']==1014 and decoding['selection']==selection['selected_runs']
    assert datetime.fromisoformat(decoding['frozen_at_utc']) < datetime.fromisoformat(summary['evaluated_at_utc'])
    for name,digest in decoding['source_sha256'].items(): assert sha(ROOT/name)==digest
    for name,digest in summary['evaluation_source_sha256'].items(): assert sha(ROOT/name)==digest
    refs=[r['en'] for r in bundle['raw']['test']]; rouge=RougeScorer(['rougeL']); selected_rows={}
    for kind,item in summary['models'].items():
        frozen=decoding['models'][kind]
        assert item['run']==selection['selected_runs'][kind]==frozen['run']
        assert [(r['beam_size'],r['length_penalty']) for r in frozen['candidates']]==[(1,.6),(4,0.),(4,.6),(4,1.)]
        best=min(frozen['candidates'],key=lambda r:(-r['BLEU-4'],r['beam_size'],r['length_penalty']))
        assert best==frozen['selected']
        assert item['decoding']=={key:best[key] for key in ['beam_size','length_penalty','max_len']}
        run=next(c for c in selection['candidates'] if c['run_id']==item['run'])
        assert item['parameters']==run['parameters'] and item['epoch']==run['best_epoch']
        assert abs(frozen['candidates'][0]['BLEU-4']-run['best_val_bleu4']) < 1e-6
        assert frozen['checkpoint_sha256']==run['best_checkpoint_sha256']
        variants=[('', 'metrics'), ('_greedy','greedy_metrics')]
        for suffix,key in variants:
            rows=read(results/f'{kind}{suffix}_test_predictions.json')
            assert [r['index'] for r in rows]==list(range(1000))
            preds=[r['prediction'] for r in rows]; metrics=item[key]
            for n in [1,2,4]: assert abs(BLEU(max_ngram_order=n).corpus_score(preds,[refs]).score-metrics[f'BLEU-{n}'])<1e-8
            scores=[rouge.score(ref,pred)['rougeL'].fmeasure for pred,ref in zip(preds,refs)]
            assert np.allclose(scores,[r['rougeL'] for r in rows]) and abs(np.mean(scores)-metrics['ROUGE-L'])<1e-8
            assert abs(np.mean([r['bert_f1'] for r in rows])-metrics['BERTScore'])<1e-6
            assert all(math.isfinite(r['bert_f1']) for r in rows)
            if not suffix:
                selected_rows[kind]=rows
                for group in item['length_groups'].values():
                    lo,hi=group['source_BPE_range']
                    indices=[i for i,(src,_) in enumerate(bundle['test']) if lo<=len(src)-2<=hi]
                    assert group['count']==len(indices)
                    value=BLEU().corpus_score([preds[i] for i in indices],[[refs[i] for i in indices]]).score
                    assert abs(value-group['BLEU-4'])<1e-8
        if item['decoding']['beam_size']==1: assert item['metrics']==item['greedy_metrics']
    bootstrap=summary['paired_bootstrap']; rng=np.random.default_rng(bootstrap['seed'])
    indices=rng.integers(0,1000,(bootstrap['resamples'],1000))
    for name,metrics in bootstrap['comparisons'].items():
        better,control=name.split('_minus_')
        for key,reported in metrics.items():
            delta=np.array([r[key] for r in selected_rows[better]])-np.array([r[key] for r in selected_rows[control]])
            lo,hi=np.quantile(delta[indices].mean(1),[.025,.975])
            assert np.allclose([delta.mean(),lo,hi],[reported['mean_difference'],reported['lower'],reported['upper']])


def verify_extensions(results, bundle, primary, variants):
    """Validate all new training schedules, seed matches and the 15 decoding outputs."""
    meta = bundle['metadata']
    stability = read(results/'five_model_stability.json')
    baseline = read(results/'seed_stability.json')
    assert set(stability['models']) == set(PRIMARY) | set(CONTROLS)
    assert {k:v for k,v in stability.items() if k!='models'} == {k:v for k,v in baseline.items() if k!='models'}
    for kind in PRIMARY:
        assert stability['models'][kind] == baseline['models'][kind]
    for kind in CONTROLS:
        record = stability['models'][kind]
        assert record['lr']==.001 and [r['seed'] for r in record['runs']]==[42,43,44]
        control = next(x for x in variants['candidates'] if x['model_type']==kind)
        scores = []
        for row in record['runs']:
            seed = row['seed']
            item = control
            if seed != 42:
                directory = results/'variants'/'replicates'/f'seed{seed}'/kind
                selection = verify_training(directory, meta)
                assert len(selection['candidates'])==1
                item = selection['candidates'][0]
                assert item['provenance']==control['provenance']
                assert item['parameters']==control['parameters']
                assert item['config']==dict(control['config'], seed=seed)
                assert item['epochs_completed']==60 or item['epochs_completed']==item['best_epoch']+10
            assert item['best_epoch']==row['best_epoch'] and row['BLEU-4']==item['best_val_bleu4']
            scores.append(item['best_val_bleu4'])
        assert abs(np.mean(scores)-record['mean'])<1e-10
        assert abs(np.std(scores,ddof=1)-record['sample_std'])<1e-10

    for kind,control_dir,selection in [('transformer',results,primary),('pre_ln',results/'variants',variants)]:
        directory = results/'warmup'/kind
        warmed = verify_training(directory, meta)
        assert len(warmed['candidates'])==1
        candidate = warmed['candidates'][0]
        reference = next(r for r in selection['candidates'] if r['model_type']==kind and r['config']['lr']==.001)
        assert candidate['parameters']==reference['parameters']
        assert candidate['epochs_completed']==20 and reference['epochs_completed']>=20
        assert candidate['config']==dict(reference['config'],epochs=20,patience=20,
                                        scheduler='linear 0.1/0.55/1 in epochs 1-3, original 60-epoch cosine from epoch 4')
        def rates(folder):
            with (folder/'runs'/candidate['run_id']/'history.csv').open() as f:
                return [float(row['lr']) for row in csv.DictReader(f)]
        assert np.allclose(rates(directory),[.0001,.00055,.001]+rates(control_dir)[3:20],rtol=1e-12,atol=0)

    grid = read(results/'beam_width.json')
    assert grid['split']=='valid' and grid['count']==1014 and not grid['for_selection']
    assert grid['length_penalty']==.6 and grid['max_len']==80 and grid['batch_size']==64
    assert set(grid['models'])==set(stability['models'])
    for name, digest in grid['source_sha256'].items():
        assert sha(ROOT/name)==digest
    refs = [r['en'] for r in bundle['raw']['valid']]
    for kind,item in grid['models'].items():
        folder = results if kind in PRIMARY else results/'variants'
        dec = read(folder/'decoding_selection.json')['models'][kind]
        assert item['run']==dec['run'] and item['checkpoint_sha256']==dec['checkpoint_sha256']
        assert [r['width'] for r in item['rows']]==[2,4,8]
        for row in item['rows']:
            assert len(row['predictions'])==1014 and row['seconds']>0
            assert abs(BLEU().corpus_score(row['predictions'],[refs]).score-row['bleu4'])<1e-8
        assert abs(item['rows'][1]['bleu4']-dec['candidates'][2]['BLEU-4'])<1e-6
    assert len([p for p in results.rglob('history.csv') if 'record_archive' not in p.parts])==20


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=ROOT/'results')
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
    parser.add_argument('--check-stored', action='store_true',
                        help='Compare with the existing verification record without rewriting it.')
    args=parser.parse_args(argv); results=args.results_dir
    if not __debug__:
        parser.error('Verification uses assertions. Run Python without -O.')
    bundle=load_bundle(args.data_dir)
    assert [len(bundle[s]) for s in ['train','valid','test']]==[29000,1014,1000]
    selection=verify_training(results,bundle['metadata']); summary=read(results/'summary.json')
    assert summary['selection']==selection
    stability=read(results/'seed_stability.json')
    assert stability['seeds']==[42,43,44] and stability['primary_test_seed']==42
    assert not stability['test_used_for_selection']
    for kind,item in stability['models'].items():
        values=[]
        for row in item['runs']:
            selected=selection if row['seed']==42 else verify_training(results/'replicates'/f"seed{row['seed']}"/kind,bundle['metadata'])
            candidate=next(c for c in selected['candidates'] if c['run_id']==selected['selected_runs'][kind])
            assert candidate['config']['seed']==row['seed'] and candidate['config']['lr']==item['lr']
            assert candidate['best_val_bleu4']==row['BLEU-4'] and candidate['best_epoch']==row['best_epoch']
            values.append(row['BLEU-4'])
        assert abs(np.mean(values)-item['mean'])<1e-10 and abs(np.std(values,ddof=1)-item['sample_std'])<1e-10
    assert set(stability['models'])==set(PRIMARY)
    assert len(selection['candidates'])==6
    assert {(row['model_type'],row['config']['lr']) for row in selection['candidates']}=={
        (kind,lr) for kind in PRIMARY for lr in (.001,.0005)}
    for kind,item in stability['models'].items():
        assert [r['seed'] for r in item['runs']]==[42,43,44]
    verify_evaluation(results, bundle, selection, summary)
    folder=results/'variants'
    variants=verify_training(folder,bundle['metadata'])
    report=read(folder/'summary.json')
    assert report['controls']==CONTROLS and report['selection']==variants
    assert report['evaluation_model']==summary['evaluation_model']
    assert set(variants['selected_runs'])==set(CONTROLS) and len(variants['candidates'])==2
    for row in variants['candidates']:
        ctrl=CONTROLS[row['model_type']]
        base=next(c for c in selection['candidates'] if c['model_type']==ctrl and c['config']['lr']==.001)
        for k,v in base['config'].items():
            if k not in ('run_id','model_type'):
                assert row['config'][k]==v, (ctrl,k)
        assert row['parameters']=={'bigru_attention':2926592,'pre_ln':3227200}[row['model_type']]
    verify_evaluation(folder, bundle, variants, report)
    verify_extensions(results,bundle,selection,variants)
    from validation_probes import verify as verify_probes
    verify_probes(results, bundle)
    assert read(results/'analysis.json')==compute(results,args.data_dir)
    from checkpoint_average import verify as verify_averaging
    verify_averaging(results, bundle)
    benchmark = results/'cache_benchmark.json'
    if read(results/'environment.json')['device']=='cuda' or benchmark.exists():
        from benchmark_cache import verify as verify_cache
        verify_cache(results,benchmark,args.data_dir)
    output={'passed':True,'checks':['training and evaluation source hashes','official splits and train-only tokenizer',
        'all 20 training histories and optional checkpoint hashes','validation-only LR/checkpoint/decoding winners',
        'five-model three-seed validation mean and sample SD, warmup schedules and 15 beam-width outputs','1000 ordered predictions for selected and greedy decoding',
        'independent BLEU and ROUGE recomputation','BERTScore average F1','length groups and paired sentence bootstrap',
        'all 10 validation probes, control replays and width contrasts',
        'matched ablations, paired corpus BLEU, word frequency and time budgets']}
    output['checks'].append('three within-seed averages, paired validation and conditional test decision')
    if benchmark.exists():
        output['checks'].append('KV timing, peak memory, validation baseline and token agreement summaries')
    output['verified_artifacts']={p.relative_to(results).as_posix():sha(p) for p in sorted(results.rglob('*'))
        if p.is_file() and p.suffix in ['.json','.csv'] and p.name not in ['verification.json','validation_predictions.json']
        and 'record_archive' not in p.parts}
    target = results / 'verification.json'
    if args.check_stored:
        if read(target) != output:
            raise ValueError('Published verification record or one of its files has changed.')
        print('PASS stored hashes match. No published result was rewritten.')
    else:
        candidate = target.with_suffix('.json.tmp')
        candidate.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8', newline='\n')
        candidate.replace(target)
    print('PASS:', ', '.join(output['checks']))


if __name__=='__main__': main()
