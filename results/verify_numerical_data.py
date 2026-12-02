"""Recompute primary paired gains and conditional bootstrap from companion CSVs.

Python standard library only; no training, selection, solver, or model files.
"""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean

BASE=Path(__file__).resolve().parent
PDES=('ce','burgers','darcy','cns')
SEEDS=(42,43,44)
BUDGETS=(512,1024,2048,4096)
OURS='residual_tail_static_allocation'
METRICS=('relative_l2','relative_l2_cvar90')


def read(name):
    with (BASE/'data'/name).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def bootstrap(gains):
    patterns=[c for c in itertools.product(range(4),repeat=3) if sum(c)==3]
    probabilities=[6/math.prod(math.factorial(n) for n in c)/27 for c in patterns]
    terms=[[sum(c[s]*gains[p][s] for s in range(3))/12 for c in patterns]
           for p in range(4)]
    draws=[]
    for indices in itertools.product(range(10),repeat=4):
        draws.append((sum(terms[p][indices[p]] for p in range(4)),
                      math.prod(probabilities[i] for i in indices)))
    draws.sort()
    result=[]
    for quantile in (.025,.975):
        cumulative=0
        for value,weight in draws:
            cumulative+=weight
            if cumulative>=quantile:
                result.append(value)
                break
    return result


def main():
    manifest=json.loads((BASE/'data/manifest_20261111.json').read_text(encoding='utf-8'))
    for name,expected in manifest['sha256'].items():
        assert hashlib.sha256((BASE/'data'/name).read_bytes()).hexdigest()==expected,name
    cells=read('all_policy_cells.csv')
    assert len(cells)==672
    index={(r['architecture'],r['pde'],int(r['seed']),int(r['budget']),r['method']):r for r in cells}
    assert len(index)==672
    methods={r['method'] for r in cells}
    assert len(methods)==7
    assert set(index)==set(itertools.product(('DeepONet','FNO'),PDES,SEEDS,BUDGETS,methods))
    nll=read('nll_cells.csv')
    assert len(nll)==96
    for r in nll:
        key=(r['architecture'],r['pde'],int(r['seed']),int(r['budget']),'learned_uq')
        for metric in METRICS:
            assert float(r[metric])==float(index[key][metric])
    expected={(r['architecture'],r['metric']):r for r in read('conditional_seed_bootstrap.csv')}
    results=[]
    for arch,metric in itertools.product(('DeepONet','FNO'),METRICS):
        gains=[[[100*(1-float(index[arch,p,s,b,OURS][metric])/
                         float(index[arch,p,s,b,'target_mass_random'][metric]))
                  for b in BUDGETS] for s in SEEDS] for p in PDES]
        point=mean(g for p in gains for s in p for g in s)
        lower,upper=bootstrap([[mean(s) for s in p] for p in gains])
        row=expected[arch,metric]
        for actual,column in [(point,'mean_paired_gain_percent'),
                              (lower,'conditional_seed_bootstrap_lower'),
                              (upper,'conditional_seed_bootstrap_upper')]:
            assert math.isclose(actual,float(row[column]),abs_tol=1e-10)
        results.append(dict(architecture=arch,metric=metric,mean_paired_gain_percent=point,
                            conditional_seed_percentile_range=[lower,upper]))
    print(json.dumps(dict(status='passed',primary_policy_cells=672,nll_cells=96,
                          verified_data_files=len(manifest['sha256']),
                          summaries=results),indent=2))


if __name__=='__main__': main()
