"""Portable launcher for the six shared relative-MSE acquisition policies.

Default: print the frozen command. Add --execute to start training.
NLL policies have separate fits and are documented in docs/REPRODUCTION.md.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
METHODS=('residual_tail_static_allocation','target_mass_random','random','coreset_latent','lcmd_latent','ensemble_uncertainty')

def command(args):
    data=f'tailrisk_al/data/burgers_medium_seed{args.seed}.npz' if args.task=='burgers' else {
        'ce':'tailrisk_al/data/ce_medium_train10000_seed42.npz','darcy':'tailrisk_al/data/darcy_medium_seed42.npz',
        'cns':'tailrisk_al/data/cns_medium_seed42.npz'}[args.task]
    fno=args.architecture=='fno'
    output=args.output or f'tailrisk_al/runs/public/{args.architecture}/{args.task}/seed{args.seed}/{args.method}'
    cmd=[sys.executable,'-B','-u','-m','tailrisk_al.run_cns' if args.task=='cns' else 'tailrisk_al.run_burgers',
         '--data',data,'--output_dir',output,'--methods',args.method,'--seed',str(args.seed),
         '--initial_n','256','--query_size','256','--clusters','10','--folds','3','--risk_quantile','0.90',
         '--probe_epochs','150','--final_epochs',str(800 if fno and args.task!='ce' else 400),
         '--final_eval_every',str(40 if not fno and args.task=='burgers' else 20),
         '--architecture',args.architecture,'--width',str(32 if fno else 128),
         '--batch_size',str(16 if fno and args.task=='darcy' else 64),'--device',args.device,
         '--budgets',*[str(x) for x in args.budgets]]
    if fno:cmd+=['--fno_modes',str(12 if args.task=='darcy' else 16),'--fno_padding',str(4 if args.task in ('darcy','cns') else 0)]
    return cmd,data,output

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=('ce','burgers','darcy','cns'),default='burgers')
    p.add_argument('--architecture',choices=('deeponet','fno'),default='deeponet')
    p.add_argument('--method',choices=METHODS,default=METHODS[0])
    p.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    p.add_argument('--budgets',type=int,nargs='+',default=[512,1024,2048,4096])
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--output')
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    if args.budgets!=sorted(set(args.budgets)) or any(b not in (512,1024,2048,4096) for b in args.budgets):p.error('Use ascending, unique paper budgets: 512 1024 2048 4096')
    cmd,data,output=command(args)
    print(json.dumps({'cwd':str(ROOT),'command':cmd,'data':data,'output':output},indent=2))
    if not args.execute:
        print('Plan only; no training or data writes. Add --execute to run.');return
    target=ROOT/output
    if target.exists():raise FileExistsError(f'Output already exists; use a new --output directory: {target}')
    manifest=json.loads((ROOT/'configs/datasets.json').read_text())
    if not (ROOT/data).is_file():raise FileNotFoundError(f'Prepare or extract the data first: {data}')
    if data in manifest:
        assert hashlib.sha256((ROOT/data).read_bytes()).hexdigest()==manifest[data]['sha256'],'Dataset differs from frozen paper file'
    env=dict(os.environ,OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',PYTHONIOENCODING='utf-8')
    subprocess.run(cmd,cwd=ROOT,env=env,check=True)

if __name__=='__main__':main()
