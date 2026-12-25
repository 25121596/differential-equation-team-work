"""Compare normalized depth with resistance in the input and additive baseline."""
from run_convergence import run,ROOT
import argparse
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'replay_modes')
    p.add_argument('--mode',choices=['depth','feature','base','both'],nargs='+',default=['depth','feature','base'])
    p.add_argument('--seed',type=int,nargs='+',default=list(range(29,34)))
    a=p.parse_args()
    for m in a.mode:
        d=a.out/m
        d.mkdir(parents=True,exist_ok=True)
        for n in a.seed:run(n,d,m,800)
