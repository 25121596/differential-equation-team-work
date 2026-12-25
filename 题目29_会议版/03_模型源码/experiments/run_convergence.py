"""Paired budget experiment. No reference access until optimization has finished."""
from pathlib import Path
import sys, csv, argparse, copy, contextlib, io
import torch, numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.xpinn_trainer import XPINNTrainer

def run(seed,out,mode="both",limit=1600):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr=XPINNTrainer()
    net=tr.model
    for solid in (net.net_s_L,net.net_s_R):
        solid.thermal_feature=mode in ("both","feature")
        solid.thermal_base=mode in ("both","base")
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=800,eta_min=.0001)
    rows=[]; checkpoints=[]
    def record(stage,n,loss,details,keep=False,niter=0,calls=0):
        row=dict(seed=seed,stage=stage,steps=n,loss=loss.item(),**details,iterations=niter,calls=calls)
        rows.append(row)
        if keep: checkpoints.append((row,copy.deepcopy(net.state_dict())))
    for i in range(limit+1):
        opt.zero_grad()
        loss,details=tr.compute_loss()
        record('Adam',i,loss,details,i%50==0 or i in (1,10,25))
        if i in (800,1600):
            state=copy.deepcopy(net.state_dict())
            polish=torch.optim.LBFGS(net.parameters(),max_iter=40,line_search_fn='strong_wolfe',tolerance_grad=1e-7,tolerance_change=1e-9)
            def closure():
                polish.zero_grad()
                v,_=tr.compute_loss()
                v.backward()
                return v
            polish.step(closure)
            info=polish.state[next(net.parameters())]
            record('LBFGS',i,*tr.compute_loss(),True,info['n_iter'],info['func_evals'])
            torch.save(net.state_dict(),out/f's{seed}_{i}.pth')
            net.load_state_dict(state)
            if i==limit: break
            opt.zero_grad()
            loss,_=tr.compute_loss()
        loss.backward()
        opt.step()
        if i<800: sch.step()
    for row,state in checkpoints:
        net.load_state_dict(state)
        with contextlib.redirect_stdout(io.StringIO()):
            metrics=tr.evaluate_against_ground_truth()
        row.update({k:float(v) for k,v in metrics.items() if k.startswith('err_')})
        if row['stage']=='LBFGS': print(row,flush=True)
    with (out/f's{seed}.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'replay')
    p.add_argument('--seed',type=int,nargs='+',default=list(range(29,34)))
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    for seed in a.seed: run(seed,a.out)
