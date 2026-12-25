from pathlib import Path
import csv,sys
import numpy as np
root=Path(__file__).resolve().parent
folder=Path(sys.argv[1]) if len(sys.argv)>1 else root/'outputs/convergence'
runs={}
for seed in range(29,34):
    with (folder/f's{seed}.csv').open() as f:
        items=list(csv.DictReader(f))
    run={(r['stage'],int(r['steps'])):r for r in items}
    assert len(run)==1603 and all(int(r['seed'])==seed for r in items)
    for row in items:
        v=sum(float(row[k])*w for k,w in zip(('pde','bc','cht_int','xpinn_int','mass','stab','enthalpy'),(1,1,1,30,40,20,30)))
        np.testing.assert_allclose(v,float(row['loss']),rtol=1e-6)
    runs[seed]=run
def group(n,stage='Adam',key='loss'):
    return np.array([float(run[stage,n][key]) for run in runs.values()])
if __name__=='__main__':
    for n in (0,100,200,400,600,800,1200,1600):
        for stage in (['Adam','LBFGS'] if n in (800,1600) else ['Adam']):
            loss=group(n,stage);e=100*group(n,stage,'err_Tglob')
            print(stage,n,'loss,sd %.5f %.5f err%%,sd %.4f %.4f'%(loss.mean(),loss.std(ddof=1),e.mean(),e.std(ddof=1)))
            if stage=='LBFGS':
                for seed,a,b in zip(runs,loss,e):print(seed,'%.6f %.5f'%(a,b))
    import torch,contextlib,io
    from models.xpinn_trainer import XPINNTrainer
    torch.set_num_threads(1)
    t=XPINNTrainer()
    for seed,run in runs.items():
        for n in (800,1600):
            row=run['LBFGS',n]
            t.model.load_state_dict(torch.load(folder/f's{seed}_{n}.pth',map_location='cpu',weights_only=True))
            np.testing.assert_allclose(t.compute_loss()[0].item(),float(row['loss']),rtol=2e-5)
            with contextlib.redirect_stdout(io.StringIO()):m=t.evaluate_against_ground_truth()
            for k in row:
                if k.startswith('err_'): np.testing.assert_allclose(m[k],float(row[k]),rtol=2e-5)
    print('Checked all 10 endpoints and all 8015 loss decompositions.')
