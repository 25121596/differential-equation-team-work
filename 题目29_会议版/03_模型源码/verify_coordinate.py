"""Reconstruct the matched design from fixed-budget weights and archived histories."""
import csv,sys,io,contextlib,argparse
from pathlib import Path
import torch,numpy as np
root=Path(__file__).resolve().parent
from models.xpinn_trainer import XPINNTrainer
def verify(folder,control):
    torch.set_num_threads(1)
    out=[]
    fields={}
    for mode in ('depth','feature','base','both'):
        d=control if mode=='both' else folder/mode
        for n in range(29,34):
            with (d/f's{n}.csv').open() as f:
                rows=list(csv.DictReader(f))
            row,=[r for r in rows if r['stage']=='LBFGS' and r['steps']=='800']
            assert int(row['seed'])==n
            torch.manual_seed(n)
            tr=XPINNTrainer()
            for net in (tr.model.net_s_L,tr.model.net_s_R):
                net.thermal_feature=mode in ('both','feature')
                net.thermal_base=mode in ('both','base')
            np.testing.assert_allclose(tr.compute_loss()[0].item(),float(rows[0]['loss']),rtol=2e-5)
            tr.model.load_state_dict(torch.load(d/f's{n}_800.pth',weights_only=True,map_location='cpu'))
            np.testing.assert_allclose(tr.compute_loss()[0].item(),float(row['loss']),rtol=2e-5)
            with contextlib.redirect_stdout(io.StringIO()):m=tr.evaluate_against_ground_truth()
            for k in row:
                if k.startswith('err_'):np.testing.assert_allclose(m[k],float(row[k]),rtol=2e-5)
            fields[f'{mode}_{n}']=m['T_s_pred']
            out.append(dict(mode=mode,seed=n,iterations=int(row['iterations']),loss=float(row['loss']),global_pct=100*m['err_Tglob'],solid_pct=100*m['err_Ts']))
        for k in ('global_pct','solid_pct','loss','iterations'):
            a=np.array([r[k] for r in out[-5:]])
            print(mode,k,round(a.mean(),5),round(a.std(ddof=1),5),a.round(3))
    with (folder/'paired.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
    np.savez(folder/'solid_fields.npz',**fields)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=root/'outputs/modes')
    p.add_argument('--control',type=Path,default=root/'outputs/convergence')
    a=p.parse_args();verify(a.folder,a.control)
