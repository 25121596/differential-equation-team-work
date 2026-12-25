"""Regenerate matched thermal fields and check peak metrics against the sweep."""
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from solvers.validate_thermal_reference import solve_thermal_grid
from solvers.ground_truth_fvm import load_config,kappa_solid_func
root=Path(__file__).resolve().parent
cfg=load_config(root/'configs/default_config.yaml')
result={}
for scale,name in [(1,'tbc_optimization'),(2,'08_tbc_refinement_x2'),(4,'09_tbc_refinement_x4')]:
    arch=np.load(root/'outputs'/f'{name}.npz')
    for k,label in [(2.,'uniform'),(.2,'coated')]:
        cfg['physics']['solid']['kappa_tbc']=k
        d=solve_thermal_grid(cfg,scale)
        S=d['T_s'];y=np.linspace(0,.5,len(S))
        a=np.max(S[y<=.35]);b=S[-1].max()
        i=np.where(np.isclose(arch['kappa_tbc'],k))[0].item()
        np.testing.assert_allclose([a,b],[arch['T_alloy_max'][i],arch['T_surface_max'][i]],rtol=1e-9)
        boundary=np.array([np.interp(.35,y,column) for column in S.T])
        if scale==4:
            result[label]=S
            result['y']=y
            result['x']=np.linspace(0,4,S.shape[1])
            result['T_'+label]=d['T_global']
            drop=(S[-1]-boundary)/(S[-1]-S[0])
            r=lambda z:1/kappa_solid_func(z,kappa_tbc=k)
            print('Resistance fraction and middle drop',quad(r,.35,.5)[0]/quad(r,0,.5)[0],drop[len(drop)//2])
        print('grid, K, node peak, boundary peak, hot peak',scale,k,a,boundary.max(),b)
np.savez(root/'outputs/paired_fields.npz',**result)
