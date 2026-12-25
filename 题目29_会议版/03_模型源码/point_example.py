"""One term of the solid subdomain loss, evaluated on the full training grid."""
import torch
from pathlib import Path
from models.xpinn_trainer import XPINNTrainer
from models.physics_losses import grad_tensor,kappa_solid_torch,kappa_solid_dy_torch
torch.set_num_threads(1)
t=XPINNTrainer()
t.model.load_state_dict(torch.load(Path(__file__).parent/'outputs/xpinn_model.pth',weights_only=True,map_location='cpu'))
q=t.pts_int_s_L
w=t.model.net_s_L(q)
theta=w[:,:1]
g=grad_tensor(theta,q)
lap=grad_tensor(g[:,:1],q)[:,:1]+grad_tensor(g[:,1:2],q)[:,1:2]
y=q[:,1:2]
k=kappa_solid_torch(y)
dk=kappa_solid_dy_torch(y)
a=k*lap
b=dk*g[:,1:2]
r=a+b
torch.testing.assert_close(r,t.solid_pde(q,w)[0])
i=9*12+8
for name,v in [('point',q),('theta',theta),('K',k),('K_y',dk),('theta_y',g[:,1:]),('laplacian',lap),('K laplacian',a),('K_y theta_y',b),('residual',r),('square',r**2)]:
 print(name,v[i].detach().tolist())
print('mean square over all 240 points',r.square().mean().item())
