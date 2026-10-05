"""APFL parameter-mixture local descent, vectorized over simulated clients."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit
from models import person_weights

CHECKPOINTS = (25, 50, 100, 200)
GRID = [(lr, wd) for lr in (.01, .05) for wd in (.001, .01)]


def forward(params, x):
    hidden = torch.relu(torch.bmm(x, params['w1']) + params['b1'][:, None, :])
    return (torch.bmm(hidden, params['w2']) + params['b2'][:, None, :]).squeeze(-1)


def mixture(private, shared, alpha):
    return {k: alpha.reshape((-1,)+(1,)*(v.ndim-1))*v +
               (1-alpha).reshape((-1,)+(1,)*(v.ndim-1))*shared[k]
            for k,v in private.items()}


def losses(pred, y, objective):
    loss = (pred-y).square() if objective == 'regression' else F.binary_cross_entropy_with_logits(pred,y,reduction='none')
    return loss.mean(dim=1).sum()


def update(params, gradients, lr, decay):
    adjusted = {k: g + (decay * params[k] if k.startswith('w') else 0)
                for k,g in zip(params, gradients)}
    norm = torch.sqrt(sum(g.reshape(len(g),-1).square().sum(dim=1) for g in adjusted.values()))
    factor = torch.clamp(10/(norm+1e-12), max=1.)
    return {k: (v-lr*adjusted[k]*factor.reshape((-1,)+(1,)*(v.ndim-1))).detach().requires_grad_()
            for k,v in params.items()}


class APFLModel:
    def __init__(self, names, shared, private, alpha, objective, ymean=0., yscale=1.):
        self.names = list(names)
        self.shared = {k: np.asarray(v, dtype=np.float32) for k,v in shared.items()}
        self.private = {k: np.asarray(v, dtype=np.float32) for k,v in private.items()}
        self.alpha = np.asarray(alpha, dtype=np.float32)
        self.objective, self.ymean, self.yscale = objective, ymean, yscale

    def predict(self, x, persons):
        result = np.empty(len(x))
        persons = np.asarray(persons)
        x = np.asarray(x,dtype=np.float32)
        for name in sorted(set(persons)):
            ix = persons == name
            if name in self.names:
                j = self.names.index(name)
                a = self.alpha[j]
                params = {k: a*self.private[k][j]+(1-a)*v for k,v in self.shared.items()}
            else:
                params = self.shared
            h = np.maximum(0., x[ix] @ params['w1'] + params['b1'])
            values = (h @ params['w2'] + params['b2']).ravel()
            result[ix] = values*self.yscale+self.ymean if self.objective == 'regression' else expit(values)
        return result

    def snapshot(self):
        return {'type': 'apfl', 'names': self.names,
                'shared': {k:v.tolist() for k,v in self.shared.items()},
                'private': {k:v.tolist() for k,v in self.private.items()},
                'alpha': self.alpha.tolist(), 'objective': self.objective,
                'ymean': self.ymean, 'yscale': self.yscale}

    @classmethod
    def restore(cls, data):
        return cls(**{k:v for k,v in data.items() if k != 'type'})


def train_path(x, y, persons, objective, lr, decay, checkpoints=CHECKPOINTS, seed=1729):
    """Yield immutable model checkpoints. No validation/test enters training."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    persons = np.asarray(persons)
    names = sorted(set(persons))
    n, d, h = len(names), x.shape[1], 16
    groups = [np.flatnonzero(persons == p) for p in names]
    if objective == 'pairwise':
        # training_pairs concatenates all forward examples, then all reverses.
        half = len(y)//2
        groups = [g[g < half] for g in groups]
        assert all(len(g) for g in groups)
    weights = person_weights(persons)
    ymean = float(np.average(y,weights=weights)) if objective == 'regression' else 0.
    sd = float(np.sqrt(np.average((y-ymean)**2,weights=weights))) if objective == 'regression' else 1.
    yscale = sd if sd > 1e-12 else 1.
    tx = torch.tensor(x,dtype=torch.float32)
    ty = torch.tensor((y-ymean)/yscale,dtype=torch.float32)
    shapes = {'w1': (d,h), 'b1': (h,), 'w2': (h,1), 'b2': (1,)}
    shared = {k: torch.empty(shape).uniform_(-1/math.sqrt(d if k.endswith('1') else h),
                    1/math.sqrt(d if k.endswith('1') else h)) for k,shape in shapes.items()}
    private = {k: v[None].repeat((n,)+(1,)*v.ndim).requires_grad_() for k,v in shared.items()}
    alpha = torch.full((n,),.5,requires_grad=True)
    for round_ in range(1,max(checkpoints)+1):
        local_shared = {k:v[None].repeat((n,)+(1,)*v.ndim).requires_grad_() for k,v in shared.items()}
        rate = lr/(1+round_/100)
        for step in range(2):
            indices = np.stack([rng.choice(g,16 if objective == 'pairwise' else 32,replace=True) for g in groups])
            if objective == 'pairwise':
                indices = np.concatenate([indices,indices+half],axis=1)
            bx, by = tx[indices], ty[indices]
            global_loss = losses(forward(local_shared,bx),by,objective)
            global_grads = torch.autograd.grad(global_loss,tuple(local_shared.values()))
            personal_loss = losses(forward(mixture(private,local_shared,alpha),bx),by,objective)
            gradients = torch.autograd.grad(personal_loss,tuple(private.values())+(alpha,))
            if not torch.isfinite(global_loss+personal_loss):
                raise FloatingPointError(f'Nonfinite APFL loss at round {round_}')
            private = update(private,gradients[:-1],rate,decay)
            local_shared = update(local_shared,global_grads,rate,decay)
            if step == 0:
                alpha = torch.clamp(alpha-rate*gradients[-1],0.,1.).detach().requires_grad_()
        shared = {k:v.detach().mean(dim=0) for k,v in local_shared.items()}
        if round_ in checkpoints:
            yield round_, APFLModel(names,{k:v.numpy().copy() for k,v in shared.items()},
                    {k:v.detach().numpy().copy() for k,v in private.items()},
                    alpha.detach().numpy().copy(),objective,ymean,yscale)
