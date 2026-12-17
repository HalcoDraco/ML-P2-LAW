"""Position-preserving measurements, identical for every task and checkpoint."""

import math
import numpy as np
import torch

SCALARS = ["state_rms", "step_rms", "relative_movement", "lag2_rms",
           "turn_cosine", "mean_vector_norm", "position_variance",
           "position_relative_p50", "position_relative_p90", "position_relative_p99"]


class Recorder:
    def __init__(self, net, lengths, dense, raw, steps, projection_dim=32, tracked_positions=16):
        self.net, self.lengths = net, lengths
        batch, length = len(lengths), net.config.model.length
        width = net.vocab_embed.matrix.shape[1]
        self.length, self.width, self.dense, self.raw = length, width, dense, min(int(raw),batch)
        self.milestones={1,2,4,8,16,32,64,128,steps}
        self.names = ["input"] + [f"block_{i+1:02d}" for i in range(len(net.blocks))] + ["outgoing_carry"]
        self.readouts = [0, len(net.blocks)//2, len(net.blocks), len(net.blocks)+1]
        self.mask = torch.arange(length, device=lengths.device)[None] >= lengths[:, None]
        self.previous, self.older, self.previous_delta = {}, {}, {}
        generator = torch.Generator().manual_seed(17021)
        basis = torch.linalg.qr(torch.randn(width, min(width, projection_dim), generator=generator), mode="reduced").Q
        self.projection = basis.to(lengths.device) * math.sqrt(width / basis.shape[1])
        # Fixed relative output positions, sampled uniformly without labels or token identities.
        self.tracked = torch.stack([
            torch.linspace(int(prefix), length-1, tracked_positions, device=lengths.device).round().long()
            for prefix in lengths
        ])
        self.scalars, self.position_movement = [], []
        self.projected, self.features, self.raw_states = [], [], []
        self.layers, self.layer_steps = [], []
        self.current_layers = {}
        self.current, self.current_position = {}, {}
        self.current_projection, self.current_features, self.current_raw = {}, {}, {}
        self.logits = None
        self.handles = [net.blocks[0].register_forward_pre_hook(lambda m, a: self.observe(0, a[0]))]
        for i, block in enumerate(net.blocks):
            self.handles.append(block.register_forward_hook(
                lambda m, a, out, point=i+1: self.observe(point, out)))
        self.handles.append(net.output_layer.register_forward_hook(self.capture_logits))

    def capture_logits(self, _module, _args, logits):
        self.logits = logits

    def observe(self, point, tensor):
        x = tensor.detach().float()
        weight = self.mask[..., None]
        count = weight.sum(1).clamp_min(1)
        average = (x * weight).sum(1) / count
        state_rms = ((x.square()*weight).sum((1,2)) / (count[:,0]*self.width)).sqrt()
        if point in self.previous:
            old = self.previous[point]
            delta = x - old
            step_rms = ((delta.square()*weight).sum((1,2)) / (count[:,0]*self.width)).sqrt()
            old_rms = ((old.square()*weight).sum((1,2)) / (count[:,0]*self.width)).sqrt()
            relative = step_rms / old_rms.clamp_min(1.e-12)
            position = delta.norm(dim=-1) / old.norm(dim=-1).clamp_min(1.e-12)
            position = position.masked_fill(~self.mask, float("nan"))
            quantiles = torch.nanquantile(position, torch.tensor([.5,.9,.99], device=x.device), dim=1).T
        else:
            delta = torch.zeros_like(x)
            step_rms = torch.full_like(state_rms, float("nan"))
            relative = step_rms
            position = torch.full(x.shape[:2], float("nan"), device=x.device)
            quantiles = step_rms[:,None].expand(-1,3)
        lag2 = torch.full_like(state_rms, float("nan"))
        turn = lag2.clone()
        if point in self.older:
            lag2 = (((x-self.older[point]).square()*weight).sum((1,2)) / (count[:,0]*self.width)).sqrt()
            a, b = (delta*weight).flatten(1), (self.previous_delta[point]*weight).flatten(1)
            denominator = a.norm(dim=1)*b.norm(dim=1)
            turn = (a*b).sum(1) / denominator.clamp_min(1.e-30)
            turn = turn.masked_fill(denominator < 1.e-25, float("nan"))
        variance = (((x-average[:,None]).square()*weight).sum((1,2)) / count[:,0])
        self.current[point] = torch.stack([state_rms,step_rms,relative,lag2,turn,
                                          average.norm(dim=-1),variance,*quantiles.unbind(-1)],-1)
        self.current_position[point] = position
        if self.dense and len(self.scalars)+1 in self.milestones:
            self.current_layers[point] = x.gather(1,self.tracked[...,None].expand(-1,-1,self.width)).clone()
        if self.dense and point in self.readouts:
            self.current_projection[point] = x @ self.projection
            selected = x.gather(1,self.tracked[...,None].expand(-1,-1,self.width))
            self.current_features[point] = selected.clone()
            if self.raw:
                self.current_raw[point] = x[:self.raw].clone()
        if point in self.previous:
            self.older[point] = self.previous[point]
        self.previous[point] = x.clone()
        self.previous_delta[point] = delta

    def finish_step(self, outgoing):
        self.observe(len(self.names)-1, outgoing)
        self.scalars.append(torch.stack([self.current[i] for i in range(len(self.names))],1))
        self.position_movement.append(torch.stack([self.current_position[i] for i in range(len(self.names))],1))
        if self.dense:
            self.projected.append(torch.stack([self.current_projection[i] for i in self.readouts],1))
            self.features.append(torch.stack([self.current_features[i] for i in self.readouts],1))
            if self.raw:
                # Move the complete examples off GPU every pass; only the first four are kept.
                self.raw_states.append(torch.stack([self.current_raw[i] for i in self.readouts],1).cpu())
            if len(self.scalars) in self.milestones:
                self.layers.append(torch.stack([self.current_layers[i] for i in range(len(self.names))],1))
                self.layer_steps.append(len(self.scalars))
        self.current, self.current_position = {}, {}
        self.current_projection, self.current_features, self.current_raw = {}, {}, {}
        self.current_layers = {}

    def arrays(self):
        result = dict(scalars=torch.stack(self.scalars,1).cpu().numpy(),
                      position_relative=torch.stack(self.position_movement,1).cpu().numpy())
        if self.dense:
            projected=torch.stack(self.projected,1)
            delta=projected[:,1:]-projected[:,:-1]
            weight=self.mask[:,None,None,:,None]
            common=(delta*weight).sum(3,keepdim=True)/weight.sum(3,keepdim=True).clamp_min(1)
            residual=(delta-common)*weight
            flattened=residual.permute(0,2,3,1,4).flatten(-2)
            norm=flattened.norm(dim=-1,keepdim=True)
            normalized=flattened/norm.clamp_min(1.e-12)
            coherence=normalized@normalized.transpose(-1,-2)
            valid=(norm[...,0]>1.e-12)&self.mask[:,None,:]
            coherence=coherence.masked_fill(~(valid[...,None]&valid[...,None,:]),float('nan'))
            result.update(projected=projected.cpu().numpy(),
                          features=torch.stack(self.features,1).cpu().numpy(),
                          layer_features=torch.stack(self.layers,1).cpu().numpy(),
                          layer_steps=np.asarray(self.layer_steps),
                          vector_coherence=coherence.cpu().numpy(),
                          tracked_positions=self.tracked.cpu().numpy(),
                          projection=self.projection.cpu().numpy())
        if self.raw:
            result["full_states"] = torch.stack(self.raw_states,1).numpy()
        return result

    def close(self):
        for handle in self.handles:
            handle.remove()


def dimension_from_gram(gram):
    """Centered temporal spectrum. Constant trajectories have dimension zero."""
    centered = gram - gram.mean(-1,keepdims=True) - gram.mean(-2,keepdims=True) + gram.mean((-1,-2),keepdims=True)
    eigenvalues = np.maximum(np.linalg.eigvalsh(centered),0)
    total = eigenvalues.sum(-1)
    scale = np.trace(gram,axis1=-2,axis2=-1)
    active = total > np.maximum(scale*1.e-12,1.e-25)
    denominator = np.square(eigenvalues).sum(-1)
    pr = np.divide(total**2,denominator,out=np.zeros_like(total),where=active)
    explained = np.cumsum(eigenvalues[...,::-1],axis=-1)
    d90 = np.where(active,(explained < .9*total[...,None]).sum(-1)+1,0)
    return pr,d90,total


def cka(x,y):
    """Return ordinary linear CKA and U-centered Gram CKA on matching rows."""
    x,y = x.astype(np.float64),y.astype(np.float64)
    x,y = x-x.mean(0),y-y.mean(0)
    k,l = x@x.T,y@y.T
    denominator = np.linalg.norm(k)*np.linalg.norm(l)
    ordinary = float((k*l).sum()/denominator) if denominator > 1.e-25 else None
    n=len(x)
    if n < 4:
        return ordinary,None
    np.fill_diagonal(k,0); np.fill_diagonal(l,0)
    def inner(a,b):
        return ((a*b).sum()+a.sum()*b.sum()/((n-1)*(n-2))
                -2*(a.sum(1)*b.sum(1)).sum()/(n-2))
    scale = inner(k,k)*inner(l,l)
    unbiased = float(inner(k,l)/np.sqrt(scale)) if scale > 1.e-25 else None
    return ordinary,unbiased
