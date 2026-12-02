"""Learned-UQ training receives queried labels only; scoring receives no labels."""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch

from tailrisk_al.model import seed_everything
from tailrisk_al.predictive_uq_model import (
    UQConfig, gaussian_nll, predict_distribution, distribution_diagnostics,
)
from tailrisk_al.run_darcy_fixed_selection_control import state_digest


def make_optimizer(model, config):
    # Always new: network warm-start does not restore Adam moments or LR.
    return torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)


def learning_rate(epoch, config):
    return max(config.minimum_learning_rate, config.learning_rate*config.learning_rate_decay**(epoch-1))


def train_uq_round(model, queried_a, queried_u, x, input_mean, input_std,
                   config: UQConfig, seed, device, folder):
    """No candidate targets, validation arrays or test arrays in this interface."""
    if len(queried_a) != len(queried_u) or not len(queried_a):
        raise ValueError("Invalid queried subset")
    seed_everything(seed)
    model.to(device)
    optimizer = make_optimizer(model, config)
    if optimizer.state:
        raise ValueError("UQ optimizer unexpectedly inherited moments")
    start_state = state_digest(model)
    rng = np.random.default_rng(seed)
    x_tensor = torch.from_numpy(np.asarray(x,dtype=np.float32)).to(device)
    history, order_hash = [], hashlib.sha256()
    started = time.perf_counter()
    with (folder/"history.jsonl").open("x",encoding="utf-8") as log:
        for epoch in range(1,config.epochs+1):
            model.train()
            rate = learning_rate(epoch,config)
            for group in optimizer.param_groups:
                group["lr"] = rate
            order = rng.permutation(len(queried_a))
            order_hash.update(order.astype("<i8").tobytes())
            losses = []
            for offset in range(0,len(order),config.batch_size):
                ids = order[offset:offset+config.batch_size]
                a = torch.from_numpy(((queried_a[ids]-input_mean)/input_std).astype(np.float32)).to(device)
                u = torch.from_numpy(queried_u[ids].astype(np.float32)).to(device)
                optimizer.zero_grad(set_to_none=True)
                mu,s = model(a,x_tensor)
                loss = gaussian_nll(mu,s,u)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),config.gradient_clip_norm)
                if not torch.isfinite(norm):
                    raise FloatingPointError(f"Nonfinite UQ gradient at epoch{epoch}")
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            row = dict(epoch=epoch,learning_rate=rate,online_nll=float(np.mean(losses)))
            if epoch==1 or epoch==config.epochs or epoch%config.eval_every==0:
                mu,s = predict_distribution(model,queried_a,x,input_mean,input_std,config.batch_size,device)
                row["train"] = distribution_diagnostics(mu,s,queried_u)
                print(f"UQ n={len(queried_a)} epoch{epoch}/{config.epochs}: NLL={row['train']['nll']:.6f}, "
                      f"trainL2={row['train']['mean_metrics']['relative_l2']:.6f}, log_sigma_sd={row['train']['log_sigma_std']:.6f}",flush=True)
            history.append(row)
            log.write(json.dumps(row,allow_nan=False)+"\n"); log.flush()
    return dict(config=config.to_dict(),seed=int(seed),n=len(queried_a),history=history,
        checkpoint_rule="last_epoch; no validation-label selection",start_state_sha256=start_state,
        end_state_sha256=state_digest(model),optimizer="fresh Adam; moments empty at start",optimizer_start_state_empty=True,
        epoch_orders_sha256=order_hash.hexdigest(),gradient_updates=config.epochs*int(np.ceil(len(queried_a)/config.batch_size)),
        elapsed_seconds=time.perf_counter()-started)


def top_uncertainty(candidates, log_sigma, total):
    candidates = np.asarray(candidates,dtype=np.int64)
    s = np.asarray(log_sigma)
    if candidates.ndim!=1 or s.shape!=candidates.shape or len(np.unique(candidates))!=len(candidates):
        raise ValueError("Invalid candidate identities/scores")
    if not np.isfinite(s).all():
        raise FloatingPointError("Nonfinite candidate UQ")
    if total<0 or total>len(candidates):
        raise ValueError("Invalid query size")
    order = np.lexsort((candidates,-s))[:total]
    return np.sort(candidates[order])


def query(model, candidate_a, candidate_ids, x, input_mean, input_std, total, config, device):
    """Scores depend only on observable candidate inputs, never their solutions."""
    _,scores = predict_distribution(model,candidate_a,x,input_mean,input_std,config.batch_size,device)
    return top_uncertainty(candidate_ids,scores,total),scores
