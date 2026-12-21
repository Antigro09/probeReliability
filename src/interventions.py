"""
Five causal interventions on representation space:
    INLP    — Iterative Null-space Projection (Ravfogel et al. 2020)
    RLACE   — Relaxed Linear Adversarial Concept Erasure (Ravfogel et al. 2022)
    AlterRep — Counterfactual representation perturbation (Ravfogel et al. 2021)
    FGSM    — Fast Gradient Sign Method (Goodfellow et al. 2015)
    PGD     — Projected Gradient Descent (Madry et al. 2018)

All interventions share the same interface:
    apply(X, zc, ze, validation_probe, ...) -> X_post
where X is (N, D) representations and X_post is the modified (N, D) tensor.

INLP / RLACE produce a fixed projection that's applied uniformly to all
inputs (population-level). AlterRep / FGSM / PGD modify each input
individually based on its own gradient. We expose both styles through
the same callable API.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .probes import LinearProbe


# ---------------------------------------------------------------------------
# INLP
# ---------------------------------------------------------------------------

def inlp_projection(
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    num_iters: int = 10,
    epochs: int = 100,
    lr: float = 0.1,
    early_stop_acc: float = 0.55,
) -> torch.Tensor:
    """
    Compute the INLP projection matrix P that iteratively nullifies
    linearly decodable target information.

    Returns:
        P: (D, D) tensor on CPU. To intervene: X_post = X @ P.
    """
    d = X.shape[1]
    Xc = X.detach().clone().float()
    P = torch.eye(d)
    for _ in range(num_iters):
        clf = LinearProbe(d).to(device)
        opt = torch.optim.SGD(clf.parameters(), lr=lr)
        Xd = Xc.to(device)
        yd = y.to(device)
        for _ in range(epochs):
            logits = clf(Xd)
            loss = F.cross_entropy(logits, yd)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            preds = clf(Xd).argmax(dim=-1)
            acc = (preds == yd).float().mean().item()
        if acc < early_stop_acc:
            break
        # Project out the discriminant direction
        w = clf.linear.weight.detach().cpu()  # (2, D)
        v = F.normalize(w[0:1], dim=1)         # (1, D)
        P_step = torch.eye(d) - v.T @ v
        P = P @ P_step
        Xc = Xc @ P_step
    return P


def apply_inlp(X: torch.Tensor, zc: torch.Tensor, *,
               device: torch.device, num_iters: int = 10) -> torch.Tensor:
    """Convenience wrapper: compute P from (X, zc) and return X @ P."""
    P = inlp_projection(X, zc, device=device, num_iters=num_iters)
    return X @ P


# ---------------------------------------------------------------------------
# RLACE (rank-r adversarial erasure)
# ---------------------------------------------------------------------------

def _fantope_eigs(D: torch.Tensor, rank: int) -> torch.Tensor:
    """Project eigenvalues onto {0 <= x <= 1, sum x = rank} by bisection
    (RLACE solve_constraint)."""
    lo, hi = D.min() - 1.0, D.max()
    for _ in range(60):
        th = (lo + hi) / 2
        if (D - th).clamp(0, 1).sum() > rank:
            lo = th
        else:
            hi = th
    return (D - (lo + hi) / 2).clamp(0, 1)


def _fresh_probe_bce(Xtr, ytr, Xva, yva, Q, iters: int = 50) -> float:
    """Held-out BCE of a FRESH linear probe trained on X with span(Q) removed."""
    Xp_tr = Xtr - (Xtr @ Q) @ Q.T
    Xp_va = Xva - (Xva @ Q) @ Q.T
    clf = nn.Linear(Xtr.shape[1], 1).to(Xtr.device)
    opt = torch.optim.LBFGS(clf.parameters(), lr=1, max_iter=iters,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (F.binary_cross_entropy_with_logits(clf(Xp_tr).squeeze(-1), ytr)
                + 1e-4 * clf.weight.pow(2).sum())
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return F.binary_cross_entropy_with_logits(clf(Xp_va).squeeze(-1), yva).item()


def rlace_projection(
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    rank: int = 1,
    steps: int = 500,
    lr: float = 2e-2,
    inner_steps: int = 1,
    batch: int = 256,
    eval_every: int = 50,
    seed: int = 0,
) -> torch.Tensor:
    """
    RLACE (Ravfogel et al., 2022), following the reference rlace.py loop:
    alternate an adversarial SGD step on a relaxed symmetric P (then project
    its eigenvalues onto the rank-r Fantope) with predictor steps on X(I - P).
    Every eval_every steps the current top-r eigenvectors are scored by the
    held-out BCE of a fresh linear probe, and the most erasing one is kept.

    X is scaled by one global scalar (keeps orthogonality) so lr is
    meaningful across models. lr = 2e-2 converges within the configured 500
    steps on real reps (GPT-2 SVA middle layer: held-out probe accuracy after
    erasure 0.556 at 500 or 2000 steps); the Canby default 5e-3 needs ~2000. Returns the projection P = I - Q Q^T (on CPU)
    where Q is the learned D x rank orthonormal basis.

    Replaces an earlier simplified version that built Q under no_grad, so the
    subspace never trained and the edit was a random rank-r projection.
    """
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    n, d = X.shape
    perm = torch.randperm(n, generator=g)
    n_va = max(1, n // 5)
    va, tr = perm[:n_va], perm[n_va:]
    Xf = X.float()
    Xf = Xf - Xf[tr].mean(dim=0, keepdim=True)
    scale = Xf[tr].pow(2).mean().sqrt().clamp_min(1e-8)
    Xs = (Xf / scale).to(device)
    yf = y.float().to(device)
    Xtr, ytr, Xva, yva = Xs[tr], yf[tr], Xs[va], yf[va]

    P = 1e-1 * torch.randn(d, d, generator=g)
    P = ((P + P.T) / 2).to(device).requires_grad_(True)
    pred = nn.Linear(d, 1).to(device)
    opt_p = torch.optim.SGD([P], lr=lr, weight_decay=1e-5)
    opt_c = torch.optim.SGD(pred.parameters(), lr=lr, weight_decay=1e-5)
    eye = torch.eye(d, device=device)

    def top_basis():
        with torch.no_grad():
            _, V = torch.linalg.eigh(((P + P.T) / 2).detach().cpu().double())
            return V[:, -rank:].float().to(device)

    best_bce, best_Q = -1.0, top_basis()
    for it in range(steps):
        idx = torch.randint(0, len(Xtr), (batch,), generator=g).to(device)
        opt_p.zero_grad()
        Ps = (P + P.T) / 2
        loss_p = -F.binary_cross_entropy_with_logits(
            pred(Xtr[idx] @ (eye - Ps)).squeeze(-1), ytr[idx])
        loss_p.backward()
        opt_p.step()
        with torch.no_grad():
            D, V = torch.linalg.eigh(((P + P.T) / 2).detach().cpu().double())
            P.data = (V @ torch.diag(_fantope_eigs(D, rank)) @ V.T).float().to(device)
        for _ in range(inner_steps):
            idx = torch.randint(0, len(Xtr), (batch,), generator=g).to(device)
            opt_c.zero_grad()
            Ps = ((P + P.T) / 2).detach()
            loss_c = F.binary_cross_entropy_with_logits(
                pred(Xtr[idx] @ (eye - Ps)).squeeze(-1), ytr[idx])
            loss_c.backward()
            opt_c.step()
        if (it + 1) % eval_every == 0 or it == steps - 1:
            Q = top_basis()
            bce = _fresh_probe_bce(Xtr[:4000], ytr[:4000], Xva, yva, Q)
            if bce > best_bce:
                best_bce, best_Q = bce, Q

    Q = best_Q.cpu()
    return torch.eye(d) - Q @ Q.T


def apply_rlace(X: torch.Tensor, zc: torch.Tensor, *,
                device: torch.device, rank: int = 1,
                steps: int = 500) -> torch.Tensor:
    P = rlace_projection(X, zc, device=device, rank=rank, steps=steps)
    return X @ P


# ---------------------------------------------------------------------------
# AlterRep — direction-based counterfactual
# ---------------------------------------------------------------------------

def apply_alterrep(
    X: torch.Tensor,
    zc: torch.Tensor,
    *,
    validation_probe: LinearProbe,
    device: torch.device,
    alpha: float = 1.0,
) -> torch.Tensor:
    """
    AlterRep: shift each example along the validation probe's
    discriminant direction in the direction OPPOSITE its current label.

    For a binary linear probe with weight w, the discriminant direction
    is w[1] - w[0]. We shift each example by alpha * (sign-flip * unit_dir).
    """
    w = validation_probe.linear.weight.detach()    # (2, D)
    direction = (w[1] - w[0]).to(device)
    direction = direction / (direction.norm() + 1e-9)

    Xd = X.to(device).float()
    zd = zc.to(device)
    # If label is 1 (singular), shift toward 0 (plural) means subtract direction.
    sign = torch.where(zd == 1, -1.0, 1.0).unsqueeze(1)  # (N, 1)
    Xp = Xd + alpha * sign * direction.unsqueeze(0)
    return Xp.cpu()


# ---------------------------------------------------------------------------
# FGSM and PGD — adversarial
# ---------------------------------------------------------------------------

def apply_fgsm(
    X: torch.Tensor,
    zc: torch.Tensor,
    *,
    validation_probe: LinearProbe,
    device: torch.device,
    epsilon: float = 0.5,
) -> torch.Tensor:
    """
    Fast Gradient Sign Method: perturb each example by epsilon * sign(grad)
    where grad is the gradient of the cross-entropy loss w.r.t. the
    representation, evaluated at the validation probe.
    """
    Xd = X.to(device).float().clone().requires_grad_(True)
    yd = zc.to(device)
    logits = validation_probe(Xd)
    loss = F.cross_entropy(logits, yd)
    grad = torch.autograd.grad(loss, Xd)[0]
    Xp = Xd.detach() + epsilon * grad.sign()
    return Xp.cpu()


def apply_pgd(
    X: torch.Tensor,
    zc: torch.Tensor,
    *,
    validation_probe: LinearProbe,
    device: torch.device,
    epsilon: float = 0.5,
    steps: int = 10,
    alpha: float = 0.1,
) -> torch.Tensor:
    """
    Projected Gradient Descent: iterative FGSM clipped to an L_inf ball
    of radius epsilon around the original point.
    """
    Xd = X.to(device).float()
    yd = zc.to(device)
    Xp = Xd.clone()
    for _ in range(steps):
        Xp = Xp.detach().requires_grad_(True)
        logits = validation_probe(Xp)
        loss = F.cross_entropy(logits, yd)
        grad = torch.autograd.grad(loss, Xp)[0]
        Xp = Xp.detach() + alpha * grad.sign()
        # Project back to L_inf ball of radius epsilon
        delta = torch.clamp(Xp - Xd, min=-epsilon, max=epsilon)
        Xp = Xd + delta
    return Xp.cpu()


# ---------------------------------------------------------------------------
# Unified registry
# ---------------------------------------------------------------------------

@dataclass
class InterventionConfig:
    inlp_iters: int = 10
    rlace_rank: int = 1
    rlace_steps: int = 500
    alterrep_alpha: float = 1.0
    fgsm_eps: float = 0.5
    pgd_eps: float = 0.5
    pgd_steps: int = 10
    pgd_alpha: float = 0.1


def run_all_interventions(
    X: torch.Tensor,
    zc: torch.Tensor,
    validation_probe: LinearProbe,
    device: torch.device,
    cfg: InterventionConfig | None = None,
) -> dict[str, torch.Tensor]:
    """
    Apply all five interventions and return a dict
        {"INLP": X_post, "RLACE": X_post, ...}
    """
    cfg = cfg or InterventionConfig()
    out: dict[str, torch.Tensor] = {}
    out["INLP"] = apply_inlp(X, zc, device=device, num_iters=cfg.inlp_iters)
    out["RLACE"] = apply_rlace(X, zc, device=device,
                               rank=cfg.rlace_rank, steps=cfg.rlace_steps)
    out["AlterRep"] = apply_alterrep(X, zc, validation_probe=validation_probe,
                                     device=device, alpha=cfg.alterrep_alpha)
    out["FGSM"] = apply_fgsm(X, zc, validation_probe=validation_probe,
                             device=device, epsilon=cfg.fgsm_eps)
    out["PGD"] = apply_pgd(X, zc, validation_probe=validation_probe,
                           device=device, epsilon=cfg.pgd_eps,
                           steps=cfg.pgd_steps, alpha=cfg.pgd_alpha)
    return out
