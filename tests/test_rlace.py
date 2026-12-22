"""RLACE must actually learn the concept subspace.

Regression test: the outer step used to orthonormalize U under no_grad,
so U never got a gradient and RLACE returned a random rank-1 projection.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.interventions import rlace_projection


def _toy(n=2000, d=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 2, (n,), generator=g)
    X = torch.randn(n, d, generator=g)
    axis = torch.zeros(d)
    axis[3] = 1.0
    X = X + 3.0 * (2 * y.float() - 1).unsqueeze(1) * axis
    return X, y, axis


def _probe_acc(X, y, epochs=300):
    torch.manual_seed(0)
    clf = nn.Linear(X.shape[1], 2)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(clf(X), y).backward()
        opt.step()
    return (clf(X).argmax(1) == y).float().mean().item()


def test_rlace_learns_and_erases_concept():
    torch.manual_seed(0)
    X, y, axis = _toy()
    assert _probe_acc(X, y) > 0.95
    P = rlace_projection(X, y, torch.device("cpu"), rank=1)
    # Removed direction = the eigenvector of I - P with eigenvalue 1.
    evals, evecs = torch.linalg.eigh(torch.eye(P.shape[0]) - P)
    removed = evecs[:, evals.argmax()]
    assert abs(float(removed @ axis)) > 0.9
    assert _probe_acc(X @ P, y) < 0.6
