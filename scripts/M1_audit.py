#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[env] = "1"
sys.dont_write_bytecode = True

import torch

DTYPE = torch.float64
H = 0.05
SYSTEMS = ("double_pendulum", "spherical_pendulum")
SETTINGS = (("primary", 5, 1e-6), ("strict", 12, 1e-10))


def load(path):
    with path.open("rb") as stream:
        if stream.read(40).startswith(b"version https://git-lfs"):
            raise RuntimeError(f"{path} is a Git LFS pointer. Fetch the release artifacts first.")
    return torch.load(path, map_location="cpu", weights_only=True)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def jac(y, x):
    return torch.stack([
        torch.autograd.grad(yi.sum(), x, retain_graph=True)[0]
        for yi in y.unbind(-1)
    ], dim=1)


def op(M):
    return torch.linalg.matrix_norm(M, ord=2)


@torch.no_grad()
def bilinear_fd(model, states, J, pairs):
    gen = torch.Generator().manual_seed(20260501)
    d = states.shape[-1]
    dirs = torch.stack([torch.randn(d, generator=gen, dtype=DTYPE)
                        for _ in range(len(states) * pairs * 2)]).view(len(states), pairs, 2, d)
    dirs /= dirs.norm(dim=-1, keepdim=True)
    hfd = 1e-5 * (1 + states.norm(dim=-1)[:, None, None, None]) / dirs.norm(dim=-1, keepdim=True)
    def evaluate(sign):
        shifted = (states[:, None, None, :] + sign * hfd * dirs).reshape(-1, d)
        return torch.cat([model.step(batch, H) for batch in shifted.split(256)]).view_as(dirs)
    actions = (evaluate(1.) - evaluate(-1.)) / (2 * hfd)
    def bilinear(ab):
        return ((ab[:, :, 0] @ J) * ab[:, :, 1]).sum(dim=-1)
    return (bilinear(actions) - bilinear(dirs)).abs().amax(dim=1)


@torch.no_grad()
def short_rollout_mse(model, test):
    reference = test[:4, :201].to(dtype=DTYPE)
    pred = model.eval().rollout(reference[:, 0], H, 200).transpose(0, 1)
    return float((pred[:, 1:] - reference[:, 1:]).square().mean())


def audit(model, states, J, cap, tol, pairs):
    model.nonlin_part.implicit_max_iters = cap
    model.nonlin_part.implicit_tol = tol
    model.eval()
    with torch.no_grad():
        deployed = model.step(states, H)
        C = model.linear_part.cayley_map(H / 2)
        fb = (model.step(deployed, -H) - states).norm(dim=-1)
        if pairs:
            fd = bilinear_fd(model, states, J, pairs)
    model.train()
    x = states.detach().clone().requires_grad_(True)
    actual = model.step(x, H)
    torch.testing.assert_close(actual.detach(), deployed, atol=1e-13, rtol=1e-13)
    W = jac(actual, x)
    direct = W.mT @ J @ W - J

    u = (states @ C.T).detach().requires_grad_(True)
    f = model.nonlin_part.vector_field
    v = u + H * f(u)
    counts = torch.zeros(len(u), dtype=torch.int64)
    active = torch.ones(len(u), dtype=torch.bool)
    margin = torch.full((len(u),), float("inf"), dtype=DTYPE)
    for _ in range(cap):
        nxt = u + H * f((u + v) / 2)
        inc = torch.linalg.vector_norm((nxt - v).detach(), dim=-1)
        margin = torch.where(active, torch.minimum(margin, (inc - tol).abs()), margin)
        counts += active.long()
        v = torch.where(active[:, None], nxt, v)
        active = active & (inc >= tol)
        if not bool(active.any()):
            break
    torch.testing.assert_close(v.detach() @ C.T, deployed, atol=1e-13, rtol=1e-13)
    if bool((margin == 0).any()):
        raise RuntimeError("An increment equals the threshold. Check the branch manually.")
    z = (u + v) / 2
    fz = f(z)
    r = v - u - H * fz
    P, R, G = jac(v, u), jac(r, u), jac(fz, z)
    eye = torch.eye(J.shape[0], dtype=DTYPE)
    Z = (eye + P) / 2
    K = Z.mT @ J @ R
    form324 = C.T @ (K - K.mT) @ C
    A, B = eye - (H / 2) * G, eye + (H / 2) * G
    Ainv = torch.linalg.solve(A, eye.expand_as(A))
    S = Ainv.mT @ J @ Ainv
    form319 = C.T @ (B.mT @ S @ R + R.mT @ S @ B + R.mT @ S @ R) @ C
    rnorm = op(R)
    point_bound = op(C).square() * op(Ainv).square() * (2 * op(B) + rnorm) * rnorm
    rho = torch.linalg.vector_norm(r.detach(), dim=-1) / (
        1 + torch.linalg.vector_norm(u.detach(), dim=-1)
        + torch.linalg.vector_norm(v.detach(), dim=-1))
    values = dict(
        rho_F=rho, epsilon_fb=fb, R_norm=rnorm, dOmega_324=op(form324), dOmega_319=op(form319),
        dOmega_direct=op(direct), gap_324_direct=op(form324 - direct),
        gap_319_direct=op(form319 - direct), gap_319_324=op(form319 - form324),
        pointwise_bound_319=point_bound,
    )
    if pairs:
        values["epsilon_omega_fd"] = fd
    if not all(bool(torch.isfinite(a).all()) for a in values.values()):
        raise RuntimeError("Nonfinite diagnostic encountered.")
    if bool((op(form324) > point_bound + 1e-12).any()):
        raise RuntimeError("Pointwise upper bound check failed.")
    if max(float(values[k].max()) for k in ("gap_324_direct", "gap_319_direct")) > 1e-10:
        raise RuntimeError("Full-step matrix identities disagree with direct differentiation.")
    return counts, active, margin, values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--out", type=Path, default=Path("M1_audit.csv"))
    parser.add_argument("--states-out", type=Path)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--compare-counts", action="store_true")
    parser.add_argument("--fd-pairs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.samples <= 0 or args.seed < 0 or args.fd_pairs < 0:
        parser.error("Use --samples > 0, --fd-pairs >= 0 and --seed >= 0.")
    if args.states_out and args.states_out.resolve() == args.out.resolve():
        parser.error("Use distinct summary and state output paths.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.set_default_dtype(DTYPE)
    src = args.repo.resolve() / "src"
    if not (src / "model.py").is_file():
        parser.error(f"Missing {src / 'model.py'}. Check --repo.")
    sys.path.insert(0, str(src))
    from model import GSCD_Integrator, make_J
    root = args.artifacts or args.repo
    summaries, raw = [], []
    settings = SETTINGS
    if args.compare_counts:
        settings += (("total_5", 4, 1e-6), ("total_12", 11, 1e-10))
    for system in SYSTEMS:
        weights = root / "checkpoints" / system / "gscd" / "multiseed" / f"seed_{args.seed}" / "best.pt"
        payload = load(weights)
        config = payload["args"]
        if config["model"] != "gscd" or not config["non_separable"] or config["system"] != system:
            raise ValueError(f"Unexpected checkpoint configuration at {weights}.")
        testfile = root / "data" / system / "test.pt"
        test = load(testfile)
        flat = test.reshape(-1, test.shape[-1]).to(dtype=DTYPE)
        idx = torch.linspace(0, len(flat) - 1, min(len(flat), args.samples), dtype=DTYPE).round().long()
        states = flat.index_select(0, idx)
        model = GSCD_Integrator(dim=states.shape[1], hidden=config["hidden"], sparsity=config["sparsity"],
                                separable=False, dtype=DTYPE, linear_variant="spd_cayley")
        model.load_state_dict(payload["model_state"])
        model.requires_grad_(False)
        J = make_J(model.n_dof, dtype=DTYPE)
        for label, cap, tol in settings:
            counts, active, margin, values = audit(model, states, J, cap, tol, args.fd_pairs)
            meta = dict(system=system, setting=label, seed=args.seed, h=H, cap_corrections=cap,
                        cap_picard_total=cap + 1, tol=tol, fd_pairs=args.fd_pairs)
            s = dict(**meta, samples=len(states), cap_hits=int((counts == cap).sum()),
                     tol_unmet=int(active.sum()), corrections_min=int(counts.min()),
                     corrections_max=int(counts.max()), min_threshold_margin=float(margin.min()),
                     rollout_mse_4ic_200steps=short_rollout_mse(model, test))
            for key, data in values.items():
                s[f"max_{key}"] = float(data.max())
                if key in ("rho_F", "R_norm", "dOmega_324", "pointwise_bound_319"):
                    s[f"p95_{key}"] = float(torch.quantile(data, 0.95))
                    s[f"median_{key}"] = float(torch.quantile(data, 0.5))
            s.update(torch_version=torch.__version__, checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                     test_sha256=hashlib.sha256(testfile.read_bytes()).hexdigest())
            summaries.append(s)
            if args.states_out:
                for i, flat_idx in enumerate(idx.tolist()):
                    raw.append(dict(**meta, flat_idx=flat_idx, corrections=int(counts[i]),
                                    tol_unmet=int(active[i]), threshold_margin=float(margin[i]),
                                    **{k: float(v[i]) for k, v in values.items()}))
            print(f"{system} {label}: cap {s['cap_hits']}/{len(idx)}, "
                  f"max rho_F {s['max_rho_F']:.6e}, max dOmega {s['max_dOmega_324']:.6e}, "
                  f"max identity gaps {s['max_gap_324_direct']:.3e}, {s['max_gap_319_direct']:.3e}")
    write_csv(args.out, summaries)
    if args.states_out:
        write_csv(args.states_out, raw)


if __name__ == "__main__":
    main()
