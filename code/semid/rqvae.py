"""残差量化 VAE（RQ-VAE），用于把商品向量量化成多层离散码。

做法与已验证的实现一致：
- 编码器/解码器 MLP，残差量化 L 层，每层一个 K×d 码本；
- kmeans 初始化码本（比随机初始化收敛快、码本利用更均匀）；
- 定期重播死码，防止码本坍缩；
- 量化后对冲突商品做 Sinkhorn 消冲突（LC-Rec / MiniOneRec 的做法）。

注意设备兼容：不使用 torch.cdist、torch.bincount（部分后端缺失），
距离用展开式计算，计数用 index_add_。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(dims):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def dist2(x: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
    """平方欧氏距离 (n,d) × (k,d) -> (n,k)。"""
    return x.pow(2).sum(1, keepdim=True) - 2 * x @ cb.t() + cb.pow(2).sum(1)[None]


@torch.no_grad()
def kmeans(x: torch.Tensor, k: int, iters: int = 100, n_init: int = 3, seed: int = 0, tol: float = 1e-6):
    n = x.shape[0]
    g = torch.Generator().manual_seed(seed)
    best = None
    for _ in range(n_init):
        c = x[torch.randperm(n, generator=g)[:k].to(x.device)].clone()
        for _ in range(iters):
            a = dist2(x, c).argmin(1)
            cnt = torch.zeros(k, device=x.device).index_add_(0, a, torch.ones(n, device=x.device))
            new = torch.zeros_like(c).index_add_(0, a, x) / cnt.clamp(min=1).unsqueeze(1)
            empty = cnt == 0
            if bool(empty.any()):
                r = torch.randint(0, n, (int(empty.sum()),), generator=g).to(x.device)
                new[empty] = x[r]
            shift = (new - c).pow(2).sum().item()
            c = new
            if shift < tol:
                break
        a = dist2(x, c).argmin(1)
        inertia = (x - c[a]).pow(2).sum().item()
        if best is None or inertia < best[0]:
            best = (inertia, c)
    return best[1]


@torch.no_grad()
def sinkhorn_assign(d: torch.Tensor, eps: float = 0.003, iters: int = 50) -> torch.Tensor:
    """把 B 个向量均衡地分到 K 个码上（log 域 Sinkhorn）。d: (B,K) 平方距离。"""
    mx, mn = d.max(), d.min()
    mid = (mx + mn) / 2
    amp = mx - mid + 1e-5
    logq = (-(d - mid) / amp / eps).t().contiguous()
    for _ in range(iters):
        logq = logq - torch.logsumexp(logq, dim=1, keepdim=True)
        logq = logq - torch.logsumexp(logq, dim=0, keepdim=True)
    return logq.argmax(0)


class RQVAE(nn.Module):
    def __init__(self, in_dim: int, hidden=(512, 256, 128, 64), e_dim: int = 32,
                 K: int = 256, L: int = 3, beta: float = 0.25):
        super().__init__()
        self.K, self.L, self.beta = K, L, beta
        self.encoder = mlp([in_dim, *hidden, e_dim])
        self.decoder = mlp([e_dim, *hidden[::-1], in_dim])
        self.codebook = nn.Parameter(torch.randn(L, K, e_dim) * 0.1)

    def quantize(self, z):
        res, q_sum, qloss = z, 0, 0
        codes, res_in = [], []
        for l in range(self.L):
            cb = self.codebook[l]
            res_in.append(res.detach())
            idx = dist2(res, cb).argmin(1)
            q = cb[idx]
            # 码本损失 + 承诺损失（VQ-VAE 标准写法）
            qloss = qloss + F.mse_loss(q, res.detach()) + self.beta * F.mse_loss(res, q.detach())
            q_sum = q_sum + q
            res = res - q.detach()
            codes.append(idx)
        return z + (q_sum - z).detach(), qloss, torch.stack(codes, 1), res_in

    def forward(self, x):
        q, qloss, codes, res_in = self.quantize(self.encoder(x))
        return self.decoder(q), qloss, codes, res_in

    @torch.no_grad()
    def init_kmeans(self, x):
        res = self.encoder(x)
        for l in range(self.L):
            c = kmeans(res, self.K, iters=100)
            self.codebook.data[l] = c
            res = res - c[dist2(res, c).argmin(1)]


@torch.no_grad()
def reinit_dead(model, x, gen):
    """把没被用到的码重播成当前的随机残差。"""
    _, _, codes, res_in = model(x)
    n_dead = []
    for l in range(model.L):
        cnt = torch.zeros(model.K, device=x.device).index_add_(
            0, codes[:, l], torch.ones(len(x), device=x.device))
        dead = (cnt == 0).nonzero().flatten()
        if len(dead):
            r = torch.randint(0, len(x), (len(dead),), generator=gen).to(x.device)
            model.codebook.data[l, dead] = res_in[l][r]
        n_dead.append(int(len(dead)))
    return n_dead


@torch.no_grad()
def evaluate(model, x):
    model.eval()
    xr, qloss, codes, _ = model(x)
    n = len(x)
    uniq = len({tuple(r) for r in codes.tolist()})
    return {"recon": float(F.mse_loss(xr, x)),
            "qloss": float(qloss),
            "collision": (n - uniq) / n,
            "usage": [int(torch.unique(codes[:, l]).numel()) for l in range(model.L)]}, codes


@torch.no_grad()
def resolve_collisions(model, x, codes, rounds: int = 20):
    """同前缀的冲突组内，用 Sinkhorn 重新分配最后一层码。"""
    codes = codes.clone()
    z = model.encoder(x)
    L = model.L
    for rd in range(rounds):
        groups = {}
        for i, c in enumerate(codes.tolist()):
            groups.setdefault(tuple(c), []).append(i)
        groups = [g for g in groups.values() if len(g) > 1]
        if not groups:
            break
        for g in groups:
            idx = torch.tensor(g, device=x.device)
            res = z[idx].clone()
            for l in range(L - 1):
                res = res - model.codebook[l][codes[idx[0], l]]
            codes[idx, L - 1] = sinkhorn_assign(dist2(res, model.codebook[L - 1]))
    return codes


def train_rqvae(x: np.ndarray, out_dir: str, K: int = 256, L: int = 3, e_dim: int = 32,
                hidden=(512, 256, 128, 64), beta: float = 0.25, quant_weight: float = 1.0,
                lr: float = 1e-3, epochs: int = 3000, batch_size: int = 2048,
                warmup_epochs: int = 50, dead_reinit_every: int = 100, eval_every: int = 50,
                seed: int = 2024, device: str = "auto", log=print,
                export_from: str = "best_collision"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(dev)
    N, D = X.shape
    if K > N:
        log({"event": "warn", "msg": f"K={K} 大于商品数 {N}，本次按 K={N} 运行（仅冒烟会出现）"})
        K = N
    model = RQVAE(D, hidden, e_dim, K, L, beta).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    model.init_kmeans(X)
    log({"event": "init", "n": N, "dim": D, "K": K, "L": L, "device": str(dev)})

    best = {"recon": (1e9, None), "collision": ((2.0, 1e9), None)}
    ckpt = {"recon": None, "collision": None}
    for ep in range(1, epochs + 1):
        model.train()
        cur_lr = lr * min(1.0, ep / max(1, warmup_epochs))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        perm = torch.randperm(N, generator=gen).to(dev)
        for s in range(0, N, batch_size):
            xb = X[perm[s:s + batch_size]]
            if len(xb) < 2:
                continue
            xr, qloss, _, _ = model(xb)
            loss = F.mse_loss(xr, xb) + quant_weight * qloss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if dead_reinit_every and ep % dead_reinit_every == 0 and ep <= 0.8 * epochs:
            n_dead = reinit_dead(model, X, gen)
            if sum(n_dead):
                log({"event": "reseed", "epoch": ep, "dead": n_dead})
        if ep % eval_every == 0 or ep == epochs:
            m, _ = evaluate(model, X)
            m.update(epoch=ep, lr=cur_lr)
            log({"event": "eval", **m})
            if m["recon"] < best["recon"][0]:
                best["recon"] = (m["recon"], ep)
                ckpt["recon"] = {k: v.clone() for k, v in model.state_dict().items()}
            key = (m["collision"], m["recon"])
            if key < best["collision"][0]:
                best["collision"] = (key, ep)
                ckpt["collision"] = {k: v.clone() for k, v in model.state_dict().items()}
    log({"event": "train_done", "best_recon": best["recon"][0], "best_recon_epoch": best["recon"][1],
         "best_collision": best["collision"][0][0], "best_collision_epoch": best["collision"][1]})

    # 导出：默认用冲突最少的检查点；best_recon 重建更好但冲突更多（冲突由后缀与 Sinkhorn 兜底）
    pick = ckpt["collision"] if export_from == "best_collision" else ckpt["recon"]
    model.load_state_dict(pick or ckpt["collision"] or ckpt["recon"] or model.state_dict())
    m, codes = evaluate(model, X)
    codes = resolve_collisions(model, X, codes)
    uniq = len({tuple(r) for r in codes.tolist()})
    with torch.no_grad():
        quantized = sum(model.codebook[l][codes[:, l]] for l in range(model.L))
        exported_recon = float(F.mse_loss(model.decoder(quantized), X))
    metrics = {"n_items": N, "exported": m, "collision_after_resolve": (N - uniq) / N,
               "exported_recon_mse": exported_recon}
    log({"event": "export", **metrics})
    return model, codes.cpu().numpy().astype(np.int32), metrics, ckpt
