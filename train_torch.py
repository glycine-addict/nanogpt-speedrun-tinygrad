#!/usr/bin/env python3
"""Torch baseline with same algorithmic tricks as tinygrad version. Single GPU, no custom kernels."""
import os, sys, time, math, glob, argparse
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass

# ======================== config ========================

@dataclass
class Config:
    n_layers: int = 11
    d_model: int = 768
    n_heads: int = 12
    d_head: int = 64
    vocab_size: int = 50304
    rope_base: float = 1024.0
    skip_attn_layer: int = 6
    skip_source_layer: int = 3

    n_train_iters: int = 1675
    n_warmup_iters: int = 0
    f_warmdown_iters: float = 0.4
    split_embed_frac: float = 0.67
    val_loss_every: int = 125
    val_tokens: int = 10485760
    seed: int = 42

    batch_size: int = 32
    seq_len: int = 1024

    # same LR as tinygrad version (reduced for small batch)
    muon_lr: float = 0.01
    adam_embed_lr: float = 0.15
    adam_head_lr: float = 0.002
    adam_nonmat_lr: float = 0.01
    adam_eps: float = 1e-10
    muon_warmup_steps: int = 500
    muon_momentum_init: float = 0.85
    muon_momentum_final: float = 0.95

    train_bin: str = "fineweb10B/fineweb_train_*.bin"
    val_bin: str = "fineweb10B/fineweb_val_*.bin"

    @property
    def n_warmdown_iters(self): return int(self.n_train_iters * self.f_warmdown_iters)

# ======================== utils ========================

def get_lr_mult(step, config):
    if config.n_warmup_iters > 0 and step < config.n_warmup_iters:
        return (step + 1) / config.n_warmup_iters
    wd_start = config.n_train_iters - config.n_warmdown_iters
    if step < wd_start: return 1.0
    return (config.n_train_iters - step) / config.n_warmdown_iters * 0.9 + 0.1

def rms_norm(x):
    return F.rms_norm(x, (x.size(-1),))

def load_tokens(pattern):
    files = sorted(glob.glob(pattern))
    assert files, f"no files for {pattern}"
    shards = []
    for f in files:
        with open(f, "rb") as fh:
            header = np.frombuffer(fh.read(256*4), dtype=np.int32)
            assert header[0] == 20240520
            tokens = np.frombuffer(fh.read(), dtype=np.uint16)
            shards.append(tokens)
    return np.concatenate(shards)

# ======================== model ========================

def precompute_rope(config, device):
    dim = config.d_head
    inv_freq = 1.0 / (config.rope_base ** (torch.arange(0, dim//4, device=device).float() / (dim//4)))
    inv_freq = torch.cat([inv_freq, torch.zeros(dim//4, device=device)])
    t = torch.arange(config.seq_len, device=device).float()
    freqs = t.unsqueeze(1) * inv_freq.unsqueeze(0)
    return freqs.cos().unsqueeze(1).bfloat16(), freqs.sin().unsqueeze(1).bfloat16()

def apply_rope(x, cos, sin):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1).to(x.dtype)

class Attention(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        bound = (0.5 * config.d_model ** -0.5) * (3**0.5)
        self.c_qkv = torch.nn.Parameter(torch.empty(config.d_model, 3*config.d_model).uniform_(-bound, bound).bfloat16())
        self.c_proj = torch.nn.Parameter(torch.zeros(config.d_model, config.d_model, dtype=torch.bfloat16))
        self.n_heads, self.d_head = config.n_heads, config.d_head
        self.scale = 0.1

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        qkv = (x @ self.c_qkv).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:,:,0], qkv[:,:,1], qkv[:,:,2]
        q = apply_rope(rms_norm(q), cos[:T], sin[:T])
        k = apply_rope(rms_norm(k), cos[:T], sin[:T])
        q, k, v = [t.transpose(1,2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        return (y.transpose(1,2).reshape(B, T, C)) @ self.c_proj

class MLP(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        bound = (0.5 * config.d_model ** -0.5) * (3**0.5)
        self.c_fc = torch.nn.Parameter(torch.empty(config.d_model, 4*config.d_model).uniform_(-bound, bound).bfloat16())
        self.c_proj = torch.nn.Parameter(torch.zeros(4*config.d_model, config.d_model, dtype=torch.bfloat16))

    def forward(self, x):
        return (x @ self.c_fc).relu().square() @ self.c_proj

class Block(torch.nn.Module):
    def __init__(self, config, has_attn=True):
        super().__init__()
        self.attn = Attention(config) if has_attn else None
        self.mlp = MLP(config)
        if has_attn:
            self.resid_lambda_attn = torch.nn.Parameter(torch.tensor([1.1**0.5], dtype=torch.bfloat16))
            self.post_lambda_attn = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16))
        self.resid_lambda_mlp = torch.nn.Parameter(torch.tensor([1.1**0.5], dtype=torch.bfloat16))
        self.post_lambda_mlp = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16))
        self.x0_lambda = torch.nn.Parameter(torch.tensor([0.0], dtype=torch.bfloat16))

    def forward(self, x, x0, cos, sin, skip_in=None):
        x0_inject = x0 * self.x0_lambda
        if self.attn is not None:
            attn_out = self.attn(rms_norm(x), cos, sin)
            x = self.resid_lambda_attn * x + self.post_lambda_attn * attn_out + x0_inject
        elif skip_in is not None:
            x = x + skip_in + x0_inject
        x = self.resid_lambda_mlp * x + self.post_lambda_mlp * self.mlp(rms_norm(x))
        return x

class GPT(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.lm_head = torch.nn.Parameter(torch.randn(config.d_model, config.vocab_size, dtype=torch.bfloat16) * 0.005)
        self.embed = torch.nn.Embedding(config.vocab_size, config.d_model)
        with torch.no_grad(): self.embed.weight.copy_(self.lm_head.T)
        self.smear_gate_w = torch.nn.Parameter(torch.zeros(1, config.d_model, dtype=torch.bfloat16))
        self.smear_lambda = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.skip_gate_w = torch.nn.Parameter(torch.zeros(1, config.d_model, dtype=torch.bfloat16))
        self.skip_lambda = torch.nn.Parameter(torch.tensor([-1.5], dtype=torch.bfloat16))
        self.backout_lambda = torch.nn.Parameter(torch.tensor([0.5], dtype=torch.bfloat16))
        self.h = torch.nn.ModuleList([Block(config, has_attn=(i != config.skip_attn_layer)) for i in range(config.n_layers)])
        n_dec = config.n_layers - config.n_layers // 2
        self.skip_weights = torch.nn.Parameter(torch.ones(n_dec, dtype=torch.bfloat16))

    def forward(self, idx, cos, sin):
        B, T = idx.shape
        config = self.config
        x = self.embed(idx).bfloat16()
        smear = self.smear_lambda * (x[:, :-1] * self.smear_gate_w).sigmoid()
        x = torch.cat([x[:, :1], x[:, 1:] + smear * x[:, :-1]], dim=1)
        x = x0 = rms_norm(x)
        skip_gate = (self.skip_lambda.sigmoid() * 2) * (x0 @ self.skip_gate_w.T).sigmoid()
        n_enc = config.n_layers // 2
        skip_connection, x_backout = None, None
        for i in range(n_enc):
            skip_in = skip_gate * skip_connection if (i == config.skip_attn_layer and skip_connection is not None) else None
            x = self.h[i](x, x0, cos, sin, skip_in=skip_in)
            if i == config.skip_source_layer: skip_connection = x
        for j in range(n_enc, config.n_layers):
            i_dec = j - n_enc
            x = x + self.skip_weights[i_dec] * skip_connection
            skip_in = skip_gate * skip_connection if (j == config.skip_attn_layer and skip_connection is not None) else None
            x = self.h[j](x, x0, cos, sin, skip_in=skip_in)
            if j == config.skip_source_layer + n_enc: x_backout = x
        if x_backout is not None: x = x - self.backout_lambda * x_backout
        x = rms_norm(x)
        logits = x @ self.lm_head
        logits = 23.0 * ((logits + 5.0) / 7.5).sigmoid()
        return logits.float()

# ======================== Muon optimizer ========================

POLAR_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

@torch.no_grad()
def polar_express(G):
    is_tall = G.shape[-2] > G.shape[-1]
    X = G.T if is_tall else G
    X = X.bfloat16()
    X = X / (X.norm() * 1.02 + 1e-6)
    for a, b, c in POLAR_COEFFS:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if is_tall else X

class SpeedrunMuon:
    def __init__(self, params, lr, warmup_steps=500, mu_init=0.85, mu_final=0.95, beta2=0.7, wd=0.01):
        self.params = list(params)
        self.lr = lr
        self.warmup_steps, self.mu_init, self.mu_final = warmup_steps, mu_init, mu_final
        self.beta2, self.wd = beta2, wd
        self.step_count = 0
        self.m = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.v2 = []
        for p in self.params:
            s = (p.shape[0], p.numel()//p.shape[0])
            self.v2.append(torch.zeros(s[0], 1, device=p.device) if s[0]>=s[1] else torch.zeros(1, s[1], device=p.device))

    def step(self, lr_mult=1.0):
        frac = min(self.step_count / self.warmup_steps, 1.0)
        mu = self.mu_init + frac * (self.mu_final - self.mu_init)
        self.step_count += 1
        lr = self.lr * lr_mult
        for i, p in enumerate(self.params):
            if p.grad is None: continue
            g = p.grad.float()
            self.m[i].lerp_(g, 1 - mu)
            g_nest = g + mu * (self.m[i] - g)
            v = polar_express(g_nest.reshape(g.shape[0], -1)).reshape(g.shape)
            # variance reduction
            v_flat = v.reshape(v.shape[0], -1)
            rd = -1 if v_flat.shape[0] >= v_flat.shape[1] else -2
            vm = v_flat.square().mean(dim=rd, keepdim=True)
            rs = v_flat.shape[rd]
            vn = (vm.sum() * rs).sqrt()
            self.v2[i].lerp_(vm.float(), 1 - self.beta2)
            ss = self.v2[i].clamp_min(1e-10).rsqrt()
            ssq = (vm * rs) * ss.square()
            vn_new = ssq.sum().sqrt().clamp_min(1e-10)
            v = v_flat * (ss * (vn / vn_new)).to(v_flat.dtype)
            v = v.reshape(g.shape)
            scale = math.sqrt(max(1.0, g.shape[0] / (g.numel()//g.shape[0])))
            update = lr * scale * v
            if self.wd > 0:
                mask = (update * p.data) > 0
                update = update + mask * p.data * (self.wd * lr)
            p.data -= update.to(p.dtype)

class CautiousAdamW:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.params = list(params)
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
        self.step_count = 0
        self.m = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.v = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]

    def step(self, lr_mult=1.0):
        self.step_count += 1
        t = self.step_count
        lr = self.lr * lr_mult
        for i, p in enumerate(self.params):
            if p.grad is None: continue
            g = p.grad.float()
            self.m[i] = self.b1 * self.m[i] + (1-self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1-self.b2) * g*g
            mh = self.m[i] / (1 - self.b1**t)
            vh = self.v[i] / (1 - self.b2**t)
            update = lr * mh / (vh.sqrt() + self.eps)
            if self.wd > 0:
                mask = (update * p.data) > 0
                update = update + mask * p.data * (self.wd * lr)
            p.data -= update.to(p.dtype)

    def zero_grad(self):
        for p in self.params: p.grad = None

# ======================== training ========================

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=None)
    cli = parser.parse_args()

    config = Config()
    if cli.steps: config.n_train_iters = cli.steps

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed)
    print(f"torch baseline | device={device}")

    model = GPT(config).to(device)
    cos, sin = precompute_rope(config, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.1f}M")

    # param groups
    embed_p, head_p, muon_p, nonmat_p = [], [], [], []
    for name, p in model.named_parameters():
        if 'embed' in name: embed_p.append(p)
        elif 'lm_head' in name: head_p.append(p)
        elif p.ndim == 2 and min(p.shape) > 1 and 'h.' in name: muon_p.append(p)
        else: nonmat_p.append(p)

    opt_embed = CautiousAdamW(embed_p, lr=config.adam_embed_lr, b1=0.9, b2=0.95, eps=config.adam_eps)
    opt_head = CautiousAdamW(head_p, lr=config.adam_head_lr, b1=0.9, b2=0.95, eps=config.adam_eps)
    opt_muon = SpeedrunMuon(muon_p, lr=config.muon_lr, warmup_steps=config.muon_warmup_steps)
    opt_nonmat = CautiousAdamW(nonmat_p, lr=config.adam_nonmat_lr, b1=0.9, b2=0.95, eps=config.adam_eps)
    optimizers = [opt_embed, opt_head, opt_muon, opt_nonmat]

    # data
    print("loading data...")
    train_tokens = load_tokens(config.train_bin)
    val_tokens = load_tokens(config.val_bin)
    print(f"  {len(train_tokens)/1e9:.2f}B train, {len(val_tokens)/1e6:.1f}M val tokens")

    cursor = 0
    def get_batch(split="train"):
        nonlocal cursor
        tokens = train_tokens if split == "train" else val_tokens
        B, T = config.batch_size, config.seq_len
        if split == "train":
            if cursor + B*T+1 > len(tokens): cursor = 0
            buf = tokens[cursor:cursor+B*T+1].astype(np.int32)
            cursor += B*T
        else:
            pos = np.random.randint(0, len(tokens) - B*T - 1)
            buf = tokens[pos:pos+B*T+1].astype(np.int32)
        x = torch.tensor(buf[:-1].reshape(B, T), device=device)
        y = torch.tensor(buf[1:].reshape(B, T), device=device, dtype=torch.long)
        return x, y

    # compile
    print("compiling with torch.compile...")
    @torch.compile
    def train_step(x, y):
        logits = model(x, cos, sin)
        return F.cross_entropy(logits.view(-1, config.vocab_size), y.view(-1))

    @torch.compile
    def eval_step(x, y):
        with torch.no_grad():
            logits = model(x, cos, sin)
            return F.cross_entropy(logits.view(-1, config.vocab_size), y.view(-1))

    print(f"\nstarting training for {config.n_train_iters} steps...")
    t_start = time.time()

    for step in range(config.n_train_iters):
        t0 = time.time()
        lr_mult = get_lr_mult(step, config)

        x, y = get_batch("train")
        loss = train_step(x, y)
        loss.backward()

        for opt in optimizers:
            opt.step(lr_mult)
        for opt in optimizers:
            if hasattr(opt, 'zero_grad'): opt.zero_grad()
        model.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        t1 = time.time()

        if step % 10 == 0 or step == config.n_train_iters - 1:
            print(f"step {step:4d} | loss {loss.item():.4f} | lr {lr_mult:.3f} | "
                  f"{config.batch_size * config.seq_len / (t1-t0):.0f} tok/s | {(t1-t0)*1000:.0f}ms")

        if step > 0 and step % config.val_loss_every == 0:
            val_losses = []
            for _ in range(20):
                vx, vy = get_batch("val")
                val_losses.append(eval_step(vx, vy).item())
            val_loss = sum(val_losses) / len(val_losses)
            print(f"  >>> val_loss {val_loss:.4f} at step {step} ({time.time()-t_start:.0f}s elapsed)")

    # final val
    val_losses = []
    for _ in range(50):
        vx, vy = get_batch("val")
        val_losses.append(eval_step(vx, vy).item())
    print(f"final val_loss: {sum(val_losses)/len(val_losses):.4f} | total time: {time.time()-t_start:.1f}s")

if __name__ == "__main__":
    train()
