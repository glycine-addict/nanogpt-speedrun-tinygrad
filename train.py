#!/usr/bin/env python3
"""nanogpt speedrun on tinygrad — port of modded-nanogpt with SOTA algorithmic tricks."""
import os, sys, time, math
import numpy as np
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tinygrad'))

from tinygrad import Tensor, nn, TinyJit, Device, dtypes
from tinygrad.helpers import partition  # noqa: F401
from tinygrad.nn.optim import Optimizer, OptimizerGroup

# ======================== config ========================

@dataclass
class Config:
    # arch
    n_layers: int = 11       # 11 layers (first MLP layer dropped, following torch speedrun)
    d_model: int = 768
    n_heads: int = 12        # 12 heads x 64 head_dim = 768
    d_head: int = 64
    vocab_size: int = 50304
    rope_base: float = 1024.0
    skip_attn_layer: int = 6           # skip attention on this layer, use skip connection instead
    skip_source_layer: int = 3         # layer to save skip connection from
    bigram_vocab_size: int = 16384     # hash embedding table size (small for single GPU)
    use_bigram: bool = False           # disable bigram for single GPU (saves memory)
    use_value_embeds: bool = False     # disable value embeds for single GPU (saves ~39M params)

    # training
    n_train_iters: int = 1675
    n_warmup_iters: int = 0
    f_warmdown_iters: float = 0.4
    split_embed_frac: float = 0.67     # untie embed/lm_head at this fraction of training
    val_loss_every: int = 125
    val_tokens: int = 10485760
    seed: int = 42

    # batching
    batch_size: int = 32          # single batch, no grad accumulation
    micro_batch_size: int = 32
    min_sequence_length: int = 1024
    max_sequence_length: int = 1024   # fixed seq_len for now (no warmup, avoids JIT recompile)
    sequence_warmup_intervals: int = 1024

    # adam for embeddings
    adam_embed_lr: float = 0.15    # reduced for small batch
    adam_embed_b1: float = 0.9
    adam_embed_b2: float = 0.95

    # adam for lm head
    adam_head_lr: float = 0.002    # reduced for small batch
    adam_head_b1: float = 0.9
    adam_head_b2: float = 0.95

    # muon for 2D matrices
    muon_lr: float = 0.01     # reduced for small batch (original 0.04 for batch 512)
    muon_warmup_steps: int = 500
    muon_momentum_init: float = 0.85
    muon_momentum_final: float = 0.95
    muon_ns_steps: int = 5
    muon_beta2: float = 0.7           # second moment for NorMuon variance reduction
    muon_wd: float = 0.01             # cautious weight decay

    # adam for non-matrix params
    adam_nonmat_lr: float = 0.01   # reduced for small batch
    adam_nonmat_b1: float = 0.9
    adam_nonmat_b2: float = 0.95
    adam_nonmat_wd: float = 0.01       # cautious weight decay

    adam_eps: float = 1e-10

    # data paths
    train_bin: str = "fineweb10B/fineweb_train_*.bin"
    val_bin: str = "fineweb10B/fineweb_val_*.bin"

    @property
    def n_warmdown_iters(self): return int(self.n_train_iters * self.f_warmdown_iters)
    @property
    def split_embed_step(self): return int(self.n_train_iters * self.split_embed_frac)

# ======================== lr schedule ========================

def get_lr_mult(step: int, config: Config) -> float:
    if config.n_warmup_iters > 0 and step < config.n_warmup_iters:
        return (step + 1) / config.n_warmup_iters
    warmdown_start = config.n_train_iters - config.n_warmdown_iters
    if step < warmdown_start:
        return 1.0
    return (config.n_train_iters - step) / config.n_warmdown_iters * 0.9 + 0.1

# ======================== shape schedule ========================

def get_shape_for_step(step: int, config: Config):
    available = list(range(config.min_sequence_length, config.max_sequence_length + 1, config.sequence_warmup_intervals))
    if config.max_sequence_length not in available:
        available.append(config.max_sequence_length)
    idx = min(int((step / config.n_train_iters) * len(available)), len(available) - 1)
    seq_len = available[idx]
    total_tokens = config.batch_size * config.min_sequence_length
    B = max((total_tokens // seq_len // config.micro_batch_size) * config.micro_batch_size, config.micro_batch_size)
    return seq_len, B, B // config.micro_batch_size

# ======================== model ========================

# Use float16 on CPU (bf16 not supported), bf16 on GPU
BF16 = dtypes.float16 if Device.DEFAULT == "CPU" else dtypes.bfloat16
EPS = 0.0078125   # bfloat16 machine epsilon

def rms_norm(x: Tensor) -> Tensor:
    return x * (x.float().square().mean(-1, keepdim=True) + EPS).rsqrt().cast(x.dtype)

def precompute_rope(config: Config):
    dim = config.d_head
    inv_freq = 1.0 / (config.rope_base ** (Tensor.arange(0, dim // 4).float() / (dim // 4)))
    inv_freq = inv_freq.cat(Tensor.zeros(dim // 4))   # half-truncate RoPE
    t = Tensor.arange(config.max_sequence_length).float()
    freqs = t.unsqueeze(1) * inv_freq.unsqueeze(0)
    cos = freqs.cos().reshape(config.max_sequence_length, 1, dim // 2).cast(BF16).contiguous().realize()
    sin = freqs.sin().reshape(config.max_sequence_length, 1, dim // 2).cast(BF16).contiguous().realize()
    return cos, sin

def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return (x1 * cos - x2 * sin).cat(x1 * sin + x2 * cos, dim=-1).cast(x.dtype)

def bigram_hash(x_np: np.ndarray) -> np.ndarray:
    """Compute bigram hash indices on CPU. x_np: (micro_bs, seq_len) int32."""
    out = x_np.copy()
    out[:, 0] = 0  # position 0 maps to reserved index
    out[:, 1:] = (36313 * x_np[:, 1:]) ^ (27191 * x_np[:, :-1])
    out[:, 1:] = np.abs(out[:, 1:]) % 16383  # bigram_vocab_size - 1
    return out.astype(np.int32)

class Attention:
    def __init__(self, config: Config):
        bound = (0.5 * config.d_model ** -0.5) * (3 ** 0.5)
        self.c_qkv = Tensor.uniform(config.d_model, 3 * config.d_model, low=-bound, high=bound).cast(BF16)
        self.c_proj = Tensor.zeros(config.d_model, config.d_model).cast(BF16)
        self.n_heads = config.n_heads
        self.d_head = config.d_head
        self.attn_scale = 0.1   # scalar, not learned (following torch speedrun's Yarn init)

    def __call__(self, x: Tensor, ve: Tensor | None, cos: Tensor, sin: Tensor) -> Tensor:
        B, T, C = x.shape
        qkv = x.linear(self.c_qkv).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        # value embedding injection (gated)
        if ve is not None:
            v = v + ve.reshape(v.shape)

        # qk norm + rope
        q = apply_rotary_emb(rms_norm(q), cos, sin)
        k = apply_rotary_emb(rms_norm(k), cos, sin)

        # attention with fixed scale
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v_t = v.transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * self.attn_scale
        mask = Tensor.ones(T, T, dtype=BF16).tril().where(0.0, float("-inf")).reshape(1, 1, T, T)
        att = (att + mask).softmax(-1)
        y = (att @ v_t).transpose(1, 2).reshape(B, T, C)
        return y.linear(self.c_proj)

class MLP:
    def __init__(self, config: Config):
        bound = (0.5 * config.d_model ** -0.5) * (3 ** 0.5)
        self.c_fc = Tensor.uniform(config.d_model, 4 * config.d_model, low=-bound, high=bound).cast(BF16)
        self.c_proj = Tensor.zeros(4 * config.d_model, config.d_model).cast(BF16)

    def __call__(self, x: Tensor) -> Tensor:
        return x.linear(self.c_fc).relu().square().linear(self.c_proj)

class Block:
    def __init__(self, config: Config, has_attn: bool = True):
        self.attn = Attention(config) if has_attn else None
        self.mlp = MLP(config)
        if has_attn:
            self.resid_lambda_attn = Tensor([1.1 ** 0.5]).cast(BF16)
            self.post_lambda_attn = Tensor([1.0]).cast(BF16)
        self.resid_lambda_mlp = Tensor([1.1 ** 0.5]).cast(BF16)
        self.post_lambda_mlp = Tensor([1.0]).cast(BF16)
        self.x0_lambda = Tensor([0.0]).cast(BF16)
        if config.use_bigram:
            self.bigram_lambda = Tensor([0.05]).cast(BF16)

    def __call__(self, x: Tensor, ve: Tensor | None, x0: Tensor, x0_bigram: Tensor,
                 cos: Tensor, sin: Tensor, skip_in: Tensor | None = None) -> Tensor:
        # x0 + bigram injection
        x0_inject = x0 * self.x0_lambda
        if x0_bigram is not None and hasattr(self, 'bigram_lambda'):
            x0_inject = x0_inject + x0_bigram * self.bigram_lambda

        if self.attn is not None:
            attn_out = self.attn(rms_norm(x), ve, cos, sin)
            x = getattr(self, 'resid_lambda_attn', 1.0) * x + getattr(self, 'post_lambda_attn', 1.0) * attn_out + x0_inject
        elif skip_in is not None:
            # skip attention layer — use skip connection instead
            x = x + skip_in + x0_inject

        x = self.resid_lambda_mlp * x + self.post_lambda_mlp * self.mlp(rms_norm(x))
        return x

class GPT:
    def __init__(self, config: Config):
        self.config = config
        # embed and lm_head (initially tied)
        self.lm_head = Tensor.randn(config.d_model, config.vocab_size).cast(BF16) * 0.005
        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        self.wte.weight = self.lm_head.T.contiguous()  # tied at init
        self.embed_tied = True

        # bigram hash embedding (optional)
        self.use_bigram = config.use_bigram
        if config.use_bigram:
            self.bigram_embed = nn.Embedding(config.bigram_vocab_size, config.d_model)
            self.bigram_embed.weight = Tensor.zeros(config.bigram_vocab_size, config.d_model).cast(BF16)

        # smear gate: shift token embedding forward by 1 position
        self.smear_gate_w = Tensor.zeros(1, config.d_model).cast(BF16)
        self.smear_lambda = Tensor([0.0]).cast(BF16)

        # skip gate for skip-attention layer
        self.skip_gate_w = Tensor.zeros(1, config.d_model).cast(BF16)
        self.skip_lambda = Tensor([-1.5]).cast(BF16)  # sigmoid(-1.5) ≈ 0.18

        # backout: subtract contribution of early layers at end
        self.backout_lambda = Tensor([0.5]).cast(BF16)

        # value embedding (optional)
        self.use_value_embeds = config.use_value_embeds
        if config.use_value_embeds:
            self.value_embeds = Tensor.randn(config.vocab_size, config.d_model).cast(BF16) * 0.01

        # transformer blocks
        # layer skip_attn_layer has no attention (uses skip connection)
        self.h = []
        for i in range(config.n_layers):
            has_attn = (i != config.skip_attn_layer)
            self.h.append(Block(config, has_attn=has_attn))

        # U-net skip weights
        n_dec = config.n_layers - config.n_layers // 2
        self.skip_weights = Tensor.ones(n_dec).cast(BF16)

    def untie_embed(self):
        """Untie embed from lm_head — create independent copy."""
        if self.embed_tied:
            self.wte.weight = self.lm_head.T.contiguous()
            self.embed_tied = False

    def __call__(self, idx: Tensor, bigram_idx: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        B, T = idx.shape
        config = self.config

        # token embedding + smear gate (shift forward 1 position)
        x = self.wte(idx).cast(BF16)
        smear = self.smear_lambda * (x[:, :-1] * self.smear_gate_w).sigmoid()
        x = x[:, :1].cat(x[:, 1:] + smear * x[:, :-1], dim=1)
        x = x0 = rms_norm(x)

        # bigram embedding
        x0_bigram = self.bigram_embed(bigram_idx).cast(BF16) if self.use_bigram else None

        # inject bigram into initial residual stream
        if x0_bigram is not None:
            x = x + x0_bigram * self.h[0].bigram_lambda

        # value embedding map: which layers get which VE slot
        # following torch speedrun: layers 1,2 get VE 0,1; last 3 layers get VE 2,3,4
        ve_map = {1: 0, 2: 1, config.n_layers - 3: 2, config.n_layers - 2: 3, config.n_layers - 1: 4}

        # precompute skip gate
        skip_gate = (self.skip_lambda.sigmoid() * 2) * (x0.linear(self.skip_gate_w.T)).sigmoid()

        cos_t, sin_t = cos[:T], sin[:T]
        n_enc = config.n_layers // 2

        # value embedding indexed by input tokens
        ve_single = self.value_embeds[idx] if self.use_value_embeds else None

        skip_connection = None
        x_backout = None

        # encoder half
        for i in range(n_enc):
            ve = ve_single if i in ve_map else None
            skip_in = skip_gate * skip_connection if (i == config.skip_attn_layer and skip_connection is not None) else None
            x = self.h[i](x, ve, x0, x0_bigram, cos_t, sin_t, skip_in=skip_in)
            if i == config.skip_source_layer:
                skip_connection = x

        # decoder half with U-net skip connections
        for j in range(n_enc, config.n_layers):
            i_dec = j - n_enc
            x = x + self.skip_weights[i_dec] * skip_connection  # simplified: reuse last skip
            ve = ve_single if j in ve_map else None
            skip_in = skip_gate * skip_connection if (j == config.skip_attn_layer and skip_connection is not None) else None
            x = self.h[j](x, ve, x0, x0_bigram, cos_t, sin_t, skip_in=skip_in)
            if j == config.skip_source_layer + n_enc:
                x_backout = x

        # backout: subtract early-layer contribution
        if x_backout is not None:
            x = x - self.backout_lambda * x_backout

        x = rms_norm(x)
        logits = x.linear(self.lm_head)
        # asymmetric softcap: 23*sigmoid((logits+5)/7.5)
        logits = 23.0 * ((logits + 5.0) / 7.5).sigmoid()
        return logits.float()

# ======================== Polar Express coefficients ========================
# From torch speedrun: per-iteration (a, b, c) for Newton-Schulz-like orthogonalization
POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

def polar_express(G: Tensor, eps: float = 1e-6) -> Tensor:
    """Polar Express orthogonalization — improved Newton-Schulz with per-iteration coefficients."""
    is_tall = G.shape[-2] > G.shape[-1]
    X = G.T if is_tall else G
    X = X.cast(BF16)
    # normalize spectral norm to at most 1
    X = X / (X.float().square().sum().sqrt() * (1 + 2e-2) + eps).cast(BF16)
    for a, b, c in POLAR_EXPRESS_COEFFS:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if is_tall else X

# ======================== custom muon optimizer ========================

class SpeedrunMuon(Optimizer):
    """NorMuon: Muon with EMA momentum, Polar Express, variance reduction, and cautious weight decay."""
    def __init__(self, params, lr=0.04, warmup_steps=500, momentum_init=0.85, momentum_final=0.95,
                 beta2=0.7, weight_decay=0.01):
        super().__init__(params, lr, fused=False)
        self.warmup_steps = warmup_steps
        self.mu_init, self.mu_final = momentum_init, momentum_final
        self.beta2 = beta2
        self.wd = weight_decay
        self.step_t = Tensor([0], dtype=dtypes.int32, requires_grad=False, device=self.device)
        # EMA momentum buffers
        self.m = [Tensor.zeros(t.shape, dtype=self.param_dtype, device=self.device, requires_grad=False) for t in self.params]
        # Second moment buffers for variance reduction (reduced along one dim)
        self.v2 = []
        for t in self.params:
            shape_2d = (t.shape[0], t.numel() // t.shape[0])
            if shape_2d[0] >= shape_2d[1]:
                v_shape = (shape_2d[0], 1)
            else:
                v_shape = (1, shape_2d[1])
            self.v2.append(Tensor.zeros(*v_shape, dtype=dtypes.float32, device=self.device, requires_grad=False))

    def _step(self, params: list[Tensor], grads: list[Tensor]) -> tuple[list[Tensor], list[Tensor]]:
        step = self.step_t.float()
        frac = (step / self.warmup_steps).minimum(1.0)
        momentum = self.mu_init + frac * (self.mu_final - self.mu_init)
        self.step_t.assign(self.step_t + 1)

        ret = []
        for i, (t, g) in enumerate(zip(params, grads)):
            # EMA momentum
            self.m[i].assign((momentum * self.m[i] + (1.0 - momentum) * g).cast(self.m[i].dtype))
            # Nesterov
            g_nesterov = g + momentum * (self.m[i] - g)

            # Polar Express orthogonalization
            g_flat = g_nesterov.reshape(g_nesterov.shape[0], -1)
            v_chunk = polar_express(g_flat).reshape(g_nesterov.shape)

            # NorMuon variance reduction
            v_flat = v_chunk.reshape(v_chunk.shape[0], -1)
            shape_2d = v_flat.shape
            red_dim = -1 if shape_2d[0] >= shape_2d[1] else -2
            v_mean = v_flat.float().square().mean(axis=red_dim, keepdim=True)
            red_size = shape_2d[red_dim]
            v_norm = (v_mean.sum() * red_size).sqrt()
            self.v2[i].assign((self.beta2 * self.v2[i] + (1.0 - self.beta2) * v_mean).cast(dtypes.float32))
            step_size = self.v2[i].maximum(1e-10).rsqrt()
            scaled_sq = v_mean * red_size * step_size.float().square()
            v_norm_new = scaled_sq.sum().sqrt().maximum(1e-10)
            final_scale = step_size * (v_norm / v_norm_new)
            v_chunk = (v_flat * final_scale.cast(v_flat.dtype)).reshape(v_chunk.shape)

            # sqrt(max(1, rows/cols)) scaling
            cols = g.numel() // g.shape[0]
            scale_factor = math.sqrt(max(1.0, g.shape[0] / cols))

            # cautious weight decay: only decay when update and param agree in sign
            update = self.lr * scale_factor * v_chunk
            if self.wd > 0:
                mask = (update * t.detach()).cast(dtypes.float32) > 0
                wd_update = mask.cast(t.dtype) * t.detach() * (self.wd * self.lr)
                update = update + wd_update

            ret.append(update.cast(t.dtype))
        return ret, [self.step_t] + self.m + self.v2

# ======================== Cautious AdamW ========================

class CautiousAdamW(Optimizer):
    """AdamW with cautious weight decay: only apply WD where update and param agree in sign."""
    def __init__(self, params, lr=0.001, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr, fused=False)
        self.b1, self.b2, self.eps, self.wd = b1, b2, eps, weight_decay
        self.b1_t = Tensor.ones((1,), dtype=dtypes.float32, device=self.device, requires_grad=False)
        self.b2_t = Tensor.ones((1,), dtype=dtypes.float32, device=self.device, requires_grad=False)
        self.m = self._new_optim_param()
        self.v = self._new_optim_param()

    def _step(self, params, grads):
        self.b1_t *= self.b1
        self.b2_t *= self.b2
        ret = []
        for i, (t, g) in enumerate(zip(params, grads)):
            if g.device != self.m[i].device:
                g = g.contiguous().to(self.m[i].device)
            self.m[i].assign((self.b1 * self.m[i] + (1.0 - self.b1) * g).cast(self.m[i].dtype))
            self.v[i].assign((self.b2 * self.v[i] + (1.0 - self.b2) * (g * g)).cast(self.v[i].dtype))
            m_hat = self.m[i] / (1.0 - self.b1_t)
            v_hat = self.v[i] / (1.0 - self.b2_t)
            update = self.lr * m_hat / (v_hat.sqrt() + self.eps)
            # cautious weight decay
            if self.wd > 0:
                mask = (update * t.detach()).cast(dtypes.float32) > 0
                update = update + mask.cast(t.dtype) * t.detach() * (self.wd * self.lr)
            ret.append(update.cast(t.dtype))
        return ret, [self.b1_t, self.b2_t] + self.m + self.v

# ======================== data loading ========================

def load_tokens(pattern):
    import glob
    files = sorted(glob.glob(pattern))
    assert files, f"no files found for {pattern}"
    shards = []
    for f in files:
        with open(f, "rb") as fh:
            header = np.frombuffer(fh.read(256 * 4), dtype=np.int32)
            assert header[0] == 20240520, f"bad magic in {f}"
            tokens = np.frombuffer(fh.read(), dtype=np.uint16)
            assert len(tokens) == header[2]
            shards.append(tokens)
    return np.concatenate(shards)

def precompute_batches(tokens, config, is_training=True):
    if is_training:
        schedule = [get_shape_for_step(s, config) for s in range(config.n_train_iters)]
    else:
        seq_len = config.max_sequence_length
        total = config.batch_size * config.min_sequence_length
        B = max((total // seq_len // config.micro_batch_size) * config.micro_batch_size, config.micro_batch_size)
        n_acc = B // config.micro_batch_size
        schedule = [(seq_len, B, n_acc)] * (config.val_tokens // (B * seq_len))

    batches = []
    cursor = 0
    for seq_len, B, n_acc in schedule:
        n_tokens = B * seq_len
        end = cursor + n_tokens + 1
        if end > len(tokens):
            cursor, end = 0, n_tokens + 1
        buf = tokens[cursor:end].astype(np.int32)
        x = buf[:-1].reshape(n_acc, config.micro_batch_size, seq_len)
        y = buf[1:].reshape(n_acc, config.micro_batch_size, seq_len)
        # precompute bigram hashes per micro-batch
        bg = np.stack([bigram_hash(x[i]) for i in range(n_acc)])
        batches.append((x, y, bg))
        cursor += n_tokens
    return batches

# ======================== param grouping ========================

def get_param_groups(model):
    sd = nn.state.get_state_dict(model)
    embed, head, muon_p, nonmat = [], [], [], []
    # Skip params that won't get gradients when features are disabled
    skip_keys = set()
    if not model.use_bigram:
        skip_keys.update({'bigram_embed'})
    if not model.use_value_embeds:
        skip_keys.update({'value_embeds'})
    # smear/skip/backout gates always need to be checked
    adam_2d_keys = {'smear_gate_w', 'skip_gate_w', 'value_embeds', 'bigram_embed'}
    for k, v in sd.items():
        # skip params for disabled features
        if any(s in k for s in skip_keys):
            continue
        if 'wte' in k:
            embed.append(v)
        elif 'lm_head' in k:
            head.append(v)
        elif any(s in k for s in adam_2d_keys):
            nonmat.append(v)
        elif 'h.' in k or k == 'skip_weights':
            if v.ndim == 2 and min(v.shape) > 1:
                muon_p.append(v)
            else:
                nonmat.append(v)
        else:
            nonmat.append(v)
    return embed, head, muon_p, nonmat

# ======================== training ========================

def train():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=None, help="override n_train_iters")
    cli_args = parser.parse_args()

    config = Config()
    if cli_args.steps is not None:
        config.n_train_iters = cli_args.steps
    data_dir = os.path.join(os.path.dirname(__file__), "")
    config.train_bin = os.path.join(data_dir, config.train_bin)
    config.val_bin = os.path.join(data_dir, config.val_bin)

    print(f"tinygrad nanogpt speedrun | device={Device.DEFAULT}")
    Tensor.manual_seed(config.seed)

    model = GPT(config)
    cos, sin = precompute_rope(config)

    sd = nn.state.get_state_dict(model)
    n_params = sum(v.numel() for v in sd.values())
    print(f"model params: {n_params / 1e6:.1f}M")

    embed_p, head_p, muon_p, nonmat_p = get_param_groups(model)
    print(f"param groups: embed={len(embed_p)} head={len(head_p)} muon={len(muon_p)} nonmat={len(nonmat_p)}")

    opt_embed = CautiousAdamW(embed_p, lr=config.adam_embed_lr, b1=config.adam_embed_b1, b2=config.adam_embed_b2,
                              eps=config.adam_eps, weight_decay=0)
    opt_head = CautiousAdamW(head_p, lr=config.adam_head_lr, b1=config.adam_head_b1, b2=config.adam_head_b2,
                             eps=config.adam_eps, weight_decay=0)
    opt_muon = SpeedrunMuon(muon_p, lr=config.muon_lr, warmup_steps=config.muon_warmup_steps,
                            momentum_init=config.muon_momentum_init, momentum_final=config.muon_momentum_final,
                            beta2=config.muon_beta2, weight_decay=config.muon_wd)
    opt_nonmat = CautiousAdamW(nonmat_p, lr=config.adam_nonmat_lr, b1=config.adam_nonmat_b1, b2=config.adam_nonmat_b2,
                               eps=config.adam_eps, weight_decay=config.adam_nonmat_wd)
    optimizer = OptimizerGroup(opt_embed, opt_head, opt_muon, opt_nonmat)

    for p in optimizer.params:
        p.replace(p.contiguous())
    Tensor.realize(*optimizer.params, *optimizer.buffers)

    # data
    print("loading training data...")
    train_tokens = load_tokens(config.train_bin)
    print(f"  {len(train_tokens)/1e9:.2f}B training tokens")
    print("precomputing training batches...")
    train_batches = precompute_batches(train_tokens, config, is_training=True)
    del train_tokens
    print(f"  {len(train_batches)} batches")

    print("loading validation data...")
    val_tokens = load_tokens(config.val_bin)
    print(f"  {len(val_tokens)/1e6:.1f}M validation tokens")
    val_batches = precompute_batches(val_tokens, config, is_training=False)
    del val_tokens
    print(f"  {len(val_batches)} val batches")

    # Simple JIT'd train step: forward + backward + optimizer in one graph
    @TinyJit
    @Tensor.train()
    def train_step(x: Tensor, y: Tensor, bg: Tensor) -> Tensor:
        logits = model(x, bg, cos, sin)
        loss = logits.sparse_categorical_crossentropy(y)
        optimizer.zero_grad()
        loss.backward()
        return loss.realize(*optimizer.schedule_step())

    @TinyJit
    def eval_step(x: Tensor, y: Tensor, bg: Tensor) -> Tensor:
        logits = model(x, bg, cos, sin)
        return logits.sparse_categorical_crossentropy(y).realize()

    # training loop
    print(f"\nstarting training for {config.n_train_iters} steps...")
    t_start = time.time()

    for step in range(config.n_train_iters):
        t0 = time.time()

        # untie embed at split point
        if step == config.split_embed_step:
            model.untie_embed()
            print(f"  >>> untied embed/lm_head at step {step}")

        # lr schedule
        lr_mult = get_lr_mult(step, config)
        opt_embed.lr.assign(Tensor([config.adam_embed_lr * lr_mult])).realize()
        opt_head.lr.assign(Tensor([config.adam_head_lr * lr_mult])).realize()
        opt_muon.lr.assign(Tensor([config.muon_lr * lr_mult])).realize()
        opt_nonmat.lr.assign(Tensor([config.adam_nonmat_lr * lr_mult])).realize()

        seq_len, B, n_grad_acc = get_shape_for_step(step, config)
        batch_x, batch_y, batch_bg = train_batches[step]

        # single batch (no grad accumulation)
        x_t = Tensor(batch_x[0], dtype=dtypes.int32).contiguous()
        y_t = Tensor(batch_y[0], dtype=dtypes.int32).contiguous()
        bg_t = Tensor(batch_bg[0], dtype=dtypes.int32).contiguous()
        train_loss = train_step(x_t, y_t, bg_t)
        Device[Device.DEFAULT].synchronize()

        t1 = time.time()
        if step % 10 == 0 or step == config.n_train_iters - 1:
            print(f"step {step:4d} | loss {train_loss.item():.4f} | lr {lr_mult:.3f} | "
                  f"{config.micro_batch_size * seq_len / (t1 - t0):.0f} tok/s | {(t1-t0)*1000:.0f}ms")

        if step > 0 and step % config.val_loss_every == 0:
            val_loss_sum, n_val = 0.0, 0
            for vx, vy, vbg in val_batches:
                for vi in range(vx.shape[0]):
                    val_loss_sum += eval_step(Tensor(vx[vi], dtype=dtypes.int32).contiguous(),
                                              Tensor(vy[vi], dtype=dtypes.int32).contiguous(),
                                              Tensor(vbg[vi], dtype=dtypes.int32).contiguous()).item()
                    n_val += 1
            val_loss = val_loss_sum / n_val if n_val > 0 else float('inf')
            elapsed = time.time() - t_start
            print(f"  >>> val_loss {val_loss:.4f} at step {step} ({elapsed:.0f}s elapsed)")
            if val_loss <= 3.28:
                print(f"  TARGET REACHED in {elapsed:.1f}s")

    # final validation
    print("\nfinal validation...")
    val_loss_sum, n_val = 0.0, 0
    for vx, vy, vbg in val_batches:
        for vi in range(vx.shape[0]):
            val_loss_sum += eval_step(Tensor(vx[vi], dtype=dtypes.int32).contiguous(),
                                       Tensor(vy[vi], dtype=dtypes.int32).contiguous(),
                                       Tensor(vbg[vi], dtype=dtypes.int32).contiguous()).item()
            n_val += 1
    print(f"final val_loss: {val_loss_sum / n_val:.4f} | total time: {time.time() - t_start:.1f}s")

if __name__ == "__main__":
    train()
