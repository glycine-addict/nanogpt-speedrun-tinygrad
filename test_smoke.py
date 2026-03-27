#!/usr/bin/env python3
"""Smoke test: verify model forward pass, loss, and single training step on CPU with random data."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tinygrad'))

from tinygrad import Tensor, nn, dtypes
from train import Config, GPT, precompute_rope, get_param_groups, SpeedrunMuon, CautiousAdamW, bigram_hash
from tinygrad.nn.optim import OptimizerGroup

def make_small_config():
    return Config(n_layers=4, d_model=64, n_heads=4, d_head=16, vocab_size=256,
                  bigram_vocab_size=256*5, skip_attn_layer=2, skip_source_layer=1)

def test_forward():
    print("=== Test: forward pass ===")
    Tensor.manual_seed(42)
    config = make_small_config()
    model = GPT(config)
    cos, sin = precompute_rope(config)

    B, T = 2, 32
    idx = Tensor.randint(B, T, high=config.vocab_size)
    bg_np = bigram_hash(idx.numpy().astype(np.int32))
    bg = Tensor(bg_np, dtype=dtypes.int32)
    logits = model(idx, bg, cos, sin)

    assert logits.shape == (B, T, config.vocab_size), f"bad shape: {logits.shape}"
    assert logits.dtype == dtypes.float32
    logits_np = logits.numpy()
    assert np.isfinite(logits_np).all(), "non-finite in logits"
    print(f"  logits shape: {logits.shape}, min={logits_np.min():.3f}, max={logits_np.max():.3f}")
    print("  PASSED")

def test_loss():
    print("\n=== Test: loss computation ===")
    Tensor.manual_seed(42)
    config = make_small_config()
    model = GPT(config)
    cos, sin = precompute_rope(config)

    B, T = 2, 32
    idx = Tensor.randint(B, T, high=config.vocab_size)
    labels = Tensor.randint(B, T, high=config.vocab_size)
    bg = Tensor(bigram_hash(idx.numpy().astype(np.int32)), dtype=dtypes.int32)

    logits = model(idx, bg, cos, sin)
    loss = logits.sparse_categorical_crossentropy(labels)
    loss_val = loss.item()
    print(f"  loss: {loss_val:.4f}")
    assert 0 < loss_val < 100
    print("  PASSED")

def test_backward():
    print("\n=== Test: backward pass ===")
    Tensor.manual_seed(42)
    config = make_small_config()
    model = GPT(config)
    cos, sin = precompute_rope(config)

    sd = nn.state.get_state_dict(model)
    for v in sd.values():
        if v.requires_grad is None: v.requires_grad_(True)

    B, T = 2, 16
    idx = Tensor.randint(B, T, high=config.vocab_size)
    labels = Tensor.randint(B, T, high=config.vocab_size)
    bg = Tensor(bigram_hash(idx.numpy().astype(np.int32)), dtype=dtypes.int32)

    with Tensor.train():
        logits = model(idx, bg, cos, sin)
        loss = logits.sparse_categorical_crossentropy(labels)
        loss.backward()

    n_grads = sum(1 for v in sd.values() if v.grad is not None)
    print(f"  loss: {loss.item():.4f}, params with grads: {n_grads}/{len(sd)}")
    assert n_grads > 0
    print("  PASSED")

def test_training_step():
    print("\n=== Test: single training step ===")
    Tensor.manual_seed(42)
    config = make_small_config()
    model = GPT(config)
    cos, sin = precompute_rope(config)

    embed_p, head_p, muon_p, nonmat_p = get_param_groups(model)
    print(f"  param groups: embed={len(embed_p)} head={len(head_p)} muon={len(muon_p)} nonmat={len(nonmat_p)}")

    opt_embed = CautiousAdamW(embed_p, lr=0.01, b1=0.9, b2=0.95, eps=1e-10, weight_decay=0)
    opt_head = CautiousAdamW(head_p, lr=0.01, b1=0.9, b2=0.95, eps=1e-10, weight_decay=0)
    opt_muon = SpeedrunMuon(muon_p, lr=0.01, warmup_steps=10, beta2=0.7, weight_decay=0.01)
    opt_nonmat = CautiousAdamW(nonmat_p, lr=0.01, b1=0.9, b2=0.95, eps=1e-10, weight_decay=0.01)
    optimizer = OptimizerGroup(opt_embed, opt_head, opt_muon, opt_nonmat)

    B, T = 2, 16
    idx = Tensor.randint(B, T, high=config.vocab_size)
    labels = Tensor.randint(B, T, high=config.vocab_size)
    bg = Tensor(bigram_hash(idx.numpy().astype(np.int32)), dtype=dtypes.int32)

    with Tensor.train():
        logits = model(idx, bg, cos, sin)
        loss1 = logits.sparse_categorical_crossentropy(labels)
        loss1.backward()
        loss1_val = loss1.item()
        optimizer.step()

        logits = model(idx, bg, cos, sin)
        loss2 = logits.sparse_categorical_crossentropy(labels)
        loss2.backward()
        loss2_val = loss2.item()
        optimizer.step()

    print(f"  loss1: {loss1_val:.4f} -> loss2: {loss2_val:.4f}")
    print("  PASSED" if loss2_val <= loss1_val else "  WARNING: loss did not decrease (may be normal)")

if __name__ == "__main__":
    test_forward()
    test_loss()
    test_backward()
    test_training_step()
    print("\n=== All smoke tests completed ===")
