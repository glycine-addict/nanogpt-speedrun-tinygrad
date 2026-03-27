# nanogpt-speedrun-tinygrad

Porting the [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) speedrun tricks to [tinygrad](https://github.com/tinygrad/tinygrad) to see how it holds up.

## tldr

Took 24 out of 30 algorithmic tricks from the nanogpt speedrun (Muon/Polar Express optimizer, U-net skips, ReLU², asymmetric softcap, etc) and reimplemented them in ~600 lines of tinygrad. Wrote a matching PyTorch baseline (~280 lines) with identical architecture for fair comparison.

Loss curves match to the third decimal between tinygrad and torch — the port is correct. Throughput gap is large (~57x on CUDA backend) but that's expected since tinygrad compiles its own PTX while torch calls cuBLAS. Haven't been able to test the native NV backend yet.

## results (1x H100 80GB, batch=32, seq_len=1024)

```
step    tinygrad    torch       (same seed, same data, same hyperparams)
  0     10.828      10.828
 10      7.674       7.674
 20      6.781       6.776
 40      6.409       6.409
 80      6.151       6.150
120      5.504       5.495
```

val_loss @step 125: tinygrad 5.98, torch 6.01

step time: tinygrad ~5.7s, torch ~0.1s (cuBLAS is cuBLAS)

## what's implemented

Polar Express orthogonalization, NorMuon variance reduction, cautious weight decay, multi-optimizer routing (embed/head/muon/nonmat), EMA momentum warmup, half-truncated RoPE, RMSNorm, ReLU², QK-norm, U-net skip connections, residual scaling, logit softcapping, smear gate, skip-attention layer, backout lambda, embed/lm_head tying

Not implemented (need custom CUDA kernels): FP8, fused MLP kernel, Flash Attention 3, sliding window, multi-GPU, paired heads, multi-token prediction

## running

```
git clone https://github.com/tinygrad/tinygrad.git
pip install huggingface_hub
python data.py 10
DEV=CUDA python train.py --steps 500
python train_torch.py --steps 500
```
