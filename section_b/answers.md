# Section B – Answers

Model: hidden size d = 2048, 16 layers, 32 query heads, 8 key/value heads, head size 64,
MLP size 8192, LoRA r = 32, alpha = 32, applied to q, k, v, o, gate, up, down (no biases).

## Q1. Trainable LoRA parameters

A LoRA adapter on a weight `W` of shape (out × in) adds `A` (r × in) and `B` (out × r),
so it has `r · (in + out)` parameters.

Projection sizes:
- q_proj: 2048 → 32 heads × 64 = 2048
- k_proj: 2048 → 8 heads × 64 = 512 (grouped-query attention: only 8 KV heads)
- v_proj: 2048 → 512
- o_proj: 2048 → 2048
- gate_proj: 2048 → 8192
- up_proj: 2048 → 8192
- down_proj: 8192 → 2048

| Module | Calculation | Parameters |
|---|---|---|
| q | 32 · (2048 + 2048) | 131,072 |
| k | 32 · (2048 + 512) | 81,920 |
| v | 32 · (2048 + 512) | 81,920 |
| o | 32 · (2048 + 2048) | 131,072 |
| gate | 32 · (2048 + 8192) | 327,680 |
| up | 32 · (2048 + 8192) | 327,680 |
| down | 32 · (8192 + 2048) | 327,680 |
| **Per layer** | | **1,409,024** |

**Total = 16 × 1,409,024 = 22,544,384 trainable parameters (≈ 22.5 M).**

## Q2. Scaling factors

- Standard LoRA: alpha / r = 32 / 32 = **1.0**
- rsLoRA: alpha / √r = 32 / √32 = 32 / 5.657 = **≈ 5.657** (= 4√2)

The LoRA update is `ΔW = (scale) · B A`. rsLoRA divides by √r instead of r so the update
magnitude does not shrink as the rank grows, which keeps learning stable at higher ranks.

## Q3. Why divide attention scores by √d_k?

If the entries of q and k are independent with mean 0 and variance 1, then
`q·k = Σ_{j=1}^{d_k} q_j k_j` is a sum of d_k terms, each with mean 0 and variance 1.
The variance of the sum is d_k, so the standard deviation is √d_k.

At head size d_k = 64: variance = 64, **standard deviation = √64 = 8**.

Without scaling, scores of magnitude around ±8 (and larger tails) push the softmax into
saturation: one position gets almost all the weight and the others almost none. Gradients
through a saturated softmax are close to zero, so training becomes slow or unstable.
Dividing by √d_k = 8 brings the score standard deviation back to 1, which keeps the softmax
in a range where gradients are healthy, independent of head size.

## Q4. Why is B initialised to zero? What does `merge_and_unload()` do?

**Zero-initialised B.** A is initialised randomly (Kaiming-uniform) and B to zeros, so
`ΔW = B A = 0` at step 0. The adapted model therefore starts as exactly the pretrained model,
so fine-tuning does not begin with a random perturbation that damages pretrained behaviour.
Training still works because the gradient with respect to B is `(∂L/∂h) (A x)ᵀ`, which is
non-zero since A is random. After the first update B is non-zero, and A then receives gradient
too. (If both were zero, neither would ever learn; if both were random, the model would start
off perturbed.)

**`merge_and_unload()`.** It computes `W' = W + (alpha/r) · B A` for every adapted layer,
writes `W'` into the base weights, removes the LoRA modules and returns the plain base model.
The result has the same architecture and size as the original model, so inference has no
extra adapter latency or memory, and it can be saved and served like any normal model.
The merge is a one-way operation: after it, the adapter can no longer be switched off or
swapped. Merging into a 4-bit quantised base should be done on a dequantised (fp16) copy to
avoid rounding error.
