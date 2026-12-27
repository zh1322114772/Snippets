# Can we compress LLM keys to just 8 bytes?

**A hands-on experiment with sparse autoencoders for the KV cache**  
December 2026 · Research notes

I wanted to see whether an LLM could store each attention key using just two learned dictionary entries instead of all 128 original coordinates. That would bring the key payload from 256 bytes to 8, a **32× reduction**, while keeping the language model frozen. The sparse codes reconstructed keys reasonably well in some settings, but often changed the model’s next-token predictions substantially.

Here's how the experiment evolved, what I measured, and why I ultimately stopped pursuing this particular design.

> **TL;DR:** A model-specific dictionary, a linear encoder, and ordinary MSE gave a good reconstruction baseline. However, the 8-byte Top-2 codec produced mean next-token KL of 3.27–8.24 at width 8,192. INT8 produced only 0.00146–0.04546. At 64 bytes, Top-16 beat the 68-byte INT4 baseline on Qwen3 and trailed it on GPT-Neo and MPT. Compressing the vector is not the same as preserving what the model does.

## 1. Why compress the K cache?

During autoregressive decoding, a transformer keeps the keys (K) and values (V) of previous tokens. Cache memory grows linearly with context length, layers, KV heads and head dimension. On a consumer GPU, this costs both memory and bandwidth.

I used principal component analysis (PCA) to see how much of the variation in keys and values could be captured in a few dimensions. I fit a separate PCA for K and V, giving Qwen2.5-0.5B, Pythia-410M, and SmolLM2-360M equal weight in each fit. On these 64-dimensional vectors, the first two components explained **50.9%** of centered key variance and **5.2%** of centered value variance. That made keys a good place to start. Each plot shows 5,000 sampled points per model. The axes come from separate fits, and large Qwen keys influence the K fit.

![Shared PCA of 64-dimensional keys](report_figures/pca_keys.png)

![Shared PCA of 64-dimensional values](report_figures/pca_values.png)

The goal was a **post-training codec for frozen models**: plug it into an existing model rather than retrain the attention architecture. If it worked, I hoped to integrate it into llama.cpp, possibly storing the codec weights alongside the model metadata. That integration, a custom GPU kernel, and runtime benchmarking were not completed.

Five questions guided the experiments:

1. Can one to four active dictionary entries recover a key?
2. Should the dictionary be shared across models?
3. Do activation functions, geometric losses or more data help?
4. Does good reconstruction preserve next-token probabilities?
5. Is it better than quantization at comparable memory cost?

## 2. How the sparse codec works

### 2.1 From 128 dimensions to two stored entries

The encoder first **expands** each key into a wider vector of scores. Top-K keeps only a few of those scores for storage.

```mermaid
flowchart LR
    K["Original key: 128D"] --> E["Linear encoder"]
    E --> H["8,192 latent scores"]
    H --> T["Hard Top-2"]
    T --> C["Cache: 2 indices + 2 coefficients"]
    C --> D["Two dictionary columns"]
    D --> R["Reconstructed key: 128D"]
```

Let $x\in\mathbb R^d$ be the original key. In the storage examples, $d=128$. The dictionary has $m$ entries, and the codec keeps $s$ coefficients per key.

**Step 1 — Encode.** Map the key to $m$ scores. The function $f$ either applies SiLU or leaves the scores unchanged.

$$
h = f(W_e x + b_e), \qquad W_e \in \mathbb{R}^{m \times d}.
$$

**Step 2 — Select.** Keep the $s$ highest scores in $h$ and set the rest to zero. The ranking uses the signed scores themselves, so a large negative score can be discarded.

$$
z = \operatorname{TopK}(h, s)
$$

For example, when $s=2$:

$$
h = [0.2,\; 5.3,\; 0.7,\; 8.1,\; 1.2]
$$

$$
z = [0,\; 5.3,\; 0,\; 8.1,\; 0]
$$

The stored code contains each selected entry’s index and coefficient.

**Step 3 — Decode.** Use each stored index to look up a decoder column $D_j$. Multiply each column by its coefficient, sum the results, and add the decoder bias.

$$
\hat{x} = W_d z + b_d
= \sum_{j\in S(x)} z_j D_j + b_d,
\qquad W_d \in \mathbb{R}^{d \times m}.
$$

Here $S(x)$ is the set of selected indices. With Top-2, each reconstruction is a weighted sum of two columns plus the bias. A wider dictionary gives the encoder more pairs to choose from.

### 2.2 How many bytes does this actually save?

With $m$ dictionary entries, we need $\lceil\log_2 m\rceil$ index bits. Assuming 16-bit coefficients, the tightly packed bytes per key are:

$$
B_\text{packed} = s(\lceil\log_2 m\rceil + 16) / 8
$$

| Dictionary width | Top-s | Index bits | Packed key payload | Bits per original dimension |
|---:|---:|---:|---:|---:|
| 4,096 | 2 | 12 | 7 B | 0.4375 |
| 8,192 | 2 | 13 | 7.25 B | 0.453125 |
| 16,384 | 1 | 14 | 3.75 B | 0.234375 |
| 16,384 | 2 | 14 | 7.5 B | 0.46875 |
| 8,192 | 4 | 13 | 14.5 B | 0.90625 |

For example, width 8,192 needs 13-bit indices. Two pairs cost $2(13+16)=58$ bits, or 7.25 bytes averaged over packed records.

**Payload comparison for a 128D key.** The tested sparse format uses an int16 index and a BF16 coefficient per entry. Integer baselines use symmetric per-vector quantization with one FP32 scale.

| Codec | Key bytes (128D) | Bits/dimension incl. scale or index | Payload compression vs BF16 |
|---|---:|---:|---:|
| BF16 | 256 | 16 | 1× |
| INT8 + FP32 scale | 132 | 8.25 | 1.94× |
| INT4 + FP32 scale | 68 | 4.25 | 3.76× |
| INT2 + FP32 scale | 36 | 2.25 | 7.11× |
| Sparse Top-2 | 8 | 0.5 | 32× |
| Sparse Top-4 | 16 | 1 | 16× |
| Sparse Top-8 | 32 | 2 | 8× |
| Sparse Top-16 | 64 | 4 | 4× |
| Sparse Top-32 (theoretical) | 128 | 8 | 2× |

**Important:** 32× is a reduction in **K payload**, not total KV cache or model memory. If V stays in BF16 and K/V have equal size, 512 bytes per pair become 264 bytes, a 1.94× reduction before codec overhead. Separately quantizing V could lower this further, but was not measured.

### 2.3 Dictionary overhead and attention cost

One encoder and decoder contain $2dm$ weights excluding biases:

| Width | Encoder weights | Decoder weights | Total weights | INT8 size | BF16 size |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 524,288 | 524,288 | 1,048,576 | 1 MiB | 2 MiB |
| 8,192 | 1,048,576 | 1,048,576 | 2,097,152 | 2 MiB | 4 MiB |
| 16,384 | 2,097,152 | 2,097,152 | 4,194,304 | 4 MiB | 8 MiB |

With a fixed decoder at the attention stage, the query–key dot product can be rewritten as

$$
q^T\hat{x} = (W_d^Tq)^T z + q^Tb_d.
$$

This would let me project the current query once with $W_d^T$ and score each historical key using only its stored indices and coefficients. The bias contributes the same $q^Tb_d$ to every score that shares the decoder. The experiments reconstructed dense keys before attention.

## 3. What I measured

### 3.1 Models and data

I first tested six pretrained models, comparing a pooled dictionary trained across models with individual dictionaries.

| Model | Position information | Training vectors | Test vectors |
|---|---|---:|---:|
| Qwen3-0.6B | RoPE | 305,132 | 130,772 |
| Qwen2.5-1.5B | RoPE | 76,283 | 32,693 |
| Qwen2.5-3B | RoPE | 98,078 | 42,034 |
| GPT-Neo-1.3B | Learned absolute embeddings | 540,556 | 231,668 |
| GPT-Neo-2.7B | Learned absolute embeddings | 900,928 | 386,112 |
| MPT-1B | ALiBi | 544,051 | 233,165 |

For the six-model pilot, I extracted keys from every layer, KV head, and token position in 150 short prompts. All six used 128-dimensional key heads. I randomly split each model’s vectors 70/30 into training and test sets. Vectors from the same prompt could appear in both sets. The sweep used 50 epochs, Adam at 0.001, an effective batch size of 8,192, microbatches of 2,048 and seed 42. Each autoencoder was shared across layers and heads of its training source.

For the larger experiment, I sampled two million keys per model across five models, with 1.4M for training and 600k for testing. For the logit tests, I used individual encoders trained on one million keys each. I evaluated them on 30 Alpaca prompts with row IDs outside the extraction sets of all three evaluated models. Prompts were capped at 128 tokens. Standard attention received the reconstructed keys and unencoded values.

### 3.2 Vector-level metrics

A single MSE does not tell us whether a reconstructed key has the correct length or points in the right direction. For original keys $x_i$ and reconstructed keys $\hat{x}_i$:

| Metric | Definition |
|---|---:|
| Coordinate MSE | $\operatorname{mean}_i \lVert x_i-\hat{x}_i\rVert _2^2/d$ |
| Absolute L2 error | $\lVert x_i-\hat{x}_i\rVert _2$ |
| Mean relative L2 error | $\operatorname{mean}_i \lVert x_i-\hat{x}_i\rVert _2/\lVert x_i\rVert _2$ |
| Cosine similarity | $\operatorname{mean}_i (x_i^T\hat{x}_i)/(\lVert x_i\rVert _2\lVert \hat{x}_i\rVert _2)$ |
| Norm ratio | $\operatorname{mean}_i \lVert \hat{x}_i\rVert _2/\lVert x_i\rVert _2$ |

- **MSE:** average squared coordinate error.
- **Absolute L2:** distance, in the original vector's units.
- **Relative L2:** error relative to the original length; useful across keys of different magnitudes.
- **Cosine:** how well the directions agree.
- **Norm ratio:** whether reconstruction tends to shrink or grow keys.

### 3.3 Model-level metric: next-token KL

I measured how changing the keys affected the model’s predictions. At position $t$, $p_t$ is the BF16 model’s next-token distribution and $r_t$ is the distribution with reconstructed keys. Both models see the same prefix.

$$
\overline{D}_{KL} = \frac1N \sum_t \sum_v p_t(v) \log\frac{p_t(v)}{r_t(v)}.
$$

Here $N$ is the number of evaluated positions and $v$ ranges over vocabulary tokens. Lower KL means the predictions are closer to BF16, with zero indicating identical distributions. The natural log gives KL in nats.

## 4. Experiment 1 — Does a wide dictionary reconstruct keys?

### 4.1 Width and Top-k sweep

Final-epoch coordinate MSE on the held-out 64-dimensional pooled keys. A dash indicates an unreported setting.

| Latent width | Top-K 1 | Top-K 2 | Top-K 4 | Top-K 8 | Top-K 16 |
|---:|---:|---:|---:|---:|---:|
| 128 | — | — | 2.942 | 2.232 | 1.483 |
| 192 | — | — | 1.876 | 1.564 | 1.073 |
| 256 | — | — | 1.437 | 1.225 | 0.874 |
| 512 | — | 0.979 | 0.924 | — | — |
| 1,024 | — | 0.769 | 0.727 | — | — |
| 2,048 | — | 0.731 | 0.645 | — | — |
| 4,096 | — | 0.671 | 0.583 | — | — |
| 8,192 | — | 0.661 | 0.537 | — | — |
| 16,384 | 0.894 | 0.621 | 0.513 | — | — |

![Held-out key MSE by latent width in the 64-dimensional pilot](report_figures/early_width.png)

In the Top-2 sweep, most of the MSE improvement came by width 4,096. Doubling the width to 8,192 nearly doubled the codec weights and brought only a small gain. Keeping four coefficients instead of two improved MSE and doubled the key payload.

In the initial experiment, I compared dense and sparse encoders that each retained 16 coefficients.

| Architecture | Latent width | Retained coefficients | MSE |
|---|---:|---:|---:|
| Dense without SiLU | 16 | 16 | 13.740 |
| Dense with SiLU | 16 | 16 | 13.816 |
| Sparse | 256 | 16 | **0.874** |

The sparse encoder achieved much lower reconstruction error at the same coefficient count. It also used a larger dictionary and needed to store the selected indices. Lexico is a related study that uses a learned dictionary for sparse KV-cache compression. [Lexico, ICML 2025](https://proceedings.mlr.press/v267/kim25ae.html)

### 4.2 One dictionary for all models, or one per model?

Saved SiLU results at width 8,192 / Top-2.

| Model | Pooled relative L2 | Individual relative L2 | Pooled cosine | Individual cosine | Individual norm ratio |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 0.3511 | 0.3379 | 0.9241 | 0.9277 | 0.9319 |
| Qwen2.5-1.5B | 0.4830 | 0.3996 | 0.8446 | 0.8979 | 0.9015 |
| Qwen2.5-3B | 0.4810 | 0.4011 | 0.8535 | 0.8961 | 0.9045 |
| GPT-Neo-1.3B | 0.3620 | 0.2860 | 0.8946 | 0.9336 | 0.9336 |
| GPT-Neo-2.7B | 0.3530 | 0.2821 | 0.8928 | 0.9290 | 0.9277 |
| MPT-1B | 0.7164 | 0.6002 | 0.6533 | 0.7574 | 0.7487 |

![Relative L2 by target, width and Top-K](report_figures/pooled_relative_l2.png)

![Cosine similarity by target, width and Top-K](report_figures/pooled_cosine.png)

![Norm ratio by target, width and Top-K](report_figures/pooled_norm_ratio.png)

Individual dictionaries improved relative L2 and cosine for all six models. The gains were smaller for Qwen3, and MPT still had the highest relative L2 error. Individual Top-4 generally improved reconstruction further and used twice the payload of Top-2.

This suggests different models have different key distributions. It does not establish whether a per-layer or per-head dictionary would be better under a fixed total weight budget.

### 4.3 Sparse coding vs INT2, INT4 and INT8

**Reported mean KL (lower is better):**

| Model | Positions | INT2 | INT4 | INT8 | Sparse 8192/2 | Sparse 8192/4 | Sparse 16384/2 | Sparse 16384/4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 540 | 9.409777 | 6.559038 | **0.045460** | 8.240648 | 5.270229 | 6.328615 | 5.924428 |
| GPT-Neo-1.3B | 573 | 2.406366 | 0.148428 | **0.001460** | 3.559139 | 3.269212 | 3.629140 | 3.186973 |
| MPT-1B | 565 | 0.312481 | 0.030987 | **0.019576** | 3.267023 | 3.410123 | 3.282786 | 2.918942 |

A setting of 8192/2 means width 8,192 with two coefficients per key. The position counts refer to tokens evaluated across the prompts.

- **INT8 won for every model.** KL was close to zero compared with the sparse results, although this does not prove lossless generation.
- Qwen3 was especially sensitive to simple INT2/INT4. Its Top-2 sparse codec beat INT2 at much lower payload, but still had high KL.
- GPT-Neo and MPT Top-2 were worse than INT2.
- Doubling width at fixed sparsity did not reliably reduce KL. Qwen3 improved at Top-2 but worsened at Top-4; GPT-Neo changed little; MPT improved at Top-4.

A sparsity bottleneck or imperfect training could explain the inconsistent gains; these results do not isolate either.

### 4.4 What if we keep more coefficients?

**Reported width-8,192 results:**

| Model | Top-s | Held-out key MSE | Mean KL from BF16 | Key payload |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 2 | 1.6229 | 8.2406 | 8 B |
| | 4 | 1.2535 | 5.2702 | 16 B |
| | 8 | 0.9644 | 4.4665 | 32 B |
| | 16 | 0.7156 | 2.9850 | 64 B |
| GPT-Neo-1.3B | 2 | 0.0671 | 3.5591 | 8 B |
| | 4 | 0.0589 | 3.2692 | 16 B |
| | 8 | 0.0503 | 2.7393 | 32 B |
| | 16 | 0.0428 | 1.9964 | 64 B |
| MPT-1B | 2 | 0.3008 | 3.2670 | 8 B |
| | 4 | 0.2582 | 3.4101 | 16 B |
| | 8 | 0.2182 | 2.9133 | 32 B |
| | 16 | 0.1714 | 1.8974 | 64 B |

All three models had lower key MSE and KL at Top-16 than at Top-2. MPT shows why both metrics matter. At Top-4, its keys reconstructed better than at Top-2, but its next-token predictions moved farther from BF16.

Sparse Top-16 uses 64 bytes per key. The tested INT4 format uses 68 bytes per key, including its FP32 scale.

| Model | Sparse Top-16 KL | INT4 KL | Sparse / INT4 KL |
|---|---:|---:|---:|
| Qwen3-0.6B | 2.9850 | 6.5590 | 0.46× |
| GPT-Neo-1.3B | 1.9964 | 0.1484 | 13.45× |
| MPT-1B | 1.8974 | 0.0310 | 61.23× |

At these similar payload sizes, sparse Top-16 had lower KL than INT4 on Qwen3 and much higher KL on GPT-Neo and MPT. On Qwen3, INT8 still had much lower KL, at 0.045 versus 2.985 for Top-16. Sparse coding also requires dictionary weights and additional computation.

## 5. Experiment 2 — How should we train the encoder?

### 5.1 Is SiLU necessary?

SiLU is widely used in LLM architectures, but is it necessary when followed by a Top-K operation?

SiLU preserves the order of positive scores. With fixed encoder weights and at least K positive scores, it therefore keeps the same entries in Top-K. SiLU still changes the values of those entries and the gradients used in training.

For these MSE runs, cosine similarity was similar with and without SiLU.

- GPT-Neo-2.7B: 0.9290 with SiLU vs 0.9299 without it.
- MPT-1B: 0.7574 vs 0.7594.

Neither setting consistently gave better cosine similarity across objectives. I used the simpler encoder without SiLU for the later tests. The comparison used one seed and did not measure runtime.

### 5.2 Can we separate direction error from magnitude error?

MSE penalizes both changes in key length and changes in direction. Since attention scores include a query–key dot product, I wanted to see whether weighting one of those errors more heavily helped preserve the model’s predictions.

Let $r=\|x\|_2$, $\hat r=\|\hat x\|_2$, $\rho=\hat r/r$ (norm ratio) and $c=\cos(x,\hat x)$.

Expanding $(x-\hat x)^T(x-\hat x)$ and using $x^T\hat x=r\hat r c$ gives:

$$
\|x-\hat{x}\|_2^2=(r-\hat{r})^2 + 2r\hat{r}(1-c).
$$

The first term measures the difference in length. The second measures the difference in direction, scaled by both lengths. Dividing by $r^2$ expresses the error relative to the original key’s squared length.

$$
\frac{\|x-\hat{x}\|_2^2}{r^2}=(1-\rho)^2+2\rho(1-c).
$$

Example: if $\rho=c=0.90$, the magnitude contribution is 0.01 and direction contributes 0.18: **5.3% vs 94.7%**. This illustrates one hypothetical vector, not the dataset's aggregate decomposition or impact on attention.

I considered two kinds of weighted loss (in addition to the raw, unnormalized decomposition).

**Coupled loss:**

$$
\mathcal L_{\text{coupled}}=\alpha(1-\rho)^2+2\beta\rho(1-c).
$$

**Decoupled loss:**

$$
\mathcal L_{\text{decoupled}}=\alpha(1-\rho)^2+2\beta(1-c).
$$

I wanted the direction penalty to depend only on the angle. In the coupled loss, shrinking $\hat x$ can reduce that penalty even if the angle stays the same. For fixed cosine and positive weights, minimizing over the nonnegative norm ratio gives $\rho^*=\max(0,1-(\beta/\alpha)(1-c))$. For ordinary squared relative L2 and $c\ge0$, this is $\rho=c$. That may help explain underestimated norms, but it is not proof of the mechanism.

I used the decoupled objective for the weight sweeps. The implementation calls the magnitude weight $a$ and the direction weight $b$ ($\alpha$ and $\beta$ above). Even with both weights set to 1, this loss differs from coordinate MSE because it uses the norm ratio and cosine.

### 5.3 Do the magnitude and direction weights help?

In the original three-model pilot, coordinate MSE gave the lowest held-out MSE and relative L2 for all six individual model/activation pairings. Direction weighting could improve cosine while hurting MSE. For example, with SiLU and $b=10$, Qwen2.5-1.5B’s cosine rose from 0.8979 to 0.9019 while MSE rose from 0.5089 to 61.1070.

The larger reconstruction sweep fixed $a=1$ and tried $b=1,2,5,10,20,40$ and MSE. Each point averages the five models equally, with 1.4M training vectors per model. The two lines show training with and without SiLU.

![Five-model reconstruction metrics by training objective](report_figures/reconstruction_weights.png)

#### Next-token KL with the same sparse payload

For the 8-byte codec, I tested seven weight pairs. I varied one weight up to 10 while holding the other at 1. The $b=20$ and $b=40$ runs measured reconstruction only.

| a | b | MPT-1B (565 positions) | GPT-Neo-1.3B (573) | Qwen3-0.6B (540) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 2.764326 | 3.774426 | 7.840023 |
| 1 | 2 | 3.153623 | 3.838983 | 8.999773 |
| 1 | 5 | 2.398799 | 3.853771 | 7.429929 |
| 1 | 10 | 2.556010 | **3.683776** | **6.814237** |
| 2 | 1 | 2.934075 | 3.762482 | 7.585912 |
| 5 | 1 | 2.630782 | 4.131455 | 8.209509 |
| 10 | 1 | **1.664374** | 3.832249 | 8.382518 |

Best observed settings compared to (1, 1):

- **MPT:** (10, 1), 39.8% lower KL; best KL 1.664374 is still worse than INT2 (0.312481).
- **Neo:** (1, 10), only 2.4% lower; 3.683776 vs INT2's 2.406366.
- **Qwen3:** (1, 10), 13.1% lower; 6.814237 beats INT2 but is far from INT8.

![Downstream KL as magnitude or direction weight changes](report_figures/loss_weights_kl.png)

### 5.4 Was there too little training data?

Equal five-model averages for MSE training without activation.

| Training vectors/model | Test MSE | Mean relative L2 | Mean cosine |
|---:|---:|---:|---:|
| 10,000 | 13.3871 | 0.6258 | 0.7299 |
| 100,000 | 0.6894 | 0.4609 | 0.8361 |
| 250,000 | 0.5993 | 0.4401 | 0.8511 |
| 500,000 | 0.5653 | 0.4295 | 0.8582 |
| 1,000,000 | 0.5401 | 0.4180 | 0.8657 |
| 1,400,000 | 0.5316 | 0.4135 | 0.8689 |

![Five-model test metrics by training-set size](report_figures/dataset_size.png)

The largest improvement came between 10k and 100k training vectors. The metrics continued to improve more gradually up to 1.4M. I used one million vectors per model for the logit tests.

If Top-2 selections were evenly spread across the 8,192 entries, each entry would be selected about 24 times with 100k training vectors and about 244 times with 1M. In practice, some entries are selected more often than others. Every run used 50 epochs and the same test split for its model. Larger training sets also gave the optimizer more updates, so the sweep measures both effects together.
