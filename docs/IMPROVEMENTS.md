# Code Improvements

The released code implements the same method as the paper. The key improvements are two
algorithms with lower time complexity, one for feature lifting (FL) and one for semantic
refinement (SR). They compute exactly the same quantities as before, so the speed-up involves
no approximation.

| Stage | Paper | Release | Change |
|---|---:|---:|---:|
| Feature lifting (PairGS) | 130.1 s | 12.6 s | −90% |
| Semantic refinement (PairGS) | 30.3 s | 12.8 s | −58% |
| Semantic refinement (PairGS-Fast) | 28.1 s | 10.9 s | −61% |
| **Total (PairGS)** | 182.2 s | 47.0 s | −74% |
| **Total (PairGS-Fast)** | 58.2 s | 36.5 s | −37% |

All times are measured on the LeRF-OVS dataset, on the same GPU as in the paper (RTX 6000 Ada).
On ScanNet, the release takes about 12 s per scene (68% less than in the paper) for PairGS.

## 1. Feature Lifting

PairGS lifts SAM-masked CLIP features with contribution-weighted lifting. Each Gaussian $i$
takes the average of the 2D features of the pixels it covers, weighted by its blending
contribution $w^v_i(p) = \alpha_i(p)\,T_i(p)$:

```math
f_i = \frac{\sum_v \sum_p w^v_i(p)\, F^v(p)}{\sum_v \sum_p w^v_i(p)}
```

Here $v$ indexes the views and $p$ the pixels covered by a SAM mask. $F^v(p)$ is the CLIP
feature of the mask that covers $p$, $\alpha_i(p)$ is the opacity of Gaussian $i$ at $p$, and
$T_i(p)$ is the transmittance in front of it.

**Mask-wise accumulation.** Let view $v$ have $K$ SAM masks. Mask $k$ is a set of pixels
$M^v_k$ with one CLIP feature $g^v_k \in \mathbb{R}^D$, so $F^v(p) = g^v_k$ for every
$p \in M^v_k$. The sum over pixels can therefore be regrouped by mask:

```math
\sum_p w^v_i(p)\, F^v(p) = \sum_{k=1}^{K} W^v_{ik}\, g^v_k,
\qquad W^v_{ik} = \sum_{p \in M^v_k} w^v_i(p)
```

$W^v_{ik}$ is the total contribution of Gaussian $i$ to mask $k$. Per view, the numerator is a
single matrix product $W^v G^v$: $W^v$ ($N \times K$, with $N$ the number of Gaussians) holds
the $W^v_{ik}$, and $G^v$ ($K \times D$) stacks the mask features. The denominator is the row
sum of $W^v$. This is an exact rewrite of the same formula, not an approximation.

**Weights from one backward pass.** Consider one view and omit the superscript $v$. In the
renderer's backward pass, the gradient of a Gaussian's color is the sum of its contributions
$w_i(p)$, each weighted by the gradient arriving at pixel $p$. Giving each mask its own color
channel, with gradient 1 inside the mask and 0 elsewhere, therefore turns this sum into
$W_{ik}$. Formally, Gaussian $i$ has a $K$-dimensional color $c_i$, channel $k$ renders as
$C_k(p) = \sum_i w_i(p)\, c_{ik}$, and for the loss $L = \sum_k \sum_{p \in M_k} C_k(p)$,

```math
\frac{\partial L}{\partial c_{ik}} = \sum_{p \in M_k} w_i(p) = W_{ik},
```

so a single backward pass of the existing rendering process gives $W$ for all Gaussians and
masks, without a custom CUDA kernel.

**Complexity.** Let $P$ be the number of blended (pixel, Gaussian) pairs in a view. $N$, $K$
and $D$ are as above; $K$ is typically a few dozen, much smaller than $D$ (512).

| Method | Cost per view |
|---|---|
| Original (per-pixel accumulation) | $O(PD)$ |
| Optimized (mask-wise, one backward pass) | $O(PK + NKD)$ |

The per-pair work shrinks from $D$ channels to $K$, and the extra $NKD$ term is one dense
matrix multiplication, which runs efficiently on a GPU. On figurines, a view takes about 11G
multiply-adds instead of 29G, and lifting runs about 10× faster than computing the 512-channel
sum directly with the same renderer. The lifted features match per-pixel accumulation up to
floating-point error (relative difference about $2 \times 10^{-6}$).

## 2. Semantic Refinement

At each hierarchy level, refinement renders a cluster-id map for every view and matches each
visible cluster to a SAM mask. The cluster takes the majority SAM label of its Gaussians, and
if the IoU between its rendered region and that mask exceeds a threshold, the mask's CLIP
feature is added to the cluster's Gaussians.

Let $C$ be the number of clusters visible in a view, $N$ the number of Gaussians and $R$ the
number of pixels. The original implementation looped over the $C$ clusters, and each
iteration scanned all $N$ Gaussians to find the majority label and all $R$ pixels to compute
the IoU.

The optimized implementation handles all clusters at once with histograms (`torch.bincount`). One
histogram over the (cluster, label) pairs of the Gaussians gives every cluster's majority
label, and three histograms over the pixels give the rendered areas, intersections and mask
areas needed for all IoUs.

| Method | Cost per view |
|---|---|
| Original (per-cluster loop) | $O(C(N + R))$ |
| Optimized (histograms) | $O(N + R)$ |

The cost no longer depends on the number of clusters, and the output is bit-identical to that
of the loop.
