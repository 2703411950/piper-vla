import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# kernel fusion： AdaLayerNorm
@triton.jit
def _ada_layer_norm_kernel(
    x_ptr, out_ptr, scale_ptr, shift_ptr,
    seq_len: tl.constexpr, features: tl.constexpr, eps: tl.constexpr = 1e-5,
):
    pid = tl.program_id(0)
    psize = tl.num_programs(0)
    MAX_LEN: tl.constexpr = 2048
    mask = tl.arange(0, MAX_LEN) < features
    scale = tl.load(scale_ptr + tl.arange(0, MAX_LEN), mask=mask, other=0.0)
    shift = tl.load(shift_ptr + tl.arange(0, MAX_LEN), mask=mask, other=0.0)
    for i in range(pid, seq_len, psize):
        x = tl.load(
            x_ptr + i * features + tl.arange(0, MAX_LEN), mask=mask, other=0.0
        ).to(tl.float32)
        mean = tl.sum(x * mask) * (1.0 / features)
        x_centered = x - mean
        var = tl.sum(x_centered * x_centered * mask) * (1.0 / features)
        x_norm = x_centered * (1.0 / tl.sqrt(var + eps))
        result = x_norm * (1.0 + scale) + shift
        tl.store(
            out_ptr + i * features + tl.arange(0, MAX_LEN),
            result.to(tl.bfloat16), mask=mask,
        )


# kernel fusion： LayerNorm(x) * w +b
@triton.jit
def _layer_norm_small_kernel(
    x_ptr, out_ptr, norm_w_ptr, norm_b_ptr,
    seq_len: tl.constexpr, features: tl.constexpr, eps: tl.constexpr = 1e-5,
):
    pid = tl.program_id(0)
    psize = tl.num_programs(0)
    MAX_LEN: tl.constexpr = 2048
    for i in range(pid, seq_len, psize):
        mask = tl.arange(0, MAX_LEN) < features
        x = tl.load(x_ptr + i * features + tl.arange(0, MAX_LEN), mask=mask, other=0.0)
        mean = tl.sum(x) * (1.0 / features)
        x_centered = x - mean
        var = tl.sum(x_centered * x_centered * mask) * (1.0 / features)
        inv_std = 1.0 / tl.sqrt(var + eps)
        x = x_centered * inv_std
        x = x * tl.load(norm_w_ptr + tl.arange(0, MAX_LEN), mask=mask, other=0.0)
        x = x + tl.load(norm_b_ptr + tl.arange(0, MAX_LEN), mask=mask, other=0.0)
        tl.store(out_ptr + i * features + tl.arange(0, MAX_LEN), x.to(tl.bfloat16), mask=mask)

# kernel fusion： GEMM + bias,GELU
@triton.jit
def _matmul_small_bias_gelu(
    inp_ptr, weight_ptr, out_ptr, bias_ptr,
    seq_len: tl.constexpr, features: tl.constexpr, hidden: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
):
    pid = tl.program_id(0)
    psize = tl.num_programs(0)
    grid_i = tl.cdiv(seq_len, BLOCK_SIZE_N)
    grid_j = tl.cdiv(hidden, BLOCK_SIZE_M)
    for p in range(pid, grid_i * grid_j, psize):
        i = (p // grid_j) * BLOCK_SIZE_N
        j = (p % grid_j) * BLOCK_SIZE_M
        acc = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
        acc += tl.load(
            bias_ptr + (j + tl.arange(0, BLOCK_SIZE_M))[None, :],
            mask=((j + tl.arange(0, BLOCK_SIZE_M))[None, :] < hidden), other=0.0,
        )
        for k in range(0, features, BLOCK_SIZE_K):
            x = tl.load(
                inp_ptr + (i + tl.arange(0, BLOCK_SIZE_N))[:, None] * features + (k + tl.arange(0, BLOCK_SIZE_K))[None, :],
                mask=((i + tl.arange(0, BLOCK_SIZE_N))[:, None] < seq_len) & ((k + tl.arange(0, BLOCK_SIZE_K))[None, :] < features),
                other=0.0,
            ).to(tl.bfloat16)
            w = tl.load(
                weight_ptr + (k + tl.arange(0, BLOCK_SIZE_K))[:, None] * hidden + (j + tl.arange(0, BLOCK_SIZE_M))[None, :],
                mask=((k + tl.arange(0, BLOCK_SIZE_K))[:, None] < features) & ((j + tl.arange(0, BLOCK_SIZE_M))[None, :] < hidden),
                other=0.0,
            ).to(tl.bfloat16)
            acc = tl.dot(x, w, acc)
        acc = acc * tl.sigmoid(1.5957691216057308 * acc * (1 + 0.044715 * acc * acc))
        tl.store(
            out_ptr + (i + tl.arange(0, BLOCK_SIZE_N))[:, None] * hidden + (j + tl.arange(0, BLOCK_SIZE_M))[None, :],
            acc.to(tl.bfloat16),
            mask=((i + tl.arange(0, BLOCK_SIZE_N))[:, None] < seq_len) & ((j + tl.arange(0, BLOCK_SIZE_M))[None, :] < hidden),
        )

@triton.jit
def _fused_position_embedding_add_kernel(
    Input, EmbWeight, Output,
    stride_in_b, stride_in_t, stride_in_d,
    stride_emb_t, stride_emb_d,
    stride_out_b, stride_out_t, stride_out_d,
    B, T, D, num_blocks_per_row,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    batch_idx = row_idx // (T * num_blocks_per_row)
    remainder = row_idx % (T * num_blocks_per_row)
    token_idx = remainder // num_blocks_per_row
    block_idx = remainder % num_blocks_per_row

    input_row_ptr = Input + batch_idx * stride_in_b + token_idx * stride_in_t
    emb_row_ptr = EmbWeight + token_idx * stride_emb_t
    output_row_ptr = Output + batch_idx * stride_out_b + token_idx * stride_out_t

    cols = tl.arange(0, BLOCK_SIZE) + block_idx * BLOCK_SIZE
    mask = cols < D
    x = tl.load(input_row_ptr + cols * stride_in_d, mask=mask, other=0.0)
    pos_emb = tl.load(emb_row_ptr + cols * stride_emb_d, mask=mask, other=0.0)
    tl.store(output_row_ptr + cols * stride_out_d, x + pos_emb, mask=mask)



def ada_layer_norm(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Fused AdaLayerNorm: layer_norm(x) * (1 + scale) + shift."""
    features = x.shape[-1]
    seq_len = x.numel() // features
    out = torch.empty_like(x)
    _ada_layer_norm_kernel[seq_len, ](
        x.view(-1, features), out.view(-1, features),
        scale.view(-1), shift.view(-1),
        seq_len=seq_len, features=features,
    )
    return out


def layer_norm_triton(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """LayerNorm via Triton kernel."""
    features = x.shape[-1]
    seq_len = x.numel() // features
    out = torch.empty_like(x)
    _layer_norm_small_kernel[seq_len, ](x, out, w, b, seq_len=seq_len, features=features)
    return out


def ff_gelu(
    x: torch.Tensor, up_w_T: torch.Tensor, up_b: torch.Tensor,
    down_w: torch.Tensor, down_b: torch.Tensor,
    up_features: int, up_hidden: int,
) -> torch.Tensor:
    """FeedForward with fused linear+GELU(Triton) + linear(F.linear)."""
    orig_shape = x.shape
    seq_len = x.numel() // up_features
    inp = x.reshape(seq_len, up_features).contiguous()
    intermediate = torch.empty(seq_len, up_hidden, dtype=inp.dtype, device=inp.device)

    BN, BM, BK = 64, 64, 64
    grid_size = ((seq_len + BN - 1) // BN) * ((up_hidden + BM - 1) // BM)
    _matmul_small_bias_gelu[grid_size, ](
        inp, up_w_T, intermediate, up_b,
        seq_len=seq_len, features=up_features, hidden=up_hidden,
        BLOCK_SIZE_N=BN, BLOCK_SIZE_M=BM, BLOCK_SIZE_K=BK,
    )
    return F.linear(intermediate.view(*orig_shape[:-1], up_hidden), down_w, down_b)


def fused_position_embedding_add_inplace(
    input: torch.Tensor, embedding_weight: torch.Tensor,
) -> torch.Tensor:
    """In-place fused position embedding lookup + add."""
    B, T, D = input.shape
    input = input.contiguous()
    embedding_weight = embedding_weight.contiguous()
    BLOCK_SIZE = 256
    num_blocks_per_row = math.ceil(D / BLOCK_SIZE)
    num_rows = B * T * num_blocks_per_row
    _fused_position_embedding_add_kernel[(num_rows, )](
        input, embedding_weight, input,
        input.stride(0), input.stride(1), input.stride(2),
        embedding_weight.stride(0), embedding_weight.stride(1),
        input.stride(0), input.stride(1), input.stride(2),
        B, T, D, num_blocks_per_row, BLOCK_SIZE=BLOCK_SIZE,
    )
    return input



def mha_self(
    x: torch.Tensor, qkv_w: torch.Tensor, qkv_b: torch.Tensor,
    out_w: torch.Tensor, out_b: torch.Tensor,
    num_heads: int, head_dim: int,
) -> torch.Tensor:
    """Self-attention with merged QKV projection."""
    B, S, _ = x.shape
    hdim = num_heads * head_dim
    qkv = F.linear(x, qkv_w, qkv_b)
    q, k, v = qkv.split([hdim, hdim, hdim], dim=-1)
    q = q.view(B, S, num_heads, head_dim).transpose(1, 2)
    k = k.view(B, S, num_heads, head_dim).transpose(1, 2)
    v = v.view(B, S, num_heads, head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v)
    out = out.transpose(1, 2).reshape(B, S, -1).contiguous()
    return F.linear(out, out_w, out_b)


def mha_cross_kv_cached(
    x: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    q_w: torch.Tensor, q_b: torch.Tensor,
    out_w: torch.Tensor, out_b: torch.Tensor,
    num_heads: int, head_dim: int,
) -> torch.Tensor:
    """Cross-attention using pre-computed K/V cache (skips KV projection)."""
    B, S, _ = x.shape
    q = F.linear(x, q_w, q_b).view(B, S, num_heads, head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k_cache, v_cache)
    out = out.transpose(1, 2).reshape(B, S, -1).contiguous()
    return F.linear(out, out_w, out_b)
