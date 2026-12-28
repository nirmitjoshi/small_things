import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, num_heads, context_length, dropout=0.1, bias=False):
        super().__init__()
        assert(d_out % num_heads == 0)

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out//num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=bias)
        self.W_key = nn.Linear(d_in, d_out, bias=bias)
        self.W_value = nn.Linear(d_in, d_out, bias=bias)

        self.out_proj = nn.Linear(d_out, d_out, bias=bias)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, _ = x.shape

        # (b, num_tokens, d_out)
        q = self.W_query(x)
        k = self.W_key(x)
        v = self.W_value(x)

        # splitting d_out to (num_head, head_dim)
        # (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        q = q.view(b, num_tokens, self.num_heads, self.head_dim)
        k = k.view(b, num_tokens, self.num_heads, self.head_dim)
        v = v.view(b, num_tokens, self.num_heads, self.head_dim)

        # (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        q = q.transpose(1,2)
        k = k.transpose(1,2)
        v = v.transpose(1,2)

        attention_score = q @ k.transpose(-2, -1) # so q and k's multiplication is valid
        assert isinstance(self.mask, torch.Tensor)
        mask_bool = self.mask[:num_tokens, :num_tokens]
        attention_score.masked_fill_(mask_bool, -torch.inf)

        attention_weights = torch.softmax(attention_score / (self.head_dim ** 0.5), dim = -1)
        attention_weights = self.dropout(attention_weights)

        context_vec = attention_weights @ v # (b, num_heads, num_tokens, head_dim)

        # undoing the split
        # (b, num_heads, T, head_dim) -> (b, T, num_heads, head_dim) -> (b, T, d_out)
        context_vec = context_vec.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)

        context_vec = self.out_proj(context_vec)

        return context_vec
