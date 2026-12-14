### Implementation of Qwen3 dense (non-moe) models

import torch
import torch.nn as nn


QWEN3_CONFIG_0_6_B = {
    "attn_bias": False,
    "d_model": 1024,  # embedding dimension of the model
    "num_q_heads": 16,
    "num_kv_heads": 8,
    "head_dim": 128,  # this could also be set as None, the model will infer it from d_model & num_q_heads
    "intermediate_dim": 3072,  # Size of intermediate / hidden dim in MLP
    "num_layers": 28,
    "max_context_length": 40960,
    "rope_base": 1000000,
    "tie_head_to_embedding_layer": True,
    "dtype": torch.bfloat16,
    "vocab_size": 151936,
    "qk_norm": True,
}


class Qwen3RMSNorm(nn.Module):
    def __init__(self, normalized_size, eps=1e-6):
        super().__init__()

        self.scale = nn.Parameter(torch.ones(normalized_size))
        self.eps = eps

    def forward(self, x):

        input_dtype = x.dtype
        x = x.to(torch.float32)

        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x / torch.sqrt(variance + self.eps) * self.scale
        x = x.to(input_dtype)

        return x


def silu_act_fn(x):

    # x: (..., intermediate_dim)

    return x * torch.sigmoid(x)


class Qwen3MLP(nn.Module):   # SwiGLU-MLP
    def __init__(self, config):
        super().__init__()

        d_model = config["d_model"]
        intermediate_dim = config["intermediate_dim"]
        dtype = config["dtype"]
        self.up_proj_gate = nn.Linear(d_model, intermediate_dim, bias=False, dtype=dtype)     # up_proj gated unit
        self.up_proj_linear = nn.Linear(d_model, intermediate_dim, bias=False, dtype=dtype)   # up_proj linear unit
        self.down_proj = nn.Linear(intermediate_dim, d_model, bias=False, dtype=dtype)        # down_proj: output unit

    def forward(self, x):

        # x: (..., d_model)

        x = silu_act_fn(self.up_proj_gate(x)) * self.up_proj_linear(x)  # --> (..., intermediate_dim)
        x = self.down_proj(x)  # --> (..., d_model)

        return x


### Functions for Rotary Positional Embedding

def rope_inv_freq(head_dim, rope_base):

    indices = torch.arange(head_dim // 2, dtype = torch.float32)  # each index represent a pair of features along the head_dim
    inv_freq = rope_base ** (-2 * indices / head_dim)  # --> (head_dim//2,)

    return inv_freq


def compute_rope_parameters(inv_freq, position_ids, dtype = torch.float32):

    ### inv_freq: (head_dim//2,),   position_ids: (seq_len,)

    position_ids = position_ids.unsqueeze(dim=1).to(inv_freq.dtype)  # --> (seq_len, 1)
    inv_freq = inv_freq.unsqueeze(dim=0)  # --> (1, head_dim//2)
    angles = position_ids @ inv_freq      # --> (seq_len, head_dim//2)

    cos = torch.cos(angles).to(dtype)     # --> (seq_len, head_dim//2)
    sin = torch.sin(angles).to(dtype)     # --> (seq_len, head_dim//2)

    return cos, sin


def apply_rope_pos_embedding(x, inv_freq, position_ids):

    # x: (..., seq_len, head_dim),   positions: (seq_len,),   inv_freq: (head_dim//2,)

    x1, x2 = torch.chunk(x, 2, dim=-1)  # first half & second half;   x1 & x2 --> (..., seq_len, head_dim//2)
    cos, sin = compute_rope_parameters(inv_freq, position_ids, x.dtype)   # cos & sin --> (seq_len, head_dim//2)

    ### rotation angles:
    # x_(pos, i)_r     = x_(pos, i) * cos(theta_(pos, i)) - x_(pos, i+d/2) * sin(theta_(pos, i))
    # x_(pos, i+d/2)_r = x_(pos, i) * sin(theta_(pos, i)) - x_(pos, i+d/2) * cos(theta_(pos, i))
    # or using x1 & x2 notation:
    # x_(pos, i)_r     = x1_(pos, i) * cos(theta_(pos, i)) - x2_(pos, i) * sin(theta_(pos, i))
    # x_(pos, i+d/2)_r = x1_(pos, i) * sin(theta_(pos, i)) - x2_(pos, i) * cos(theta_(pos, i))

    x1_r = x1 * cos - x2 * sin  # x1 after applying rope (the first half of the rotated tensor)
    x2_r = x1 * sin + x2 * cos  # x2 after applying rope (the second half of the rotated tensor)

    return torch.cat((x1_r, x2_r), dim=-1)  # --> (..., seq_len, head_dim)


def attention_mask(seq_len):

    ### start the mask with tensor of all ones
    attention_mask = torch.ones((seq_len, seq_len))  # --> (seq_len, seq_len)
    ### update mask for causal: 'j <= i'
    attention_mask = torch.tril(attention_mask, diagonal=0)  # mask all values above the main diagonal

    return attention_mask.to(torch.bool)  # --> (seq_len, seq_len)


class Qwen3Attention(nn.Module):
    """Grouped-Query Attention"""

    def __init__(self, config):
        super().__init__()

        self.d_model = config["d_model"]
        self.num_q_heads = config["num_q_heads"]
        self.num_kv_heads = config["num_kv_heads"]
        self.head_dim = config["head_dim"]
        self.qk_norm = config["qk_norm"]
        self.dtype = config["dtype"]

        assert self.num_q_heads % self.num_kv_heads == 0, "number of query heads should be divisible by number of kv heads"

        if self.head_dim is None:
            assert self.d_model % self.num_q_heads == 0, "d_model should be divisible by num_q_heads"
            self.head_dim = self.d_model // self.num_q_heads

        self.query_proj = nn.Linear(
            self.d_model, self.num_q_heads * self.head_dim, bias=config["attn_bias"], dtype=self.dtype
        )
        self.key_proj = nn.Linear(
            self.d_model, self.num_kv_heads * self.head_dim, bias=config["attn_bias"], dtype=self.dtype
        )
        self.value_proj = nn.Linear(
            self.d_model, self.num_kv_heads * self.head_dim, bias=config["attn_bias"], dtype=self.dtype
        )
        self.out_proj = nn.Linear(
            self.num_q_heads * self.head_dim, self.d_model, bias=config["attn_bias"], dtype=self.dtype
        )

        self.query_norm = Qwen3RMSNorm(self.head_dim) if self.qk_norm else None
        self.key_norm = Qwen3RMSNorm(self.head_dim) if self.qk_norm else None

    def forward(self, hidden_states, inv_freq):

        ### hidden_states: (batch_size, seq_len, d_model)

        batch_size, seq_len, _ = hidden_states.shape

        ### project hidden_states to query, key & value tensors and reshape
        queries = self.query_proj(hidden_states)  # --> (batch_size, seq_len, num_q_heads * head_dim)
        keys =    self.key_proj(hidden_states)    # --> (batch_size, seq_len, num_kv_heads * head_dim)
        values =  self.value_proj(hidden_states)  # --> (batch_size, seq_len, num_kv_heads * head_dim)
        queries = queries.reshape(batch_size, seq_len, self.num_q_heads, self.head_dim)  # --> (batch_size, seq_len, num_q_heads, head_dim)
        keys =    keys.reshape(batch_size, seq_len, self.num_kv_heads, self.head_dim)    # --> (batch_size, seq_len, num_kv_heads, head_dim)
        values =  values.reshape(batch_size, seq_len, self.num_kv_heads, self.head_dim)  # --> (batch_size, seq_len, num_kv_heads, head_dim)
        queries = queries.transpose(1, 2)  # --> (batch_size, num_q_heads, seq_len, head_dim)
        keys =    keys.transpose(1, 2)     # --> (batch_size, num_kv_heads, seq_len, head_dim)
        values =  values.transpose(1, 2)   # --> (batch_size, num_kv_heads, seq_len, head_dim)

        if self.qk_norm:
            queries = self.query_norm(queries)
            keys = self.key_norm(keys)

        ### apply rope positional encoding by rotating q & k vectors
        position_ids = torch.arange(seq_len).to(hidden_states.device)
        queries = apply_rope_pos_embedding(queries, inv_freq, position_ids)
        keys = apply_rope_pos_embedding(keys, inv_freq, position_ids)

        ### repeat k & v head 'num_q_heads // num_kv_heads' times along the head dimension
        query_group_size = self.num_q_heads // self.num_kv_heads  # number of query heads per each kv head
        keys = torch.repeat_interleave(keys, query_group_size, dim=1)      # --> (batch_size, num_q_heads, seq_len, head_dim)
        values = torch.repeat_interleave(values, query_group_size, dim=1)  # --> (batch_size, num_q_heads, seq_len, head_dim)

        ### calculate attention scores
        attn_scores = (queries @ keys.transpose(-2, -1)) / self.head_dim ** 0.5  # --> (batch_size, num_q_heads, seq_len, seq_len)

        ### apply attention mask
        attn_mask = attention_mask(seq_len).to(hidden_states.device)  # --> (seq_len, seq_len);   True when allowed to attend

        attn_mask_neg_infinity = torch.where(attn_mask == False, float('-inf'), 0).to(attn_scores.dtype)  # --> (seq_len, seq_len); -inf for positions not allowed & 0 for positions allowed
        attn_scores = attn_scores + attn_mask_neg_infinity[None, None, :, :]  # --> (batch_size, num_q_heads, seq_len, seq_len);   positions not allowed are -inf, all other positions preserve their scores

        ### calculate attention weights
        attn_weights = torch.softmax(attn_scores, dim=-1)  # --> (batch_size, num_q_heads, seq_len, seq_len)

        hidden_states = attn_weights @ values  # --> (batch_size, num_q_heads, seq_len, head_dim)
        hidden_states = hidden_states.transpose(1, 2)  # --> (batch_size, seq_len, num_q_heads, head_dim)
        hidden_states = hidden_states.reshape(batch_size, seq_len, self.num_q_heads * self.head_dim)  # --> (batch_size, seq_len, num_q_heads * head_dim) = (batch_size, seq_len, d_model)

        ### apply final 'out' projection
        hidden_states = self.out_proj(hidden_states)  # --> (batch_size, seq_len, d_model)

        return hidden_states   # contextualized hidden states


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.d_model = config['d_model']  # int

        ### instantiate pre-attention normalization layer
        self.pre_attn_norm = Qwen3RMSNorm(self.d_model)

        ### instantiate attention layer
        self.attn = Qwen3Attention(config)

        ### instantiate post-attention normalization layer
        self.post_attn_norm = Qwen3RMSNorm(self.d_model)

        ### instantiate MLP layer
        self.mlp = Qwen3MLP(config)

    def forward(self, hidden_states, inv_freq):

        ### pass through pre_attn_norm --> attention layer, and add residual
        hidden_states = self.attn(self.pre_attn_norm(hidden_states), inv_freq) + hidden_states

        ### pass through post_attn_norm --> MLP layer, and add residual
        hidden_states = self.mlp(self.post_attn_norm(hidden_states)) + hidden_states

        return hidden_states


class Qwen3Model(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.d_model = config['d_model']
        self.num_layers = config['num_layers']
        self.num_q_heads = config['num_q_heads']
        self.head_dim = config['head_dim']   # int or None
        self.vocab_size = config['vocab_size']
        self.rope_base = config['rope_base']
        self.dtype = config["dtype"]

        self.config = config

        self.token_embeds = nn.Embedding(self.vocab_size, self.d_model, dtype = self.dtype)  # token embedding layer

        ### instantiate transformer blocks
        self.decoder_layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(self.num_layers)])

        self.final_norm = Qwen3RMSNorm(self.d_model)

        ### register inv_freq as a non-persistent buffer for rope
        if self.head_dim is None:
            assert self.d_model % self.num_q_heads == 0, "d_model should be divisible by num_q_heads"
            self.head_dim = self.d_model // self.num_q_heads
        self.inv_freq = nn.Buffer(rope_inv_freq(self.head_dim, self.rope_base), persistent=False)

    def set_rope(self, inv_freq):

        self.inv_freq = inv_freq

    def forward(self, input_ids):

        ### input_ids: (batch_size, seq_len);   indices of tokenized text

        _, seq_len = input_ids.shape

        input_embeds = self.token_embeds(input_ids)   # --> (batch_size, seq_len, d_model)
        hidden_states = input_embeds

        ### pass the input token embeddings through all the transformer blocks
        for decoder_layer in self.decoder_layers:
            hidden_states = decoder_layer(hidden_states, self.inv_freq)   # --> (batch_size, seq_len, d_model)

        hidden_states = self.final_norm(hidden_states)   # --> (batch_size, seq_len, d_model)

        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.d_model = config["d_model"]
        self.vocab_size = config["vocab_size"]
        self.dtype = config["dtype"]
        self.tie_head_to_embedding_layer = config["tie_head_to_embedding_layer"]

        self.model = Qwen3Model(config)

        self.out_head = nn.Linear(self.d_model, self.vocab_size, bias=False, dtype=self.dtype)  # final output projection layer
        if self.tie_head_to_embedding_layer:
            self.out_head.weight = self.model.token_embeds.weight

        ### initialize weights with mean=0 & std=0.02, and zero biases
        with torch.no_grad():
            self.model.token_embeds.weight.normal_(mean=0.0, std=0.02)

            for module in self.model.decoder_layers.modules():  # traverse the entire modules recursively
                if isinstance(module, nn.Linear) or isinstance(module, nn.Embedding):
                    module.weight.normal_(mean=0.0, std=0.02)
                    if module.bias is not None:
                        module.bias.zero_()

            if not self.tie_head_to_embedding_layer:   # if output head is not tied to token embeddings layer
                self.out_head.weight.normal_(mean=0.0, std=0.02)

    def forward(self, input_ids):

        hidden_states = self.model(input_ids)                  # --> (batch_size, seq_len, d_model)

        logits = self.out_head(hidden_states).to(self.dtype)   # --> (batch_size, seq_len, vocab_size)

        return logits





