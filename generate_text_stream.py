from qwen3_model import *

from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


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
    "dtype": torch.float32,
    "vocab_size": 151936,
    "qk_norm": True,
}

MODEL_HF_REPO_ID = "Qwen/Qwen3-0.6B"  # used for loading pretrained weights and tokenizer
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def create_model_and_load_pretrained_weights():
    model = Qwen3ForCausalLM(QWEN3_CONFIG_0_6_B)

    ### Download the safetensors pretrained weights file from Hugging-Face
    weights_file_path = hf_hub_download(
        repo_id=MODEL_HF_REPO_ID,
        filename="model.safetensors"
    )

    ### Get Qwen-3 pretrained weights
    weights_state_dict = load_file(weights_file_path)

    ### rename state dictionary keys to match layer names
    weights_state_dict_r = {}
    for layer_name, tensor in weights_state_dict.items():
        layer_name = layer_name.replace(".embed_tokens.", ".token_embeds.")
        layer_name = layer_name.replace(".layers.", ".decoder_layers.")
        layer_name = layer_name.replace(".self_attn.", ".attn.")
        layer_name = layer_name.replace(".q_proj.", ".query_proj.")
        layer_name = layer_name.replace(".k_proj.", ".key_proj.")
        layer_name = layer_name.replace(".v_proj.", ".value_proj.")
        layer_name = layer_name.replace(".o_proj.", ".out_proj.")
        layer_name = layer_name.replace(".q_norm.weight", ".query_norm.scale")
        layer_name = layer_name.replace(".k_norm.weight", ".key_norm.scale")
        layer_name = layer_name.replace(".gate_proj.", ".up_proj_gate.")
        layer_name = layer_name.replace(".up_proj.", ".up_proj_linear.")
        layer_name = layer_name.replace(".down_proj.", ".down_proj.")
        layer_name = layer_name.replace(".input_layernorm.weight", ".pre_attn_norm.scale")
        layer_name = layer_name.replace(".post_attention_layernorm.weight", ".post_attn_norm.scale")
        layer_name = layer_name.replace(".norm.weight", ".final_norm.scale")
        layer_name = layer_name.replace("lm_head.", "out_head.")
        weights_state_dict_r[layer_name] = tensor.to(QWEN3_CONFIG_0_6_B["dtype"])

    model.load_state_dict(weights_state_dict_r, strict=False, assign=True)

    return model.to(DEVICE)


def load_qwen3_tokenizer_from_hf():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_HF_REPO_ID)

    return tokenizer


def stream_tokens(model, input_token_ids, max_new_tokens, eos_token_id, stop_token_ids=None):
    ### input_token_ids: (batch_size, seq_len, vocab_size)
    ### stop_token_ids: a list of stop tokens that can be used to end text generation
    model.eval()
    with torch.no_grad():

        for _ in range(max_new_tokens):

            logits = model(input_token_ids)  # --> (batch_size, seq_len, vocab_size)
            logits = logits[:, -1, :]  # --> (batch_size, 1, vocab_size)
            next_token = torch.argmax(logits, dim=-1, keepdim=True)  # --> (batch_size, 1, 1)

            if next_token is not None and next_token in stop_token_ids:
                break
            if next_token == eos_token_id:
                break

            yield next_token

            input_token_ids = torch.cat([input_token_ids, next_token], dim=1)  # --> (batch_size, new_seq_len, vocab_size)


# WILL BE UPDATED TO MULTI-TURN CHAT CONVERSATION
def qwen3_chat_stream_single_turn(model, tokenizer, prompt, system_prompt=None, max_new_tokens=500, stream=True):
    if max_new_tokens == 0:
        return ""

    ### Create a messages list for input to the tokenizer
    if system_prompt is None:
        messages = [
            {"role": "user", "content": prompt}
        ]
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]

    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=True)
    input_token_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(DEVICE)

    eos_token_id = tokenizer.eos_token_id

    assistant_response = ''
    for token_id in stream_tokens(model, input_token_ids, max_new_tokens, eos_token_id, stop_token_ids=[]):
        ### token_id: (batch_size=1, 1, 1)
        token_id = token_id[0]
        token = tokenizer.decode(token_id)
        if stream == True:
            print(token, end="", flush=True)
        assistant_response += token

    return assistant_response


def main():

    tokenizer = load_qwen3_tokenizer_from_hf()
    model = create_model_and_load_pretrained_weights()

    prompt = "Give me a short introduction to large language models."

    qwen3_chat_stream_single_turn(model, tokenizer, prompt, system_prompt=None, max_new_tokens=500, stream=True)


if __name__ == "__main__":
    main()
