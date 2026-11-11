"""Greedy decoding over a static KV cache, with each single-token step replayed as a CUDA graph."""

from __future__ import annotations

import torch
from transformers import StaticCache


def image_token_count(config) -> int:
    side = config.vision_config.image_size // config.vision_config.patch_size
    return side * side + (1 if config.vision_feature_select_strategy == "full" else 0)


def merged_prompt_length(config, input_ids: torch.Tensor) -> int:
    """Sequence length after LLaVA swaps image placeholders for vision features."""
    placeholders = int((input_ids == config.image_token_index).sum())
    if placeholders == 1:  # unexpanded processor output: one <image> token stands for all patches
        return input_ids.shape[1] - 1 + image_token_count(config)
    return input_ids.shape[1]


@torch.inference_mode()
def generate_graphed(
    model,
    inputs,
    *,
    max_new_tokens: int,
    eos_token_id: int | None,
    suppress_eos: bool,
    use_graph: bool = True,
) -> torch.Tensor:
    """Return generated token ids [1, T] (T <= max_new_tokens) without the prompt.

    suppress_eos=True masks EOS at every step (same as min_new_tokens=max_new_tokens in generate).
    use_graph=False runs the same static-cache loop eagerly, which is the reference for the graph.
    """
    config = model.config
    device = inputs["input_ids"].device
    dtype = model.get_input_embeddings().weight.dtype
    prompt_len = merged_prompt_length(config, inputs["input_ids"])
    cache = StaticCache(
        config=config.text_config,
        max_batch_size=1,
        max_cache_len=prompt_len + max_new_tokens,
        device=device,
        dtype=dtype,
    )

    def pick(logits: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        if suppress_eos and eos_token_id is not None:
            logits[:, eos_token_id] = float("-inf")
        return logits.argmax(dim=-1)

    prefill = model(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        past_key_values=cache,
        use_cache=True,
        cache_position=torch.arange(prompt_len, device=device),
        num_logits_to_keep=1,
    )
    if cache.get_seq_length() != prompt_len:
        raise RuntimeError(f"expanded prompt filled {cache.get_seq_length()} cache slots, expected {prompt_len}")
    next_tok = pick(prefill.logits[:, -1])
    del prefill

    generated = [next_tok]
    if max_new_tokens == 1:
        return torch.stack(generated, dim=1)

    static_tok = torch.zeros((1, 1), dtype=torch.long, device=device)
    static_pos = torch.zeros((1,), dtype=torch.long, device=device)
    language_model = model.language_model

    def step() -> torch.Tensor:
        return language_model(
            input_ids=static_tok,
            past_key_values=cache,
            use_cache=True,
            cache_position=static_pos,
        ).logits

    static_tok.copy_(next_tok.view(1, 1))
    static_pos.fill_(prompt_len)
    if use_graph:
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(2):  # warm-up; writes slot prompt_len, which the first replay rewrites
                step()
        torch.cuda.current_stream(device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_logits = step()

        def decode_logits() -> torch.Tensor:
            graph.replay()
            return static_logits
    else:
        decode_logits = step

    for i in range(1, max_new_tokens):
        if not suppress_eos and eos_token_id is not None and int(next_tok) == eos_token_id:
            break
        static_tok.copy_(next_tok.view(1, 1))
        static_pos.fill_(prompt_len + i - 1)
        next_tok = pick(decode_logits()[:, -1])
        generated.append(next_tok)

    return torch.stack(generated, dim=1)
