"""Greedy decoding over a static KV cache, with each single-token step replayed as a CUDA graph.

Each arch has its own entry point because the prefill call and the decode-step position ids differ:
LLaVA expands image placeholders from pixel_values, Qwen2.5-VL needs image_grid_thw and offsets decode
positions by rope_deltas. Both share _greedy_graph_decode for the capture and replay loop.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from transformers import StaticCache


def llava_image_token_count(config) -> int:
    side = config.vision_config.image_size // config.vision_config.patch_size
    return side * side + (1 if config.vision_feature_select_strategy == "full" else 0)


def llava_merged_prompt_length(config, input_ids: torch.Tensor) -> int:
    """Sequence length after LLaVA swaps image placeholders for vision features."""
    placeholders = int((input_ids == config.image_token_index).sum())
    if placeholders == 1:  # unexpanded processor output: one <image> token stands for all patches
        return input_ids.shape[1] - 1 + llava_image_token_count(config)
    return input_ids.shape[1]


def _greedy_graph_decode(
    first_logits: torch.Tensor,
    prompt_len: int,
    step: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    device: torch.device,
    max_new_tokens: int,
    eos_token_id: int | None,
    suppress_eos: bool,
    use_graph: bool,
) -> torch.Tensor:
    """step(tokens [1, 1], positions [1]) -> logits [1, 1, V], must read only the tensors it is given."""

    def pick(logits: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        if suppress_eos and eos_token_id is not None:
            logits[:, eos_token_id] = float("-inf")
        return logits.argmax(dim=-1)

    next_tok = pick(first_logits)
    generated = [next_tok]
    if max_new_tokens == 1:
        return torch.stack(generated, dim=1)

    static_tok = torch.zeros((1, 1), dtype=torch.long, device=device)
    static_pos = torch.zeros((1,), dtype=torch.long, device=device)
    static_tok.copy_(next_tok.view(1, 1))
    static_pos.fill_(prompt_len)
    if use_graph:
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(2):  # warm-up; writes slot prompt_len, which the first replay rewrites
                step(static_tok, static_pos)
        torch.cuda.current_stream(device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_logits = step(static_tok, static_pos)

        def decode_logits() -> torch.Tensor:
            graph.replay()
            return static_logits
    else:

        def decode_logits() -> torch.Tensor:
            return step(static_tok, static_pos)

    for i in range(1, max_new_tokens):
        if not suppress_eos and eos_token_id is not None and int(next_tok) == eos_token_id:
            break
        static_tok.copy_(next_tok.view(1, 1))
        static_pos.fill_(prompt_len + i - 1)
        next_tok = pick(decode_logits()[:, -1])
        generated.append(next_tok)

    return torch.stack(generated, dim=1)


@torch.inference_mode()
def generate_graphed_llava(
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
    prompt_len = llava_merged_prompt_length(config, inputs["input_ids"])
    cache = StaticCache(
        config=config.text_config,
        max_batch_size=1,
        max_cache_len=prompt_len + max_new_tokens,
        device=device,
        dtype=dtype,
    )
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
    language_model = model.language_model

    def step(tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden = language_model(
            input_ids=tokens,
            past_key_values=cache,
            use_cache=True,
            cache_position=positions,
        ).last_hidden_state
        return model.lm_head(hidden)

    return _greedy_graph_decode(
        prefill.logits[:, -1],
        prompt_len,
        step,
        device=device,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
        suppress_eos=suppress_eos,
        use_graph=use_graph,
    )


@torch.inference_mode()
def generate_graphed_qwen25vl(
    model,
    inputs,
    *,
    max_new_tokens: int,
    eos_token_id: int | None,
    suppress_eos: bool,
    use_graph: bool = True,
) -> torch.Tensor:
    """Same contract as generate_graphed_llava; inputs are processor outputs with image_grid_thw.

    Processor output already holds one image pad per merged patch, so the prompt length is the input length.
    """
    config = model.config
    device = inputs["input_ids"].device
    dtype = model.get_input_embeddings().weight.dtype
    prompt_len = inputs["input_ids"].shape[1]
    cache = StaticCache(
        config=config.text_config,
        max_batch_size=1,
        max_cache_len=prompt_len + max_new_tokens,
        device=device,
        dtype=dtype,
    )
    prefill = model(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        image_grid_thw=inputs["image_grid_thw"],
        past_key_values=cache,
        use_cache=True,
        cache_position=torch.arange(prompt_len, device=device),
        logits_to_keep=1,
    )
    if cache.get_seq_length() != prompt_len:
        raise RuntimeError(f"prompt filled {cache.get_seq_length()} cache slots, expected {prompt_len}")
    rope_delta = model.model.rope_deltas.reshape(1)
    text_model = model.model.language_model

    def step(tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        position_ids = (positions + rope_delta).view(1, 1, 1).expand(3, 1, 1)
        hidden = text_model(
            input_ids=tokens,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            cache_position=positions,
        ).last_hidden_state
        return model.lm_head(hidden)

    return _greedy_graph_decode(
        prefill.logits[:, -1],
        prompt_len,
        step,
        device=device,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
        suppress_eos=suppress_eos,
        use_graph=use_graph,
    )
