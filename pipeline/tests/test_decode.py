import pytest
import torch

from component.decode import (
    generate_graphed_llava,
    generate_graphed_qwen25vl,
    llava_image_token_count,
    llava_merged_prompt_length,
)
from test_artifact_pipeline import _tiny_llava

IMAGE_TOKEN = 32000
EOS = 2
NEW_TOKENS = 12

QWEN_IMAGE_TOKEN = 200
QWEN_GRID = (1, 4, 4)


def _llava_inputs(device, placeholders=576):
    ids = [1, 5, *([IMAGE_TOKEN] * placeholders), 7, 8]
    torch.manual_seed(11)
    pixel_values = torch.randn(1, 3, 336, 336, device=device, dtype=torch.float16)
    return {"input_ids": torch.tensor([ids], device=device), "pixel_values": pixel_values}


def _qwen_inputs(device):
    merged = QWEN_GRID[1] * QWEN_GRID[2] // 4
    ids = [1, 5, 201, *([QWEN_IMAGE_TOKEN] * merged), 202, 7, 8]
    torch.manual_seed(11)
    pixel_values = torch.randn(QWEN_GRID[0] * QWEN_GRID[1] * QWEN_GRID[2], 3 * 2 * 14 * 14, device=device, dtype=torch.float16)
    return {
        "input_ids": torch.tensor([ids], device=device),
        "pixel_values": pixel_values,
        "image_grid_thw": torch.tensor([QWEN_GRID], device=device),
    }


def _tiny_qwen25vl(device):
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    config = Qwen2_5_VLConfig(
        vision_config=dict(
            depth=2,
            hidden_size=64,
            intermediate_size=128,
            num_heads=4,
            out_hidden_size=128,
            patch_size=14,
            spatial_merge_size=2,
            temporal_patch_size=2,
            in_chans=3,
            fullatt_block_indexes=[0, 1],
        ),
        text_config=dict(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=256,
            max_position_embeddings=1024,
            rope_scaling={"type": "mrope", "mrope_section": [4, 6, 6]},
        ),
        image_token_id=QWEN_IMAGE_TOKEN,
        video_token_id=203,
        vision_start_token_id=201,
        vision_end_token_id=202,
    )
    return Qwen2_5_VLForConditionalGeneration(config).to(device=device, dtype=torch.float16).eval()


@pytest.fixture(scope="module")
def llava_case(gpu):
    return _tiny_llava(gpu), _llava_inputs(gpu), generate_graphed_llava


@pytest.fixture(scope="module")
def qwen25vl_case(gpu):
    return _tiny_qwen25vl(gpu), _qwen_inputs(gpu), generate_graphed_qwen25vl


@pytest.fixture(params=["llava", "qwen25vl"])
def case(request):
    return request.getfixturevalue(f"{request.param}_case")


def test_llava_merged_prompt_length_expands_single_placeholder(llava_case):
    model, _, _ = llava_case
    expanded = llava_image_token_count(model.config)
    unexpanded = _llava_inputs("cpu", placeholders=1)["input_ids"]
    full = _llava_inputs("cpu", placeholders=expanded)["input_ids"]
    assert llava_merged_prompt_length(model.config, unexpanded) == full.shape[1]
    assert llava_merged_prompt_length(model.config, full) == full.shape[1]


def test_graph_decode_matches_eager_static_cache(case):
    model, inputs, decode = case
    with torch.inference_mode():
        graphed = decode(model, inputs, max_new_tokens=NEW_TOKENS, eos_token_id=EOS, suppress_eos=True, use_graph=True)
        eager = decode(model, inputs, max_new_tokens=NEW_TOKENS, eos_token_id=EOS, suppress_eos=True, use_graph=False)
    assert graphed.shape == (1, NEW_TOKENS)
    assert torch.equal(graphed, eager)


def test_static_cache_decode_matches_generate(case):
    model, inputs, decode = case
    input_len = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=NEW_TOKENS,
            min_new_tokens=NEW_TOKENS,
            do_sample=False,
            pad_token_id=EOS,
        )
        got = decode(model, inputs, max_new_tokens=NEW_TOKENS, eos_token_id=EOS, suppress_eos=True)
    assert torch.equal(got, generated[:, input_len:])


def test_natural_stop_truncates_at_first_eos(case):
    model, inputs, decode = case
    with torch.inference_mode():
        free = decode(model, inputs, max_new_tokens=NEW_TOKENS, eos_token_id=None, suppress_eos=False)[0].tolist()
        eos = free[3]
        stopped = decode(model, inputs, max_new_tokens=NEW_TOKENS, eos_token_id=eos, suppress_eos=False)[0].tolist()
    cut = free.index(eos) + 1
    assert stopped == free[:cut]
    assert stopped[-1] == eos
