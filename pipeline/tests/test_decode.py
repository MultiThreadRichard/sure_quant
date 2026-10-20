import pytest
import torch

from component.decode import generate_graphed, image_token_count, merged_prompt_length
from test_artifact_pipeline import _tiny_llava

IMAGE_TOKEN = 32000
EOS = 2
NEW_TOKENS = 12


def _inputs(device, placeholders=576):
    ids = [1, 5, *([IMAGE_TOKEN] * placeholders), 7, 8]
    torch.manual_seed(11)
    pixel_values = torch.randn(1, 3, 336, 336, device=device, dtype=torch.float16)
    return {"input_ids": torch.tensor([ids], device=device), "pixel_values": pixel_values}


@pytest.fixture(scope="module")
def tiny(gpu):
    return _tiny_llava(gpu)


def test_merged_prompt_length_expands_single_placeholder(tiny):
    expanded = image_token_count(tiny.config)
    unexpanded = _inputs("cpu", placeholders=1)["input_ids"]
    full = _inputs("cpu", placeholders=expanded)["input_ids"]
    assert merged_prompt_length(tiny.config, unexpanded) == full.shape[1]
    assert merged_prompt_length(tiny.config, full) == full.shape[1]


def test_graph_decode_matches_eager_static_cache(tiny, gpu):
    inputs = _inputs(gpu)
    with torch.inference_mode():
        graphed = generate_graphed(
            tiny, inputs, max_new_tokens=NEW_TOKENS, eos_token_id=EOS, suppress_eos=True, use_graph=True
        )
        eager = generate_graphed(
            tiny, inputs, max_new_tokens=NEW_TOKENS, eos_token_id=EOS, suppress_eos=True, use_graph=False
        )
    assert graphed.shape == (1, NEW_TOKENS)
    assert torch.equal(graphed, eager)


def test_static_cache_decode_matches_generate(tiny, gpu):
    inputs = _inputs(gpu)
    input_len = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        generated = tiny.generate(
            **inputs,
            max_new_tokens=NEW_TOKENS,
            min_new_tokens=NEW_TOKENS,
            do_sample=False,
            pad_token_id=EOS,
        )
        got = generate_graphed(
            tiny, inputs, max_new_tokens=NEW_TOKENS, eos_token_id=EOS, suppress_eos=True
        )
    assert torch.equal(got, generated[:, input_len:])


def test_natural_stop_truncates_at_first_eos(tiny, gpu):
    inputs = _inputs(gpu)
    with torch.inference_mode():
        free = generate_graphed(
            tiny, inputs, max_new_tokens=NEW_TOKENS, eos_token_id=None, suppress_eos=False
        )[0].tolist()
        eos = free[3]
        stopped = generate_graphed(
            tiny, inputs, max_new_tokens=NEW_TOKENS, eos_token_id=eos, suppress_eos=False
        )[0].tolist()
    cut = free.index(eos) + 1
    assert stopped == free[:cut]
    assert stopped[-1] == eos
