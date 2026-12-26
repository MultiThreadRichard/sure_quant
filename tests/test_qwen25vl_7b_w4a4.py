"""No model construction, weight loading, CUDA calls or calibration in these unit tests."""
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from qwen25vl_quant import calibration_7b as joint

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from qwen25vl_quant import eval_7b_w4a4 as runner
from qwen25vl_quant import compare_7b_w4a4 as compare


def args_for(path, *extra):
    return runner.parse_args(['grid_crest_ls', '--wiki', str(path/'wiki.parquet'),
                              '--mme-dir', str(path/'mme'), '--output', str(path/'results'),
                              '--model-dir', str(path), '--flickr-dir', str(path), *extra])


def fixture_files(root):
    (root/'config.json').write_text(json.dumps(dict(model_type='qwen2_5_vl',
        text_config=dict(hidden_size=3584, num_hidden_layers=28), vision_config=dict(depth=32))))
    (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'k': 'mock.shard'}}))
    (root/'mock.shard').touch()
    (root/'mme').mkdir()
    image = io.BytesIO()
    Image.new('RGB', (3, 4)).save(image, format='PNG')
    row = {'image': {'bytes': image.getvalue()}, 'caption': ['first', 'second']}
    pq.write_table(pa.Table.from_pylist([row]), root/runner.common.CALIB_SPLIT[0])
    pq.write_table(pa.table({'text': ['mock']}), root/'wiki.parquet')
    pq.write_table(pa.Table.from_pylist([dict(image=row['image'], question='Q?', answer='Yes',
                                              category='count', question_id='1')]), root/'mme'/'test-mini.parquet')


def test_defaults_and_isolation(tmp_path):
    full = args_for(tmp_path)
    smoke = args_for(tmp_path, '--smoke')
    assert (full.cal_images, full.steps, full.capacity) == (128, 25, 128)
    assert (smoke.cal_images, smoke.steps, smoke.capacity) == (1, 1, 16)
    assert smoke.output == full.output/'smoke'
    assert sum(runner.COUNTS.values()) == 358


@pytest.mark.parametrize('extra', [('--cal-images', '129'), ('--steps', '0'), ('--capacity', '-1')])
def test_invalid_options(tmp_path, extra):
    with pytest.raises(SystemExit):
        args_for(tmp_path, *extra)


def test_preflight_and_caption(tmp_path, monkeypatch):
    fixture_files(tmp_path)
    args = args_for(tmp_path, '--smoke')
    assert runner.check_inputs(args) == [tmp_path/'mme'/'test-mini.parquet']
    builder = Mock(return_value=({'input_ids': 'mock'}, 1))
    monkeypatch.setattr(runner.common, 'build_inputs', builder)
    assert list(runner.calibration_inputs(None, args)) == [{'input_ids': 'mock'}]
    _, image, caption, device = builder.call_args.args
    assert image.size == (448, 448) and caption == 'first' and device == 'cuda:0'
    with pytest.raises(ValueError, match='WikiText'):
        runner.check_inputs(args_for(tmp_path, '--cal-images', '1'))
    (tmp_path/'mock.shard').unlink()
    with pytest.raises(FileNotFoundError):
        runner.check_inputs(args)
    (tmp_path/'config.json').write_text('{"model_type":"qwen2_5_vl","hidden_size":2048}')
    with pytest.raises(ValueError, match='7B'):
        runner.check_inputs(args)


def test_mac_refused_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.sys, 'platform', 'darwin')
    loader = Mock()
    monkeypatch.setattr(runner.common, 'load_model_fp16', loader)
    with pytest.raises(RuntimeError, match='Linux CUDA'):
        runner.run(args_for(tmp_path, '--smoke'))
    loader.assert_not_called()


@pytest.mark.parametrize("method", runner.METHODS)
def test_smoke_dispatch_with_stubs(tmp_path, monkeypatch, method):
    fixture_files(tmp_path)
    args = args_for(tmp_path, '--smoke')
    args.method = method
    labels = {'language': torch.tensor([0, 1])}
    monkeypatch.setattr(runner, 'capture', Mock(return_value=([], {}, labels, 'same')))
    shared = Mock(return_value=runner.COUNTS)
    monkeypatch.setattr(runner, 'quantize_joint', shared)
    monkeypatch.setattr(runner.sys, 'platform', 'linux')
    monkeypatch.setattr(runner.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(runner.torch.cuda, 'set_device', Mock())
    monkeypatch.setattr(runner.torch, 'manual_seed', Mock())
    proc = Mock()
    proc.tokenizer.return_value.input_ids = [runner.torch.arange(90)]
    loader = Mock(return_value=(Mock(), proc))
    monkeypatch.setattr(runner.common, 'load_model_fp16', loader)
    quant = Mock(return_value=runner.COUNTS)
    monkeypatch.setattr(runner, 'quantize', quant)
    monkeypatch.setattr(runner, 'find_vision_root', Mock())
    monkeypatch.setattr(runner, 'assert_vision_mlp_pads_zero', Mock())
    monkeypatch.setattr(runner, 'perplexity', lambda _, ids: dict(ppl=1., tokens=len(ids)-1))
    monkeypatch.setattr(runner, 'predict_batch', Mock(return_value=['Yes']))
    runner.run(args)
    loader.assert_called_once_with('cuda:0', model_dir=tmp_path, local_files_only=True)
    if method in joint.JOINT:
        quant.assert_not_called()
        shared.assert_called_once()
    else:
        shared.assert_not_called()
        cfg = quant.call_args.args[2]
        assert cfg.num_bits == 4 and cfg.dk_loss_type == args.method
        assert quant.call_args.kwargs == dict(activations={}, expected_counts=runner.COUNTS)
    data = json.loads((args.output/f'{method}.json').read_text())
    assert data['rows']['language'] == [1, 1] and data['calibration_sha256'] == 'same'
    assert data['smoke'] and data['tokens'] == 63 and 'mme' not in data


def test_compare_rejects_smoke(tmp_path):
    (tmp_path/'legacy.json').write_text('{"method":"legacy","smoke":true}')
    with pytest.raises(ValueError, match='complete 7B'):
        compare.summarize(tmp_path)


def test_full_comparison_and_protocol_guard(tmp_path, monkeypatch):
    reports = {}
    for i, method in enumerate(compare.METHODS):
        reports[method] = dict(method=method, smoke=False, counts=runner.COUNTS,
                               cal_images=128, capacity=128, flickr_dir='f', wiki='w', mme_dir='m',
                               calibration_sha256='same', wiki_ids_sha256='wiki', rows={}, learning_rate=.005,
                               ppl=15-i, mme=dict(perception=100+i, cognition=50, total=150+i))
        (tmp_path/f'{method}.json').write_text(json.dumps(reports[method]))
    paired = Mock(return_value={'draws': 10000})
    monkeypatch.setattr(compare, 'paired', paired)
    result = compare.summarize(tmp_path)
    assert paired.call_count == 15
    paired.assert_any_call(tmp_path, 'P+grid_crest', 'P')
    paired.assert_any_call(tmp_path, 'P', 'B')
    assert result['legacy']['total_delta_vs_legacy'] == 0
    assert result[compare.METHODS[-1]]['ppl_delta_vs_legacy'] == -5
    reports['grid_crest']['calibration_sha256'] = 'different'
    (tmp_path/'grid_crest.json').write_text(json.dumps(reports['grid_crest']))
    with pytest.raises(ValueError, match='mismatch'):
        compare.summarize(tmp_path)


def test_sampling_is_reproducible_and_excludes_chat_markers():
    c = joint.calibrate
    ids = [c.IM_START, 1, 2, *([c.IMAGE_PAD] * 8), c.VISION_END,
           20, 21, c.IM_END, c.IM_START, 3, 4, 22, 23, c.IM_END]
    plan = joint.select_rows([ids] * 3, 12)
    assert plan == joint.select_rows([ids] * 3, 12)
    assert plan != joint.select_rows([ids] * 3, 12, seed=123)
    for key in joint.COUNTS:
        assert sum(len(row[key]) for row in plan) == 12
    by_role = [[ids[i] for sample in plan for i, lab in sample['language'] if lab == role]
               for role in (0, 1)]
    assert by_role[0] == [c.IMAGE_PAD] * 6
    assert len(by_role[1]) == 6 and set(by_role[1]) <= {20, 21, 22, 23}
    with pytest.raises(ValueError):
        joint.select_rows([ids], 1)


@pytest.mark.parametrize('method,objective,mu,reg', [
    ('B', 'V0', 0, 0), ('P', 'V2', .1, 0), ('P+grid_crest', 'V2', .1, .5)])
def test_joint_objectives(method, objective, mu, reg):
    cfg = joint.joint_config(method, torch.tensor([0, 0, 1]), 'language')
    assert (cfg['objective'], cfg['mu'], cfg['reg_lambda']) == (objective, mu, reg)
    assert cfg['reg_type'] == ('grid_crest' if reg else 'none')
    assert cfg['w'] == [.5, .5] and cfg['n_vis'] == 2 and cfg['n_txt'] == 1
    for group in ['vision', 'merger']:
        v = joint.joint_config(method, torch.tensor([0]), group)
        assert v['w'] == [1, 0] and v['n_txt'] > 0
    with pytest.raises(ValueError):
        joint.joint_config(method, torch.tensor([0]), 'language')


def test_joint_padding_and_installation_with_stubs(monkeypatch):
    target = SimpleNamespace(group='vision', name='block.mlp.down_proj',
                             module=SimpleNamespace(weight=torch.ones(1, 3420)))
    fit = Mock(return_value=({'theta': torch.zeros(1)}, {'loss_last': 1.}))
    install = Mock(return_value=358)
    monkeypatch.setattr(joint.calibrate, 'optimize_linear', fit)
    monkeypatch.setattr(joint.fakequant, 'apply_rotations', install)
    args = SimpleNamespace(device='cuda:0', steps=25, method='P+grid_crest')
    joint.quantize_joint(None, [target], {target.name: torch.ones(2, 3420)},
                         {'vision': torch.zeros(2, dtype=torch.long)}, args)
    weight, acts = fit.call_args.args[:2]
    assert weight.shape[-1] == acts.shape[-1] == 3456
    assert not weight[:, 3420:].any() and not acts[:, 3420:].any()
    assert fit.call_args.kwargs == dict(steps=25, lr=.005)
    assert install.call_args.args[1][target.name]['pad'] == 3456


def test_fp16_capture_row_alignment_and_hook_cleanup(monkeypatch):
    # Stub the hook interface only. No model weights or quantization.
    c = joint.calibrate
    seq = [c.IM_START, 1, 2, c.IMAGE_PAD, c.IMAGE_PAD, c.VISION_END,
           20, c.IM_END, c.IM_START, 3, 4, 22, c.IM_END]
    inputs = [{'input_ids': torch.tensor([seq]), 'pixel_values': torch.ones(8, 2)}]
    targets = [SimpleNamespace(name=g, group=g, module=Mock()) for g in joint.COUNTS]
    monkeypatch.setattr(joint, 'COUNTS', {g: 1 for g in joint.COUNTS})
    monkeypatch.setattr(joint, 'iter_linear_targets', lambda *_: targets)

    def supply(**kwargs):
        assert kwargs['use_cache'] is False
        for t in targets:
            rows = dict(language=len(seq), vision=8, merger=2)[t.group]
            hook = t.module.register_forward_pre_hook.call_args.args[0]
            hook(None, (torch.arange(rows).reshape(1, -1, 1),))

    stub = Mock(device='cpu', dtype=torch.float16, side_effect=supply)
    _, acts, labels, digest = joint.capture(stub, inputs, 4)
    assert acts['language'].flatten().tolist() == [3, 4, 6, 11]
    assert labels['language'].tolist() == [0, 0, 1, 1]
    assert len(acts['vision']) == 4 and len(acts['merger']) == 2
    assert len(digest) == 64
    stub.side_effect = RuntimeError('forward failure')
    with pytest.raises(RuntimeError, match='forward failure'):
        joint.capture(stub, inputs, 4)
    for target in targets:
        assert target.module.register_forward_pre_hook.return_value.remove.call_count == 2
