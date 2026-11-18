import ast
import copy
import json
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _load_helpers(relative_path, *names):
    source_path = Path(__file__).parents[1] / "verl" / relative_path
    module_ast = ast.parse(source_path.read_text())
    helper_nodes = [
        node
        for node in module_ast.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in helper_nodes} == set(names)
    module = ast.Module(body=helper_nodes, type_ignores=[])
    namespace = {"np": np, "copy": copy}
    exec(compile(module, str(source_path), "exec"), namespace)
    return [namespace[name] for name in names]


def _load_helper():
    (build_indices,) = _load_helpers("trainer/ppo/ray_trainer.py", "_build_per_prompt_balanced_indices")
    return build_indices


def test_per_prompt_validation_balancing_spreads_repeats_evenly_across_dp_ranks():
    build_indices = _load_helper()

    indices = build_indices(num_prompts=4, repeat_times=8, dp_size=4)

    assert indices == [
        0,
        1,
        8,
        9,
        16,
        17,
        24,
        25,
        2,
        3,
        10,
        11,
        18,
        19,
        26,
        27,
        4,
        5,
        12,
        13,
        20,
        21,
        28,
        29,
        6,
        7,
        14,
        15,
        22,
        23,
        30,
        31,
    ]


def test_per_prompt_validation_balancing_skips_when_repeats_do_not_divide_dp_size():
    build_indices = _load_helper()

    assert build_indices(num_prompts=4, repeat_times=6, dp_size=4) is None


def test_eight_dp_ranks_have_unique_request_coordinates_and_seeds_per_prompt():
    sample_indices, balance = _load_helpers(
        "trainer/ppo/ray_trainer.py", "_build_validation_sample_indices", "_build_per_prompt_balanced_indices"
    )
    _, request_params = _load_helpers(
        "workers/rollout/vllm_rollout/vllm_rollout_spmd.py",
        "_derive_validation_request_seed",
        "_build_validation_sampling_params",
    )
    n_prompts, n_samples, dp_size = 3, 32, 8
    prompt_rows = np.repeat(np.arange(n_prompts), n_samples)
    samples = sample_indices(n_prompts, n_samples)
    order = balance(n_prompts, n_samples, dp_size)
    assert len(order) == len(set(order)) == n_prompts * n_samples
    assert len(order) % dp_size == 0  # No synthetic padding requests.
    base_seed = 2**31 - 5  # Exercise wraparound in the existing derivation.
    template = SimpleNamespace(seed=None, n=32)
    observed = []
    for rank, rows in enumerate(np.split(np.asarray(order), dp_size)):
        params = request_params(template, {"n": 1}, samples[rows], base_seed, len(rows))
        for prompt in range(n_prompts):
            assert list(samples[rows[prompt_rows[rows] == prompt]]) == list(range(rank * 4, rank * 4 + 4))
        assert all(param.n == 1 for param in params)
        observed.extend((prompt_rows[row], samples[row], param.seed) for row, param in zip(rows, params, strict=True))
    assert template.seed is None and template.n == 32
    assert len(set(observed)) == n_prompts * n_samples
    for prompt in range(n_prompts):
        assert len({seed for p, _, seed in observed if p == prompt}) == n_samples


def test_pilot_sampling_record_serializes_effective_fields_separately_from_actual_seed():
    _, record = _load_helpers(
        "workers/rollout/vllm_rollout/vllm_rollout_spmd.py", "_serialize_sampling_field", "_pilot_sampling_record"
    )
    class OutputKind(Enum):
        FINAL_ONLY = 2

    params = SimpleNamespace(
        __struct_fields__=("seed", "n", "temperature", "_all_stop_token_ids", "output_kind"),
        seed=489,
        n=1,
        temperature=0.7,
        _all_stop_token_ids={11, 5},
        output_kind=OutputKind.FINAL_ONLY,
    )
    assert json.loads(record(params)) == {
        "n": 1, "temperature": 0.7, "_all_stop_token_ids": [5, 11], "output_kind": 2,
    }
