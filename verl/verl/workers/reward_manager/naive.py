# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import pickle
from typing import Any

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


def _run_compute_score_batch(args):
    compute_score, items = args
    return [
        compute_score(
            data_source=data_source,
            solution_str=response_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
        )
        for data_source, response_str, ground_truth, extra_info in items
    ]


@register("naive")
class NaiveRewardManager(AbstractRewardManager):
    """The reward manager."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source", enable_format_reward=False) -> None:
        """
        Initialize the NaiveRewardManager instance.

        Args:
            tokenizer: The tokenizer used to decode token IDs into text.
            num_examine: The number of batches of decoded responses to print to the console for debugging purpose.
            compute_score: A function to compute the reward score. If None, `default_compute_score` will be used.
            reward_fn_key: The key used to access the data source in the non-tensor batch data. Defaults to
                "data_source".
            enable_format_reward: Whether to enable format reward. Defaults to False.
        """
        self.tokenizer = tokenizer  # Store the tokenizer for decoding token IDs
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key  # Store the key for accessing the data source
        self.enable_format_reward = enable_format_reward

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        # if "rm_scores" in data.batch.keys():
        #     if return_dict:
        #         reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
        #         reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
        #         return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
        #     else:
        #         return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        format_tensor = torch.zeros(data.batch["responses"].shape[0], dtype=torch.float32) # (batch_size, )
        reward_extra_info = defaultdict(list)

        already_print_data_sources = {}
        n_items = len(data)
        if n_items == 0:
            if return_dict:
                return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
            return reward_tensor

        prompts = data.batch["prompts"]
        responses = data.batch["responses"]
        attention_mask = data.batch["attention_mask"]
        prompt_length = prompts.shape[-1]
        valid_prompt_lengths = attention_mask[:, :prompt_length].sum(dim=-1).tolist()
        valid_response_lengths = attention_mask[:, prompt_length:].sum(dim=-1).tolist()

        if os.environ.get("OPD_FAST_REWARD_MANAGER", "1") == "0":
            valid_response_ids_list = [
                responses[i, : int(valid_response_lengths[i])] for i in range(n_items)
            ]
            response_strs = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in valid_response_ids_list]
        else:
            valid_response_ids_list = [
                responses[i, : int(valid_response_lengths[i])].tolist() for i in range(n_items)
            ]
            response_strs = self.tokenizer.batch_decode(valid_response_ids_list, skip_special_tokens=True)

        reward_models = data.non_tensor_batch["reward_model"]
        data_sources = data.non_tensor_batch[self.reward_fn_key]
        extra_infos = data.non_tensor_batch.get("extra_info", None)
        num_turns_arr = data.non_tensor_batch.get("__num_turns__", None)
        rollout_reward_scores_arr = data.non_tensor_batch.get("reward_scores", None)

        tasks = []
        for i in range(n_items):
            response_str = response_strs[i]
            if self.enable_format_reward:
                format_tensor[i] = 1.0 if r"\boxed" in response_str else 0.0
            ground_truth = reward_models[i]["ground_truth"]
            data_source = data_sources[i]
            extra_info = dict(extra_infos[i]) if extra_infos is not None and extra_infos[i] is not None else {}
            extra_info["num_turns"] = num_turns_arr[i] if num_turns_arr is not None else None
            extra_info["rollout_reward_scores"] = (
                rollout_reward_scores_arr[i] if rollout_reward_scores_arr is not None else {}
            )
            tasks.append((data_source, response_str, ground_truth, extra_info))

        can_parallel = (
            os.environ.get("OPD_FAST_REWARD_MANAGER", "1") != "0"
            and n_items >= 8
            and "fork" in multiprocessing.get_all_start_methods()
        )
        if can_parallel:
            try:
                pickle.dumps(self.compute_score)
            except Exception:
                can_parallel = False

        if can_parallel:
            max_workers = min(32, os.cpu_count() or 1, max(1, n_items // 4))
            chunk_size = max(1, (n_items + max_workers - 1) // max_workers)
            chunks = [
                (self.compute_score, tasks[start : start + chunk_size])
                for start in range(0, n_items, chunk_size)
            ]
            pool = getattr(self, "_process_pool", None)
            if pool is None or getattr(self, "_process_pool_workers", 0) < min(max_workers, len(chunks)):
                if pool is not None:
                    pool.shutdown(wait=False)
                pool = ProcessPoolExecutor(
                    max_workers=max_workers,
                    mp_context=multiprocessing.get_context("fork"),
                )
                self._process_pool = pool
                self._process_pool_workers = max_workers
            scores = []
            for chunk_scores in pool.map(_run_compute_score_batch, chunks):
                scores.extend(chunk_scores)
        else:
            scores = [
                self.compute_score(
                    data_source=data_source,
                    solution_str=response_str,
                    ground_truth=ground_truth,
                    extra_info=extra_info,
                )
                for data_source, response_str, ground_truth, extra_info in tasks
            ]

        for i in range(n_items):
            data_source = data_sources[i]
            response_str = response_strs[i]
            ground_truth = tasks[i][2]
            score = scores[i]
            valid_response_length = int(valid_response_lengths[i])

            if isinstance(score, dict):
                reward = score["score"]
                # Store the information including original reward
                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = score

            reward_tensor[i, valid_response_length - 1] = reward

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                valid_prompt_len = int(valid_prompt_lengths[i])
                valid_prompt_ids = prompts[i, -valid_prompt_len:] if valid_prompt_len > 0 else prompts[i, :0]
                prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                if isinstance(score, dict):
                    for key, value in score.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", score)

        # Caculate the reward using reward_fn first, we want to know true reward scores, but we still use rm_scores for training
        if "rm_scores" in data.batch.keys():
            print(f"Now we are using rm_scores!")
            if return_dict:
                reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
                reward_extra_info["true_reward_score"] = reward_tensor
                if self.enable_format_reward:
                    print("Format mask has been added to reward_extra_info!")
                    reward_extra_info["format_mask"] = format_tensor
                print("True reward score has been added to reward_extra_info!")
                return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
            else:
                return data.batch["rm_scores"]

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
