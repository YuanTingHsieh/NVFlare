# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Bounded ownership of test subprocesses, including detached descendants."""

"""Measure RSS while one receiver completes a lazy tensor stream ahead of another."""

import gc
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from nvflare.app_opt.pt.lazy_tensor_dict import safetensors_refs
from nvflare.app_opt.pt.tensor_downloader import DiskTensorConsumer, TensorDownloadable
from nvflare.fuel.f3.streaming.download_service import ProduceRC


def memory():
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("VmRSS", "RssAnon"):
            fields[key] = int(value.split()[0]) * 1024
    return fields


def receive(sender, directory, identity):
    directory.mkdir()
    consumer = DiskTensorConsumer(str(directory))
    result = {}
    state = {}
    try:
        for _ in range(sender.get_item_count() + 1):
            status, items, state = sender.produce(state, identity)
            if status == ProduceRC.EOF:
                break
            if status != ProduceRC.OK:
                raise RuntimeError(status)
            result = consumer.consume_items(items, result)
            del items
        assert len(result) == sender.get_item_count()
    finally:
        consumer.cleanup()


def run(directory):
    torch.set_num_threads(1)
    directory.mkdir()
    tensor = torch.zeros(8 * 1024**2, dtype=torch.bfloat16)
    save_file({"tile": tensor}, directory / "tile.safetensors")
    del tensor
    reference = safetensors_refs(str(directory / "tile.safetensors"))["tile"]
    weights = {f"tile_{index}": reference for index in range(128)}
    logical_bytes = sum(value.nbytes for value in weights.values())
    gc.collect()
    before = memory()
    samples = []
    for round_number in range(4):
        sender = TensorDownloadable(weights, max_chunk_size=2 * 1024**2)
        sender.num_receivers = 2
        receive(sender, directory / f"{round_number}-fast", "fast")
        samples.append({"phase": "fast_receiver_complete", "round": round_number + 1, **memory()})
        receive(sender, directory / f"{round_number}-slow", "slow")
        sender.release()
        del sender
        gc.collect()
        samples.append({"phase": "both_receivers_complete", "round": round_number + 1, **memory()})
    return {"logical_bytes": logical_bytes, "baseline": before, "samples": samples}


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]))), flush=True)
