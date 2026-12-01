# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise filesystem transfers against a local fake NIXL backend."""

import ctypes
import os
import sys
import threading

import numpy as np
import pytest
import torch

from vllm.distributed import nixl_utils
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    DevicePointers,
    make_offload_key,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.nixl.worker import NixlOffloadingWorker
from vllm.v1.kv_offload.fs.worker import FileOp


class FakeEvent:
    def __init__(self, ready=True):
        self.ready = threading.Event()
        if ready:
            self.ready.set()

    def record(self):
        pass

    def query(self):
        return self.ready.is_set()


class FakeAgent:
    plugins = ["GDS_MT"]
    mem_types = ["VRAM_SEG", "FILE_SEG", "DRAM_SEG"]
    instances: list["FakeAgent"] = []
    fail_file_registration = False

    def __init__(self, name, config):
        self.name = name
        self.files = {}
        self.calls = []
        self.gate: threading.Event | None = None
        self.fail_transfer = False
        self.fail_release = False
        self.instances.append(self)

    def get_plugin_list(self):
        return self.plugins

    def create_backend(self, plugin, params):
        self.calls.append(("backend", plugin, params))

    def get_backend_mem_types(self, plugin):
        return self.mem_types

    def register_memory(self, entries, kind, backends):
        self.calls.append(("register", kind, entries))
        if kind == "FILE":
            if self.fail_file_registration:
                raise RuntimeError("file registration failed")
            _, _, file_id, meta = entries[0]
            mode, path = meta.split(":", 1)
            assert mode in ("rw,direct", "ro,direct")
            assert os.path.isabs(path)
            self.files[file_id] = path
        return kind, entries

    def deregister_memory(self, registration, backends):
        kind, entries = registration
        self.calls.append(("deregister", kind, entries))
        if kind == "FILE":
            del self.files[entries[0][2]]

    def get_xfer_descs(self, entries, kind):
        return kind, entries

    def initialize_xfer(self, operation, gpu, file, name, backends):
        assert gpu[0] == "VRAM" and file[0] == "FILE"
        return operation, gpu[1], file[1]

    def transfer(self, handle):
        operation, gpu, files = handle
        self.calls.append(("transfer", operation, gpu, files))
        if self.fail_transfer:
            return "ERR"
        for (ptr, size, _), (offset, file_size, file_id) in zip(
            gpu, files, strict=True
        ):
            assert size == file_size
            with open(self.files[file_id], "r+b") as f:
                f.seek(offset)
                if operation == "WRITE":
                    f.write(ctypes.string_at(ptr, size))
                else:
                    data = f.read(size)
                    if len(data) != size:
                        return "ERR"
                    ctypes.memmove(ptr, data, size)
        return "PROC" if self.gate is not None else "DONE"

    def check_xfer_state(self, handle):
        assert self.gate is not None
        return "DONE" if self.gate.is_set() else "PROC"

    def release_xfer_handle(self, handle):
        self.calls.append(("release",))
        if self.fail_release:
            self.fail_release = False
            raise RuntimeError("release failed")


@pytest.fixture
def setup(monkeypatch, tmp_path):
    FakeAgent.plugins = ["GDS_MT"]
    FakeAgent.mem_types = ["VRAM_SEG", "FILE_SEG", "DRAM_SEG"]
    FakeAgent.instances.clear()
    FakeAgent.fail_file_registration = False
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(nixl_utils, "check_nixl_version", lambda version: None)
    monkeypatch.setattr(nixl_utils, "NixlWrapper", FakeAgent)
    monkeypatch.setattr(nixl_utils, "nixl_agent_config", lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_offload.fs.gds.cufile_bindings", None)
    monkeypatch.setattr(torch, "Event", FakeEvent)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda device: None)
    backing = torch.zeros(5 * 4096, dtype=torch.uint8)
    offset = -backing.data_ptr() % 4096
    tensor = backing[offset : offset + 4 * 4096].view(4, 4096)
    caches = CanonicalKVCaches(
        [CanonicalKVCacheTensor(t, 4096) for t in (tensor, torch.empty_like(tensor))],
        [],
    )
    mapper = FileMapper(
        root_dir=str(tmp_path),
        model_name="test",
        tokens_per_hash=16,
        blocks_per_file=2,
        tp_size=1,
        pp_size=1,
        pcp_size=1,
        dcp_size=1,
        rank=0,
        dtype="float16",
    )

    def make(**config):
        return NixlOffloadingWorker(
            mapper, 2, tensor.device, caches, str(tmp_path), config
        )

    return make, tensor


def test_round_trip_partial_offsets_and_event_order(setup, tmp_path):
    make, tensor = setup
    worker = make(nixl_plugin_params={"thread_count": "3"})
    agent = FakeAgent.instances[-1]
    assert ("backend", "GDS_MT", {"thread_count": "3"}) in agent.calls
    tensor[1].fill_(13)
    tensor[2].fill_(29)
    event = FakeEvent(False)
    path = str(tmp_path / "cache")
    ops = [
        FileOp(tensor[1].data_ptr(), 4096, 4096),
        FileOp(tensor[2].data_ptr(), 4096, 12288),
    ]
    completion = worker.submit_io([(path, ops)], True, event)[0]
    assert not completion.done()
    assert not os.path.exists(path)
    event.ready.set()
    completion.result(timeout=5)
    tensor[1].zero_()
    worker.submit_io([(path, [ops[0]])], False, FakeEvent())[0].result(timeout=5)
    assert torch.all(tensor[1] == 13)
    assert torch.all(tensor[2] == 29)
    worker.shutdown()
    assert not agent.files


@pytest.mark.parametrize("mem_types", [["FILE_SEG"], ["VRAM_SEG"]])
def test_rejects_missing_memory_capability(setup, mem_types):
    make, _ = setup
    FakeAgent.mem_types = mem_types
    with pytest.raises(RuntimeError, match="VRAM_SEG and FILE_SEG"):
        make()


def test_missing_plugin_fails_at_startup(setup):
    make, _ = setup
    FakeAgent.plugins = []
    with pytest.raises(RuntimeError, match="unavailable"):
        make()


def test_other_storage_plugin_uses_path_mode(setup, tmp_path):
    make, _ = setup
    FakeAgent.plugins.append("CUSTOM_STORAGE")
    params = {"custom_parameter": "enabled"}
    worker = make(nixl_plugin="CUSTOM_STORAGE", nixl_plugin_params=params)
    try:
        agent = FakeAgent.instances[-1]
        assert ("backend", "CUSTOM_STORAGE", params) in agent.calls
        paths = [
            call[2][0][3] for call in agent.calls if call[:2] == ("register", "FILE")
        ]
        assert len(paths) == 2
        assert paths[0].startswith(f"rw,direct:{tmp_path}/")
        assert paths[0].endswith(".tmp")
        assert paths[1].startswith(f"ro,direct:{tmp_path}/")
        assert not agent.files
    finally:
        worker.shutdown()


def test_missing_bindings_fail_at_startup(setup, monkeypatch):
    make, _ = setup
    monkeypatch.setattr(nixl_utils, "NixlWrapper", None)
    with pytest.raises(RuntimeError, match="bindings are required"):
        make()


def test_old_nixl_version_fails_at_startup(setup, monkeypatch):
    make, _ = setup

    def reject_version(version):
        raise RuntimeError(f"NIXL >= {version} is required")

    monkeypatch.setattr(nixl_utils, "check_nixl_version", reject_version)
    with pytest.raises(RuntimeError, match="NIXL >= 1.3.0"):
        make()


def test_failed_probe_registration_cleans_up(setup, tmp_path):
    make, _ = setup
    FakeAgent.fail_file_registration = True
    with pytest.raises(RuntimeError, match="file registration failed"):
        make()
    agent = FakeAgent.instances[-1]
    assert not agent.files
    registered = [call[2] for call in agent.calls if call[:2] == ("register", "VRAM")]
    assert len(registered) == 1 and len(registered[0]) == 2
    assert [
        call[2] for call in agent.calls if call[:2] == ("deregister", "VRAM")
    ] == registered
    assert not list(tmp_path.glob("*.tmp"))


def test_transfer_geometry_is_left_to_the_plugin(setup, tmp_path):
    make, tensor = setup
    worker = make()
    try:
        path = str(tmp_path / "cache")
        tensor[0, 1:128].fill_(41)
        op = FileOp(tensor[0].data_ptr() + 1, 127, 3)
        worker.submit_io([(path, [op])], True, FakeEvent())[0].result(timeout=5)
        tensor[0].zero_()
        worker.submit_io([(path, [op])], False, FakeEvent())[0].result(timeout=5)
        assert torch.all(tensor[0, 1:128] == 41)
    finally:
        worker.shutdown()


def test_truncated_load_does_not_prevent_another_file_from_completing(setup, tmp_path):
    make, tensor = setup
    worker = make()
    bad = tmp_path / "bad"
    bad.write_bytes(b"short")
    good = tmp_path / "good"
    good.write_bytes(bytes([42]) * 4096)
    bad_op = FileOp(tensor[0].data_ptr(), 4096, 0)
    good_op = FileOp(tensor[1].data_ptr(), 4096, 0)
    failed, succeeded = worker.submit_io(
        [(str(bad), [bad_op]), (str(good), [good_op])], False, FakeEvent()
    )
    with pytest.raises(RuntimeError, match="truncated"):
        failed.result(timeout=5)
    succeeded.result(timeout=5)
    assert torch.all(tensor[0] == 0)
    assert torch.all(tensor[1] == 42)
    worker.shutdown()


def test_concurrent_files_remain_registered_until_shutdown_drains(setup, tmp_path):
    make, tensor = setup
    worker = make()
    agent = FakeAgent.instances[-1]
    agent.calls.clear()
    gate = agent.gate = threading.Event()
    op = FileOp(tensor[0].data_ptr(), 4096, 0)
    paths = [str(tmp_path / f"cache-{i}") for i in range(33)]
    completions = worker.submit_io([(p, [op]) for p in paths], True, FakeEvent())
    deadline = threading.Event()
    # Hold every registration live until the entire submission is in flight.
    for _ in range(1000):
        if len(agent.files) == len(paths):
            break
        deadline.wait(0.005)
    assert len(agent.files) == len(paths)
    assert not any(c.done() for c in completions)
    assert not any(os.path.exists(path) for path in paths)
    stopped = threading.Event()

    def shutdown():
        worker.shutdown()
        stopped.set()

    thread = threading.Thread(target=shutdown)
    thread.start()
    assert not stopped.wait(0.05)
    gate.set()
    assert stopped.wait(5)
    thread.join()
    assert all(c.done() for c in completions)
    [transfer] = [call for call in agent.calls if call[0] == "transfer"]
    assert len({file_id for _, _, file_id in transfer[3]}) == len(paths)
    assert agent.calls.count(("release",)) == 1
    assert not agent.files
    assert all(os.path.exists(p) for p in paths)


def test_failed_write_removes_temp_and_does_not_publish(setup, tmp_path):
    make, tensor = setup
    worker = make()
    agent = FakeAgent.instances[-1]
    agent.fail_transfer = True
    paths = [tmp_path / "first", tmp_path / "second"]
    op = FileOp(tensor[0].data_ptr(), 4096, 0)
    completions = worker.submit_io(
        [(str(path), [op]) for path in paths], True, FakeEvent()
    )
    for completion in completions:
        with pytest.raises(RuntimeError, match="transfer failed"):
            completion.result(timeout=5)
    assert not any(path.exists() for path in paths)
    assert not list(tmp_path.glob("*.tmp"))
    assert not agent.files
    worker.shutdown()


def test_terminal_release_failure_preserves_resources_and_drains_other_jobs(
    setup, tmp_path
):
    make, tensor = setup
    worker = make()
    agent = FakeAgent.instances[-1]
    agent.fail_release = True
    op = FileOp(tensor[0].data_ptr(), 4096, 0)
    first_event = FakeEvent(False)
    second_event = FakeEvent(False)
    failed_paths = [tmp_path / "first", tmp_path / "second"]
    good_path = tmp_path / "other_batch"
    failed = worker.submit_io(
        [(str(path), [op]) for path in failed_paths], True, first_event
    )
    [succeeded] = worker.submit_io([(str(good_path), [op])], True, second_event)
    first_event.ready.set()
    for completion in failed:
        with pytest.raises(RuntimeError, match="release failed"):
            completion.result(timeout=5)
    second_event.ready.set()
    succeeded.result(timeout=5)
    worker.shutdown()
    assert not any(path.exists() for path in failed_paths)
    assert not list(tmp_path.glob("*.tmp"))
    assert good_path.exists()
    assert len(agent.files) == len(failed_paths)


def test_existing_store_is_not_overwritten(setup, tmp_path):
    make, tensor = setup
    worker = make()
    path = tmp_path / "existing"
    path.write_bytes(b"existing")
    op = FileOp(tensor[0].data_ptr(), 4096, 0)
    worker.submit_io([(str(path), [op])], True, FakeEvent())[0].result(timeout=5)
    assert path.read_bytes() == b"existing"
    worker.shutdown()


def test_store_and_load_batch_files_through_shared_worker_interface(setup):
    make, tensor = setup
    worker = make()
    agent = FakeAgent.instances[-1]
    agent.calls.clear()
    for i in range(3):
        tensor[i].fill_(87 + i)
    ptrs = DevicePointers(
        ptrs=np.array([tensor[i].data_ptr() for i in range(3)], dtype=np.uint64),
        sizes=np.full(3, 4096, dtype=np.uint64),
        group_block_counts=(3,),
        group_data_ref_counts=(1,),
        block_indices=(0,),
    )
    spec = FSLoadStoreSpec(
        [make_offload_key(b"first-key", 0), make_offload_key(b"second-key", 0)]
    )
    assert worker.submit_store(1, ptrs, spec)
    worker.wait({1})
    finished = worker.get_finished()
    assert len(finished) == 1 and finished[0].job_id == 1 and finished[0].success
    tensor[:3].zero_()
    assert worker.submit_load(2, spec, ptrs)
    worker.wait({2})
    finished = worker.get_finished()
    assert len(finished) == 1 and finished[0].job_id == 2 and finished[0].success
    for i in range(3):
        assert torch.all(tensor[i] == 87 + i)

    store, load = [call for call in agent.calls if call[0] == "transfer"]
    assert store[1] == "WRITE"
    assert load[1] == "READ"
    for transfer in (store, load):
        first, second, third = transfer[3]
        assert [entry[:2] for entry in transfer[3]] == [
            (0, 4096),
            (4096, 4096),
            (0, 4096),
        ]
        assert first[2] == second[2] != third[2]
    worker.shutdown()
