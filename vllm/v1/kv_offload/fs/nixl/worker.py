# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL-backed direct filesystem offloading."""

import contextlib
import os
import threading
import uuid
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass
from itertools import count
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import CanonicalKVCaches, IOCompletion
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.worker import FileOp, FSOffloadingWorker

_MAX_FILE_OPS = 4096
logger = init_logger(__name__)


@dataclass
class _FileTransfer:
    path: str
    ops: list[FileOp]
    future: Future
    temp_path: str | None = None
    registration: Any = None


@dataclass(eq=False)
class _Batch:
    files: list[_FileTransfer]
    store: bool
    event: torch.Event
    handle: Any = None


class NixlOffloadingWorker(FSOffloadingWorker):
    """Transfer KV blocks directly between GPU memory and files via NIXL."""

    def __init__(
        self,
        file_mapper: FileMapper,
        blocks_per_file: int,
        device: torch.device,
        kv_caches: CanonicalKVCaches,
        root_dir: str,
        extra_config: dict[str, Any],
    ):
        super().__init__(file_mapper, blocks_per_file)
        if not current_platform.is_cuda():
            raise RuntimeError("NIXL filesystem offloading requires NVIDIA CUDA.")
        from vllm.distributed import nixl_utils

        nixl_utils.check_nixl_version("1.3.0")
        agent_cls = nixl_utils.NixlWrapper
        config_cls = nixl_utils.nixl_agent_config
        if agent_cls is None or config_cls is None:
            raise RuntimeError(
                "NIXL >= 1.3.0 bindings are required for fs_backend=nixl"
            )
        from importlib.metadata import packages_distributions, version

        from packaging.version import Version

        package = agent_cls.__module__.split(".", 1)[0]
        for dist in packages_distributions().get(package, ()):
            installed = version(dist)
            if Version(installed) < Version("1.3.0"):
                raise RuntimeError(
                    f"NIXL >= 1.3.0 is required, but {dist}=={installed} is installed"
                )
        plugin = extra_config.get("nixl_plugin", "GDS_MT")
        params = extra_config.get("nixl_plugin_params", {})
        if not isinstance(plugin, str) or not plugin:
            raise ValueError("nixl_plugin must be a nonempty string")
        if not isinstance(params, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in params.items()
        ):
            raise ValueError("nixl_plugin_params must be a string-to-string map")

        self._device = device
        self._kv_caches = kv_caches
        self._plugin = plugin
        self._ranges = self._storage_ranges(device, kv_caches)
        if any(
            len(group) * blocks_per_file > _MAX_FILE_OPS
            for group in kv_caches.group_data_refs
        ):
            raise ValueError(
                "NIXL filesystem transfer exceeds 4096 operations per file"
            )
        self._condition = threading.Condition()
        self._pending: deque[_Batch] = deque()
        self._retained_files: list[_FileTransfer] = []
        self._retained_handles: list[Any] = []
        self._retained_agent: Any = None
        self._stopping = False
        self._started: Future = Future()
        self._thread = threading.Thread(
            target=self._run, args=(agent_cls, config_cls, params), daemon=True
        )
        self._thread.start()
        try:
            self._started.result()
            self._probe(root_dir)
        except BaseException:
            self.shutdown_dispatch()
            raise

    @staticmethod
    def _storage_ranges(device: torch.device, caches: CanonicalKVCaches):
        ranges = {}
        for kv in caches.tensors:
            tensor = kv.tensor
            if tensor.device != device or tensor.element_size() != 1:
                raise ValueError("NIXL KV tensors must be byte tensors on one GPU")
            storage = tensor.untyped_storage()
            start, size = storage.data_ptr(), storage.nbytes()
            row_size = kv.page_size_bytes
            if (
                tensor.ndim == 0
                or tensor.shape[0] == 0
                or row_size <= 0
                or tensor.stride(0) < row_size
                or tensor.data_ptr() < start
                or tensor.data_ptr()
                + (tensor.shape[0] - 1) * tensor.stride(0)
                + row_size
                > start + size
            ):
                raise ValueError("Invalid KV tensor storage span or row stride")
            ranges[(start, size)] = (start, size, device.index, "")
        if any(
            len({ref.page_size_bytes for ref in group}) > 1
            for group in caches.group_data_refs
        ):
            raise ValueError(
                "NIXL filesystem offloading requires equal page sizes within a KV group"
            )
        if not ranges:
            raise ValueError("NIXL requires at least one KV tensor")
        ordered = sorted(ranges.values())
        if any(a[0] + a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Overlapping KV backing allocations")
        return ordered

    def _probe(self, root_dir: str) -> None:
        os.makedirs(root_dir, exist_ok=True)
        kv = self._kv_caches.tensors[0]
        tensor = kv.tensor
        block = torch.empty(0, dtype=torch.uint8, device=self._device)
        storage = tensor.untyped_storage()
        block.set_(
            storage, tensor.data_ptr() - storage.data_ptr(), (kv.page_size_bytes,)
        )
        saved = block.clone()
        path = os.path.join(root_dir, f".nixl_probe_{uuid.uuid4().hex}")
        try:
            block.fill_(0xA5)
            event = torch.Event()
            event.record()
            op = FileOp(block.data_ptr(), block.numel(), 0)
            self.submit_io([(path, [op])], True, event)[0].result()
            block.zero_()
            event = torch.Event()
            event.record()
            self.submit_io([(path, [op])], False, event)[0].result()
            if not bool(torch.all(block == 0xA5).item()):
                raise RuntimeError("byte comparison failed")
        except BaseException as exc:
            self.shutdown_dispatch()
            if not isinstance(exc, Exception):
                raise
            raise RuntimeError(
                f"NIXL filesystem probe failed under {root_dir!r}: {exc}"
            ) from exc
        finally:
            block.copy_(saved)
            torch.accelerator.synchronize(self._device)
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)

    def submit_io(self, file_ops, is_store, ready_event) -> list[IOCompletion]:
        files = [_FileTransfer(path, ops, Future()) for path, ops in file_ops]
        with self._condition:
            if self._stopping:
                raise RuntimeError("NIXL filesystem worker is shutting down")
            if files:
                self._pending.append(_Batch(files, is_store, ready_event))
                self._condition.notify()
        return [file.future for file in files]

    def _register_file(
        self, agent, job: _FileTransfer, file_id: int, store: bool
    ) -> bool:
        if not job.ops or len(job.ops) > _MAX_FILE_OPS:
            raise ValueError("Invalid number of operations in filesystem transfer")
        for op in job.ops:
            if (
                op.size_bytes <= 0
                or op.file_offset < 0
                or not any(
                    start <= op.device_ptr
                    and op.device_ptr + op.size_bytes <= start + size
                    for start, size, _, _ in self._ranges
                )
            ):
                raise ValueError("Filesystem transfer is outside registered KV storage")
        if store:
            if os.path.exists(job.path):
                return False
            os.makedirs(os.path.dirname(job.path), exist_ok=True)
            temp_path = f"{job.path}_{uuid.uuid4().hex}.tmp"
            fd = os.open(temp_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            job.temp_path = temp_path
            os.close(fd)
            path = job.temp_path
            mode = "rw,direct"
        else:
            path = job.path
            mode = "ro,direct"
            if os.stat(path).st_size < max(
                op.file_offset + op.size_bytes for op in job.ops
            ):
                raise RuntimeError("NIXL filesystem load: truncated file")
        file_size = max(op.file_offset + op.size_bytes for op in job.ops)
        # FILE path-mode metadata tells NIXL to open and own the descriptor.
        # file_id identifies the registration and every transfer range in it.
        job.registration = agent.register_memory(
            [(0, file_size, file_id, f"{mode}:{os.path.abspath(path)}")],
            "FILE",
            [self._plugin],
        )
        return True

    def _start_batch(self, agent, batch: _Batch, file_ids: Iterator[int]) -> str:
        gpu_entries: list[tuple[int, int, int | None]] = []
        file_entries: list[tuple[int, int, int]] = []
        for job in batch.files:
            if not job.future.set_running_or_notify_cancel():
                continue
            file_id = next(file_ids)
            try:
                registered = self._register_file(agent, job, file_id, batch.store)
            except Exception as exc:
                self._finish_file(agent, job, exc)
                continue
            if not registered:
                self._finish_file(agent, job, None)
                continue
            gpu_entries.extend(
                (op.device_ptr, op.size_bytes, self._device.index) for op in job.ops
            )
            file_entries.extend(
                (op.file_offset, op.size_bytes, file_id) for op in job.ops
            )
        if not gpu_entries:
            return "DONE"
        batch.handle = agent.initialize_xfer(
            "WRITE" if batch.store else "READ",
            agent.get_xfer_descs(gpu_entries, "VRAM"),
            agent.get_xfer_descs(file_entries, "FILE"),
            agent.name,
            backends=[self._plugin],
        )
        return agent.transfer(batch.handle)

    def _finish_if_ready(self, agent, batch: _Batch, state: str) -> bool:
        if state == "PROC":
            return False
        error = (
            None if state == "DONE" else RuntimeError(f"NIXL transfer failed: {state}")
        )
        self._finish_batch(agent, batch, error, terminal=True)
        return True

    def _retain_file(self, job: _FileTransfer, error: Exception) -> None:
        with self._condition:
            self._stopping = True
        self._retained_files.append(job)
        if job.temp_path is not None:
            try:
                os.unlink(job.temp_path)
                job.temp_path = None
            except FileNotFoundError:
                job.temp_path = None
            except OSError:
                logger.exception(
                    "Failed to remove NIXL temporary file %s", job.temp_path
                )
        job.future.set_exception(RuntimeError(str(error)))

    def _finish_batch(
        self, agent, batch: _Batch, error: Exception | None, *, terminal: bool = False
    ) -> None:
        if batch.handle is not None:
            try:
                agent.release_xfer_handle(batch.handle)
                batch.handle = None
            except Exception as exc:
                # An unsuccessful release cannot establish that DMA stopped.
                # Keep the worker, request, registrations and buffers alive.
                with self._condition:
                    self._stopping = True
                logger.exception("NIXL transfer release failed; retaining resources")
                if terminal:
                    self._retained_handles.append(batch.handle)
                    for job in batch.files:
                        if not job.future.done():
                            self._retain_file(job, error or exc)
                    return
                threading.Event().wait()
        for job in batch.files:
            if not job.future.done():
                self._finish_file(agent, job, error)

    def _finish_file(self, agent, job: _FileTransfer, error: Exception | None) -> None:
        if job.registration is not None:
            try:
                agent.deregister_memory(job.registration, [self._plugin])
                job.registration = None
            except Exception as exc:
                logger.exception("NIXL file deregistration failed; retaining resources")
                self._retain_file(job, error or exc)
                return
        try:
            if error is None and job.temp_path is not None:
                try:
                    os.replace(job.temp_path, job.path)
                except FileExistsError:
                    os.unlink(job.temp_path)
                job.temp_path = None
        except Exception as exc:
            error = error or exc
        finally:
            if job.temp_path is not None:
                try:
                    os.unlink(job.temp_path)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    error = error or exc
        if error is None:
            job.future.set_result(None)
        else:
            job.future.set_exception(RuntimeError(str(error)))

    def _run(self, agent_cls, config_cls, params) -> None:
        active: list[_Batch] = []
        vram_registration = None
        agent = None
        current_batch = None
        try:
            current_platform.set_device(self._device)
            agent = agent_cls(
                str(uuid.uuid4()),
                config_cls(
                    enable_prog_thread=False, enable_listen_thread=False, backends=[]
                ),
            )
            if self._plugin not in agent.get_plugin_list():
                raise RuntimeError(f"NIXL plugin {self._plugin!r} is unavailable")
            agent.create_backend(self._plugin, params)
            mem_types = set(agent.get_backend_mem_types(self._plugin))
            if not {"VRAM_SEG", "FILE_SEG"}.issubset(mem_types):
                raise RuntimeError(
                    f"NIXL plugin {self._plugin!r} requires VRAM_SEG and FILE_SEG; "
                    f"got {mem_types}"
                )
            vram_registration = agent.register_memory(
                self._ranges, "VRAM", [self._plugin]
            )
            file_ids = count(1)
            self._started.set_result(None)
            while True:
                for active_batch in active[:]:
                    try:
                        state = agent.check_xfer_state(active_batch.handle)
                        if not self._finish_if_ready(agent, active_batch, state):
                            continue
                    except Exception as exc:
                        self._finish_batch(agent, active_batch, exc)
                    active.remove(active_batch)
                with self._condition:
                    if self._stopping and not self._pending and not active:
                        break
                    batch = self._pending.popleft() if self._pending else None
                    current_batch = batch
                    if batch is None:
                        self._condition.wait(timeout=0.001 if active else None)
                if batch is None:
                    continue
                try:
                    if not batch.event.query():
                        with self._condition:
                            self._pending.append(batch)
                            current_batch = None
                            self._condition.wait(timeout=0.001)
                        continue
                    state = self._start_batch(agent, batch, file_ids)
                    if not self._finish_if_ready(agent, batch, state):
                        active.append(batch)
                except Exception as exc:
                    self._finish_batch(agent, batch, exc)
                current_batch = None
        except BaseException as exc:
            if not self._started.done():
                self._started.set_exception(RuntimeError(str(exc)))
            else:
                error = RuntimeError(str(exc))
                if current_batch is not None and current_batch not in active:
                    self._finish_batch(agent, current_batch, error)
                for batch in active:
                    self._finish_batch(agent, batch, error)
                with self._condition:
                    while self._pending:
                        batch = self._pending.popleft()
                        for job in batch.files:
                            if job.future.set_running_or_notify_cancel():
                                job.future.set_exception(RuntimeError(str(exc)))
                    self._stopping = True
        finally:
            if self._retained_files or self._retained_handles:
                self._retained_agent = (agent, vram_registration)
            elif agent is not None and vram_registration is not None:
                agent.deregister_memory(vram_registration, [self._plugin])

    def shutdown_dispatch(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        self._thread.join()

    def shutdown(self) -> None:
        self.shutdown_dispatch()
        self._transfers.clear()
