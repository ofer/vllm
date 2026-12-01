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
from itertools import islice
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import CanonicalKVCaches, IOCompletion
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.worker import FileOp, FSOffloadingWorker

_MAX_ACTIVE_FILES = 32
_MAX_FILE_OPS = 4096
_ALIGNMENT = 4096
logger = init_logger(__name__)


@dataclass
class _Job:
    path: str
    ops: list[FileOp]
    store: bool
    event: torch.Event
    future: Future
    file_id: int = 0
    temp_path: str | None = None
    registration: Any = None
    handle: Any = None
    remaining_ops: Iterator[FileOp] | None = None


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

        self._max_active_files = _MAX_ACTIVE_FILES
        self._gds_batch_limit = 0
        self._gds_request_size = 0
        if plugin == "GDS":
            # Keep each NIXL request within one cuFile batch and stay within
            # the plugin's shared pool. Older releases can lose completion
            # errors or recycle a live batch when a request spans batches.
            self._max_active_files = min(
                _MAX_ACTIVE_FILES, self._gds_param(params, "batch_pool_size", 16)
            )
            self._gds_batch_limit = self._gds_param(params, "batch_limit", 128)
            self._gds_request_size = self._gds_param(
                params, "max_request_size", 16 * 1024 * 1024
            )
            if self._gds_request_size % _ALIGNMENT:
                raise ValueError("GDS max_request_size must be 4 KiB-aligned")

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
        self._pending: deque[_Job] = deque()
        self._retained: list[_Job] = []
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
    def _gds_param(params: dict[str, str], name: str, default: int) -> int:
        raw = params.get(name, str(default))
        if not raw.isascii() or not raw.isdecimal() or not 0 < int(raw) < 2**32:
            raise ValueError(f"GDS {name} must be a positive unsigned integer")
        return int(raw)

    @staticmethod
    def _disable_cufile_compat_mode() -> None:
        from vllm.v1.kv_offload.fs.gds.cufile_bindings import (
            CUfileBoolConfigParameter,
            cuFileSetParameterBool,
        )

        cuFileSetParameterBool(
            CUfileBoolConfigParameter.CUFILE_PARAM_PROPERTIES_ALLOW_COMPAT_MODE,
            False,
        )
        cuFileSetParameterBool(
            CUfileBoolConfigParameter.CUFILE_PARAM_FORCE_COMPAT_MODE,
            False,
        )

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
                or tensor.stride(0) < row_size
                or tensor.data_ptr() % _ALIGNMENT
                or tensor.stride(0) % _ALIGNMENT
                or row_size % _ALIGNMENT
                or tensor.data_ptr() < start
                or tensor.data_ptr()
                + (tensor.shape[0] - 1) * tensor.stride(0)
                + row_size
                > start + size
            ):
                raise ValueError("Invalid KV tensor storage span or row stride")
            ranges[(start, size)] = (start, size, device.index, "")
        if any(
            ref.page_size_bytes % _ALIGNMENT
            for group in caches.group_data_refs
            for ref in group
        ):
            raise ValueError(
                "NIXL filesystem offloading requires 4 KiB aligned KV page sizes"
            )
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
        jobs = [
            _Job(path, ops, is_store, ready_event, Future()) for path, ops in file_ops
        ]
        with self._condition:
            if self._stopping:
                raise RuntimeError("NIXL filesystem worker is shutting down")
            self._pending.extend(jobs)
            self._condition.notify()
        return [job.future for job in jobs]

    def _start_job(self, agent, job: _Job, file_id: int) -> str:
        if not job.ops or len(job.ops) > _MAX_FILE_OPS:
            raise ValueError("Invalid number of operations in filesystem transfer")
        for op in job.ops:
            if (
                op.size_bytes <= 0
                or op.file_offset < 0
                or op.device_ptr % _ALIGNMENT
                or op.size_bytes % _ALIGNMENT
                or op.file_offset % _ALIGNMENT
                or not any(
                    start <= op.device_ptr
                    and op.device_ptr + op.size_bytes <= start + size
                    for start, size, _, _ in self._ranges
                )
            ):
                raise ValueError("Filesystem transfer is outside registered KV storage")
        if job.store:
            if os.path.exists(job.path):
                return "DONE"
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
        job.file_id = file_id
        file_size = max(op.file_offset + op.size_bytes for op in job.ops)
        # FILE path-mode metadata tells NIXL to open and own the descriptor.
        # file_id identifies the registration and every transfer range in it.
        job.registration = agent.register_memory(
            [(0, file_size, file_id, f"{mode}:{os.path.abspath(path)}")],
            "FILE",
            [self._plugin],
        )
        if self._gds_batch_limit:
            job.remaining_ops = self._split_gds_ops(job.ops)
            ops = list(islice(job.remaining_ops, self._gds_batch_limit))
        else:
            ops = job.ops
        return self._post_transfer(agent, job, ops)

    def _split_gds_ops(self, ops: list[FileOp]) -> Iterator[FileOp]:
        for op in ops:
            for offset in range(0, op.size_bytes, self._gds_request_size):
                yield FileOp(
                    op.device_ptr + offset,
                    min(self._gds_request_size, op.size_bytes - offset),
                    op.file_offset + offset,
                )

    def _post_transfer(self, agent, job: _Job, ops: list[FileOp]) -> str:
        gpu = agent.get_xfer_descs(
            [(op.device_ptr, op.size_bytes, self._device.index) for op in ops],
            "VRAM",
        )
        file = agent.get_xfer_descs(
            [(op.file_offset, op.size_bytes, job.file_id) for op in ops], "FILE"
        )
        job.handle = agent.initialize_xfer(
            "WRITE" if job.store else "READ",
            gpu,
            file,
            agent.name,
            backends=[self._plugin],
        )
        return agent.transfer(job.handle)

    def _advance_job(self, agent, job: _Job, state: str) -> bool:
        while state == "DONE" and job.remaining_ops is not None:
            ops = list(islice(job.remaining_ops, self._gds_batch_limit))
            if not ops:
                break
            try:
                agent.release_xfer_handle(job.handle)
            except Exception as exc:
                self._retain_job(job, exc)
                return True
            job.handle = None
            state = self._post_transfer(agent, job, ops)
        if state == "PROC":
            return False
        error = (
            None if state == "DONE" else RuntimeError(f"NIXL transfer failed: {state}")
        )
        self._finish_job(agent, job, error, terminal=True)
        return True

    def _retain_job(self, job: _Job, error: Exception) -> None:
        with self._condition:
            self._stopping = True
        self._retained.append(job)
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

    def _finish_job(
        self, agent, job: _Job, error: Exception | None, *, terminal: bool = False
    ) -> None:
        if job.handle is not None:
            try:
                agent.release_xfer_handle(job.handle)
            except Exception as exc:
                # An unsuccessful release cannot establish that DMA stopped.
                # Keep the worker, request, registrations and buffers alive.
                with self._condition:
                    self._stopping = True
                logger.exception("NIXL transfer release failed; retaining resources")
                if terminal:
                    self._retain_job(job, error or exc)
                    return
                threading.Event().wait()
        if job.registration is not None:
            try:
                agent.deregister_memory(job.registration, [self._plugin])
            except Exception as exc:
                logger.exception("NIXL file deregistration failed; retaining resources")
                self._retain_job(job, error or exc)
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
        active: list[_Job] = []
        registrations = []
        agent = None
        current_job = None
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
            if self._plugin in ("GDS", "GDS_MT"):
                self._disable_cufile_compat_mode()
            agent.create_backend(self._plugin, params)
            mem_types = set(agent.get_backend_mem_types(self._plugin))
            if not {"VRAM_SEG", "FILE_SEG"}.issubset(mem_types):
                raise RuntimeError(
                    f"NIXL plugin {self._plugin!r} requires VRAM_SEG and FILE_SEG; "
                    f"got {mem_types}"
                )
            for entry in self._ranges:
                registrations.append(
                    agent.register_memory([entry], "VRAM", [self._plugin])
                )
            self._started.set_result(None)
            while True:
                for active_job in active[:]:
                    try:
                        state = agent.check_xfer_state(active_job.handle)
                        if not self._advance_job(agent, active_job, state):
                            continue
                    except Exception as exc:
                        self._finish_job(agent, active_job, exc)
                    active.remove(active_job)
                with self._condition:
                    if self._stopping and not self._pending and not active:
                        break
                    job = (
                        self._pending.popleft()
                        if self._pending and len(active) < self._max_active_files
                        else None
                    )
                    current_job = job
                    if job is None:
                        self._condition.wait(timeout=0.001 if active else None)
                if job is None:
                    continue
                try:
                    if not job.event.query():
                        with self._condition:
                            self._pending.append(job)
                            current_job = None
                            self._condition.wait(timeout=0.001)
                        continue
                    used_ids = {item.file_id for item in active + self._retained}
                    if len(used_ids) >= self._max_active_files:
                        raise RuntimeError("NIXL file registration capacity exhausted")
                    file_id = next(
                        i
                        for i in range(1, self._max_active_files + 1)
                        if i not in used_ids
                    )
                    state = self._start_job(agent, job, file_id)
                    if not self._advance_job(agent, job, state):
                        active.append(job)
                except Exception as exc:
                    self._finish_job(agent, job, exc)
                current_job = None
        except BaseException as exc:
            if not self._started.done():
                self._started.set_exception(RuntimeError(str(exc)))
            else:
                if (
                    current_job is not None
                    and current_job not in active
                    and not current_job.future.done()
                ):
                    self._finish_job(agent, current_job, RuntimeError(str(exc)))
                for job in active:
                    if not job.future.done():
                        self._finish_job(agent, job, RuntimeError(str(exc)))
                with self._condition:
                    while self._pending:
                        self._pending.popleft().future.set_exception(
                            RuntimeError(str(exc))
                        )
                    self._stopping = True
        finally:
            if self._retained:
                self._retained_agent = (agent, registrations)
            elif agent is not None:
                for registration in reversed(registrations):
                    agent.deregister_memory(registration, [self._plugin])

    def shutdown_dispatch(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        self._thread.join()

    def shutdown(self) -> None:
        self.shutdown_dispatch()
        self._transfers.clear()
