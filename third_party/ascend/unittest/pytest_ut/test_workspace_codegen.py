# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# Permission is hereby granted, free of charge, to any person obtaining a copy
"""Generation-level checks for the Ascend workspace / sync-block-lock owner.

These tests do not need a device: they only build the launcher source string and
inspect the ownership plumbing. That is enough to catch the copy-paste bug where
the MindSpore sync-block lock was published from the workspace allocation, and
to pin the 64-bit grid bounds and the leak-on-unknown-completion destructor.
"""

import os
import types

import pytest

from triton.backends.ascend import backend_register, driver


def _exec(backend, func, *args):
    return backend_register.backend_strategy_registry.execute_func(
        backend, func, *args)


@pytest.mark.parametrize("async_submission", ["true", "false"])
def test_mindspore_lock_uses_its_own_allocation(async_submission):
    body = _exec("mindspore", "allocate_sync_block_lock", "LK", "st",
                 async_submission)
    assert "auto sync_ptr = std::make_shared<mindspore::kernel::pyboost::MemBlock>" in body
    assert "syncBlockLock_ptr = sync_ptr->ptr_;" in body
    assert "work_ptr" not in body, "lock must never alias the workspace allocation"


@pytest.mark.parametrize("workspace_size,lock_num", [(0, 0), (4096, 0), (0, 8), (4096, 8)])
def test_mindspore_owner_launcher_runs_inline(stub_npu, monkeypatch,
                                              workspace_size, lock_num):
    from triton.backends.ascend import utils

    monkeypatch.setattr(utils, "backend_policy", "mindspore")
    monkeypatch.setenv("TRITON_ENABLE_TASKQUEUE", "true")
    src = driver.make_launcher({}, {"a": "*fp16", "b": "i32"},
                               _metadata(workspace_size, lock_num))

    if workspace_size > 0 or lock_num > 0:
        assert "mindspore::kernel::pyboost::MemBlock" in src
        # The MemBlock owner is a launcher local and is not captured by the
        # dispatched task, so an owner launch must run inline and drain the
        # stream before the local is destroyed.
        assert "DispatchLaunchTask" not in src
        assert "auto launch_call" not in src
        assert "rtStreamSynchronize(stream)" in src
        assert "LaunchWorkspace" not in src
        assert "->retire(" not in src
    else:
        # Kernels without scratch buffers keep the deferred submission.
        assert "DispatchLaunchTask(launch_call)" in src


def test_torch_npu_lock_is_a_shared_owner():
    body = _exec("torch_npu", "allocate_sync_block_lock", "LK", "st", "false")
    assert "std::make_shared<LaunchWorkspace>" in body
    assert "syncBlockLock_ptr = sync_block_lock->data();" in body


def _metadata(workspace_size, lock_num):
    return types.SimpleNamespace(
        workspace_size=workspace_size,
        lock_init_value=0,
        lock_num=lock_num,
        bs_task_type=0,
        mix_mode="aiv",
        compile_on_910_95=False,
        parallel_mode="",
        force_simt_only=False,
        shared_mem_dynamic_size=0,
        enable_auto_blockify=False,
        debug=0,
        shared=0,
    )


class _FakeNPU:
    def get_aicore_num(self):
        return 24

    def get_aivector_core_num(self):
        return 48


@pytest.fixture
def stub_npu(monkeypatch):
    monkeypatch.setattr(driver, "NPUUtils", _FakeNPU)
    monkeypatch.setattr(driver, "is_ffts_supported", lambda arch: False)
    monkeypatch.setattr(driver, "get_ascend_arch_from_env", lambda: "ascend910b")


@pytest.mark.parametrize("taskqueue", [True, False])
@pytest.mark.parametrize("workspace_size,lock_num", [
    (0, 0),
    (4096, 0),
    (0, 8),
    (4096, 8),
])
def test_launcher_ownership_matrix(stub_npu, monkeypatch, taskqueue,
                                   workspace_size, lock_num):
    monkeypatch.setenv("TRITON_ENABLE_TASKQUEUE",
                       "true" if taskqueue else "false")
    src = driver.make_launcher({}, {"a": "*fp16", "b": "i32"},
                               _metadata(workspace_size, lock_num))

    has_ws = "auto workspace = std::make_shared<LaunchWorkspace>" in src
    has_lock = "auto sync_block_lock = std::make_shared<LaunchWorkspace>" in src
    assert has_ws == (workspace_size > 0)
    assert has_lock == (lock_num > 0)

    # The submission flag must match the path, or the allocator records a
    # stream use on a path that has already drained the stream.
    if workspace_size > 0 or lock_num > 0:
        expected = "true" if taskqueue else "false"
        assert f"LaunchWorkspace>(" in src
        assert f", {expected});" in src

    # Only the direct path needs a completion fallback after a failed wait.
    expected_protect = 0 if taskqueue else int(workspace_size > 0) + int(lock_num > 0)
    assert src.count("->protect_pending_use()") == expected_protect

    # The task queue defers submission to another thread; direct launch runs
    # the handler inline.
    assert ("OpCommand::RunOpApi" in src) == (
        taskqueue and (workspace_size > 0 or lock_num > 0))
    assert ("auto launch_call = [=]() -> rtError_t" in src) == taskqueue


def test_launcher_reads_the_compiler_lock_init_key(stub_npu):
    metadata = _metadata(0, 8)
    # The compiler writes "lock_init_val"; the launcher must not silently fall
    # back to zero when a non-zero initial value is published.
    metadata.lock_init_val = 5
    src = driver.make_launcher({}, {"a": "*fp16"}, metadata)
    assert "std::vector<int64_t> lockInitData(8, 5);" in src


def test_grid_product_is_widened_and_bounded(stub_npu):
    src = driver.make_launcher({}, {"a": "*fp16"}, _metadata(4096, 8))
    assert "uint32_t blockNum4Workspace = gridX * gridY * gridZ" not in src
    assert "static_cast<uint64_t>(gridX)" in src
    assert "is not a valid launch shape" in src
    assert "overflows" in src
    # The 64-bit product must be checked before it is formed, otherwise very
    # large (invalid) grids wrap and bypass the representable-block check.
    assert "UINT32_MAX / gy" in src
    assert "UINT32_MAX / gz" in src
    # blockNum itself must not multiply in signed int.
    assert "blockNum = gridX * gridY * gridZ" not in src
    assert "static_cast<uint32_t>(blockNum4Workspace)" in src


def test_unprovable_cached_workspace_is_leaked_not_freed():
    body = _exec("torch_npu", "workspace_support")[0]
    assert "unsafeReleaseTensorImpl" in body
    assert "Triton leaked an unprovable workspace" in body
    # protect_pending_use must bind the saved launch stream, not thread TLS.
    protect = body[body.index("void protect_pending_use"):]
    protect = protect[:protect.index("rtError_t retire")]
    # Never hand the allocator an external stream wrapper: NPUEvent::record()
    # rejects it at free() time and aborts TorchNPU's release thread. The
    # deferred path must reuse the managed stream saved by the constructor
    # instead of re-reading whatever stream the current thread happens to own.
    assert "getStreamFromExternal(stream_" not in protect
    assert "getCurrentNPUStream()" not in protect
    assert "tensor_.storage().data_ptr(), current_)" in protect