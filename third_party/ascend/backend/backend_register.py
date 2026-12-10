# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import os
from typing import Callable, Dict


class BackendStrategyRegistry:

    def __init__(self):
        self.strategies: Dict[str:Dict[str, Callable]] = {}

    def register(self, category: str, method: str):

        def decorator(func: Callable):
            if category not in self.strategies:
                self.strategies[category] = {}
            if method in self.strategies[category]:
                raise ValueError(f"Strategy {method} already registered")
            self.strategies[category][method] = func
            return func

        return decorator

    def execute_func(self, category, method, *args, **kwargs):
        if category not in self.strategies:
            raise ValueError(f"Strategy {category} not registered")
        if method not in self.strategies[category]:
            raise ValueError(f"Strategy {method} not registered")
        return self.strategies[category][method](*args, **kwargs)

    def list_categories(self):
        return list(self.strategies.keys())

    def list_methods(self, category):
        if category not in self.strategies:
            raise ValueError(f"Strategy {category} not registered")
        return list(self.strategies[category].keys())


class _LazyBackendStrategyRegister:

    def __init__(self):
        self._instance = None

    def _get_instance(self):
        if self._instance is None:
            self._instance = BackendStrategyRegistry()
        return self._instance

    def register(self, *args, **kwargs):
        return self._get_instance().register(*args, **kwargs)

    def execute_func(self, *args, **kwargs):
        return self._get_instance().execute_func(*args, **kwargs)


backend_strategy_registry = _LazyBackendStrategyRegister()


@backend_strategy_registry.register("mindspore", "version_hash")
def version_hash():
    import mindspore
    return [str(mindspore.version)]


@backend_strategy_registry.register("torch_npu", "version_hash")
def version_hash():
    import torch
    import torch_npu
    return [torch.version.git_version, torch_npu.version.git_version]


@backend_strategy_registry.register("mindspore", "cxx_abi")
def get_mindspore_cxx_abi():
    return 0


@backend_strategy_registry.register("torch_npu", "cxx_abi")
def get_torch_cxx_abi():
    import torch
    return 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0


@backend_strategy_registry.register("mindspore", "type_convert")
def type_convert():
    import mindspore
    import numpy as np
    MINDSPORE_TO_NUMPY_DTYPE = {
        mindspore.float32: np.float32,
        mindspore.float64: np.float64,
        mindspore.float16: np.float16,
        mindspore.int8: np.int8,
        mindspore.uint8: np.uint8,
        mindspore.int16: np.int16,
        mindspore.int32: np.int32,
        mindspore.int64: np.int64,
        mindspore.bool: np.bool_,
        mindspore.complex64: np.complex64,
        mindspore.complex128: np.complex128,
    }
    return MINDSPORE_TO_NUMPY_DTYPE


@backend_strategy_registry.register("torch_npu", "type_convert")
def type_convert():
    import torch
    import numpy as np
    TORCH_TO_NUMPY_DTYPE = {
        torch.float32: np.float32,
        torch.float64: np.float64,
        torch.float16: np.float16,
        torch.int8: np.int8,
        torch.uint8: np.uint8,
        torch.int16: np.int16,
        torch.int32: np.int32,
        torch.int64: np.int64,
        torch.bool: np.bool_,
        torch.complex64: np.complex64,
        torch.complex128: np.complex128,
    }
    return TORCH_TO_NUMPY_DTYPE


@backend_strategy_registry.register("mindspore", "get_device_interface")
def get_device_interface():
    import mindspore
    return mindspore


@backend_strategy_registry.register("torch_npu", "get_device_interface")
def get_device_interface():
    import torch
    return torch.npu


@backend_strategy_registry.register("mindspore", "get_empty_tensor")
def get_empty_tensor(size):
    import mindspore
    return mindspore.mint.empty(size, dtype=mindspore.int32)


@backend_strategy_registry.register("torch_npu", "get_empty_tensor")
def get_empty_tensor(size):
    import torch
    return torch.empty(size, dtype=torch.int32, device='npu')


@backend_strategy_registry.register("mindspore", "get_tensor_params_shape")
def get_tensor_params_shape(*args):
    import mindspore
    tensor_params = [arg for arg in args if isinstance(arg, mindspore.Tensor)]
    tensor_params_shape = []
    for t in tensor_params:
        tensor_params_shape.append([s for s in t.shape])
    return tensor_params_shape


@backend_strategy_registry.register("torch_npu", "get_tensor_params_shape")
def get_tensor_params_shape(*args):
    import torch
    tensor_params = [arg for arg in args if isinstance(arg, torch.Tensor)]
    tensor_params_shape = []
    for t in tensor_params:
        tensor_params_shape.append([s for s in t.shape])
    return tensor_params_shape


@backend_strategy_registry.register("mindspore", "get_cc_cmd")
def get_cc_cmd(build_pch):
    import mindspore
    mindspore_path = os.path.dirname(os.path.realpath(mindspore.__file__))
    cc_cmd = [
        f"-I{mindspore_path}",
        f"-I{os.path.join(mindspore_path, 'include/')}",
        f"-I{os.path.join(mindspore_path, 'include/third_party')}",
        f"-I{os.path.join(mindspore_path, 'include/third_party/robin_hood_hashing')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/core')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/core/include')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/core/mindrt/include')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/ccsrc')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/ccsrc/include')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/ops')}",
        f"-I{os.path.join(mindspore_path, 'include/mindspore/ops/include')}",
        f"-D_GLIBCXX_USE_CXX11_ABI={get_mindspore_cxx_abi()}",
        "-DENABLE_FAST_HASH_TABLE=1",
    ]
    if not build_pch:
        cc_cmd += [
            f"-L{os.path.join(mindspore_path, 'lib')}",
            f"-lmindspore_pynative_utils",
        ]
    return cc_cmd


@backend_strategy_registry.register("torch_npu", "get_cc_cmd")
def get_cc_cmd(build_pch):
    import torch
    import torch_npu
    torch_path = os.path.dirname(os.path.realpath(torch.__file__))
    torch_npu_path = os.path.dirname(os.path.realpath(torch_npu.__file__))
    cc_cmd = [
        f"-I{os.path.join(torch_path, 'include')}",
        f"-I{os.path.join(torch_npu_path, 'include')}",
        f"-D_GLIBCXX_USE_CXX11_ABI={get_torch_cxx_abi()}",
    ]
    if not build_pch:
        cc_cmd += [
            f"-L{os.path.join(torch_npu_path, 'lib')}",
            f"-ltorch_npu",
        ]
    return cc_cmd


@backend_strategy_registry.register("mindspore", "get_current_device")
def get_current_device():
    import mindspore
    return mindspore.get_current_device().device_id


@backend_strategy_registry.register("torch_npu", "get_current_device")
def get_current_device():
    import torch
    import torch_npu
    return torch.npu.current_device()


@backend_strategy_registry.register("mindspore", "set_current_device")
def set_current_device(device_id):
    import mindspore
    return mindspore.set_device("Ascend", device_id)


@backend_strategy_registry.register("torch_npu", "set_current_device")
def set_current_device(device_id):
    import torch
    import torch_npu
    return torch.npu.set_device(device_id)


@backend_strategy_registry.register("mindspore", "get_current_stream")
def get_current_stream(device):
    import mindspore
    try:
        return mindspore.current_stream().stream_ptr()
    except Exception:
        return mindspore.current_stream().id


@backend_strategy_registry.register("torch_npu", "get_current_stream")
def get_current_stream(device):
    import torch
    import torch_npu
    if device is None:
        device = torch.npu.current_device()
    if hasattr(torch_npu._C, "_npu_getCurrentRawStreamNoWait"):
        from torch_npu._C import _npu_getCurrentRawStreamNoWait
        return _npu_getCurrentRawStreamNoWait(device)
    else:
        from torch_npu._C import _npu_getCurrentRawStream
        return _npu_getCurrentRawStream(device)


@backend_strategy_registry.register("mindspore", "header_file")
def header_file(enable_taskqueue):
    return f'''#include "include/utils/device_manager_conf.h"
#include "include/runtime/hardware_abstract/device_context/device_context_manager.h"
#include "include/mindspore/ops/kernel/ascend/aclnn/pyboost_impl/aclnn_utils.h"
{'#include "include/pynative/utils/runtime/op_executor.h"' if {enable_taskqueue} else ''}
{'#include "include/runtime/pipeline/pipeline.h"' if {enable_taskqueue} else ''}'''


@backend_strategy_registry.register("torch_npu", "header_file")
def header_file(enable_taskqueue):
    return f'''#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUWorkspaceAllocator.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>
#include <acl/error_codes/rt_error_codes.h>
#include <c10/core/DeviceGuard.h>
#include <cstdio>
#include <cstdlib>
#include <memory>
{'#include <torch_npu/csrc/framework/OpCommand.h>' if {enable_taskqueue} else ''}'''


@backend_strategy_registry.register("mindspore", "workspace_support")
def workspace_support():
    return "", "workspace_addr_ptr", ""


@backend_strategy_registry.register("torch_npu", "workspace_support")
def workspace_support():
    return r"""
// Owns the compiler scratch buffer from allocation until the device has
// finished using it. The launcher passes data() to the unchanged kernel ABI.
// Cached allocations stay in an at::Tensor. On the task-queue path the tensor
// carries a recorded stream use so TorchNPU's caching allocator retires the
// block through its own event queue; the synchronous path drains the stream
// before release and therefore records nothing.
// Uncached allocations are paired with a CANN event recorded on the launch
// stream; the block is freed only after that event (or a full stream wait
// when recording failed) proves completion.
class LaunchWorkspace {
 public:
  enum class State {
    ALLOCATED,
    SUBMITTED,
    RECORDED,
    COMPLETED,
    RECORD_FAILED,
    SYNC_FAILED,
    DESTROY_FAILED,
    FREE_FAILED,
    UNKNOWN_COMPLETION,
    FREED,
  };

  LaunchWorkspace(uint64_t size, aclrtStream stream, bool async_submission)
      : stream_(stream), current_(c10_npu::getCurrentNPUStream()) {
    static const bool force_uncached = [] {
      const char* value = std::getenv("PYTORCH_NO_NPU_MEMORY_CACHING");
      return value && std::strtol(value, nullptr, 10) != 0;
    }();
    // Save the managed stream object captured on the submitting thread. Every
    // later allocator interaction reuses this object, so a deferred release
    // can never accidentally observe a different thread's stream.
    TORCH_CHECK(current_.stream(false) == stream_,
                "Triton workspace stream is not the current NPU stream");
    device_ = current_.device();
    TORCH_CHECK(size > 0, "Triton workspace size must be positive");
    TORCH_CHECK(size <= INT64_MAX - 32, "Triton workspace size is out of range");
    // Graph capture must use the caching allocator's private pool. An uncached
    // allocation would not be captured and replay would see a stale pointer.
    if (!force_uncached ||
        c10_npu::captureStatusMayInitCtx(stream_) != c10_npu::CaptureStatus::None) {
      tensor_ = at::empty(static_cast<int64_t>(size),
                          at::TensorOptions().device(device_).dtype(at::kByte));
      // The task queue submits the kernel on TorchNPU's release thread after
      // this constructor returns, so program order no longer orders the block's
      // release: a later allocation on the same device could take it over before
      // the queued kernel runs. Recording the stream makes the allocator defer
      // reuse behind an event. Direct launch submits inline and drains the
      // stream before this owner is destroyed (and during graph capture the
      // allocator already defers the block until the capture ends), so that
      // path needs no allocator event and pays no per-launch event cost.
      if (async_submission) {
        // Record the torch_npu-managed stream object, not
        // getStreamFromExternal(): at free() time the allocator replays the
        // recorded uses through NPUEvent::record(), which rejects external
        // stream wrappers with "External NPU stream is not supported" and
        // would abort the release thread. `current_` is the managed stream and
        // the constructor already proved it wraps the same rtStream_t.
        c10_npu::NPUCachingAllocator::recordStream(
            tensor_.storage().data_ptr(), current_);
      }
      data_ = tensor_.data_ptr();
      state_ = State::ALLOCATED;
      return;
    }
    auto status = aclrtCreateEventWithFlag(&event_, ACL_EVENT_SYNC);
    TORCH_CHECK(status == ACL_SUCCESS, "Triton workspace event creation failed: ", status);
    status = aclrtMallocAlign32(&data_, size + 32, ACL_MEM_MALLOC_HUGE_FIRST);
    if (status != ACL_SUCCESS) {
      const auto destroy_status = aclrtDestroyEvent(event_);
      if (destroy_status != ACL_SUCCESS) {
        std::fprintf(stderr, "Triton workspace event cleanup failed: %d\n",
                     static_cast<int>(destroy_status));
        state_ = State::DESTROY_FAILED;
      }
      TORCH_CHECK(false, "Triton workspace allocation failed: ", status);
    }
    state_ = State::ALLOCATED;
  }

  LaunchWorkspace(const LaunchWorkspace&) = delete;
  LaunchWorkspace& operator=(const LaunchWorkspace&) = delete;

  void* data() const noexcept { return data_; }

  // Called when the synchronous launcher cannot prove that the stream drained
  // (anything but ACL_ERROR_RT_STREAM_CAPTURED). The kernel may still be in
  // flight, so hand the cached block to the allocator's event queue instead of
  // letting the Tensor release it for immediate reuse.
  void protect_pending_use() noexcept {
    if (event_ != nullptr || !tensor_.defined()) {
      return;
    }
    try {
      // protect_pending_use is only emitted for the direct (task queue off)
      // path, which submits inline on the calling thread. Even so, reuse the
      // managed stream captured in the constructor rather than re-reading TLS,
      // so the recorded use is provably the stream the kernel was sent to.
      // Do not use getStreamFromExternal() here: the allocator later replays
      // this use through NPUEvent::record(), which rejects external stream
      // wrappers and would terminate the process.
      c10_npu::NPUCachingAllocator::recordStream(
          tensor_.storage().data_ptr(), current_);
      state_ = State::SUBMITTED;
    } catch (...) {
      state_ = State::UNKNOWN_COMPLETION;
      std::fprintf(stderr,
                   "Triton could not protect a pending workspace; leaking the block\n");
    }
  }

  // Called immediately after the kernel launch attempt. A failed launch may
  // still have put work on the stream, so event recording is attempted even
  // when launch_status is not RT_ERROR_NONE. Retirement is bookkeeping: its
  // failure is logged and never promoted into a launch failure, because
  // TorchNPU would clear the task queue and drop unrelated pending work.
  rtError_t retire(rtError_t launch_status) {
    if (event_ == nullptr) {
      state_ = State::SUBMITTED;
      return launch_status;
    }
    state_ = State::SUBMITTED;
    const auto status = aclrtRecordEvent(event_, stream_);
    if (status == ACL_SUCCESS) {
      state_ = State::RECORDED;
      return launch_status;
    }
    state_ = State::RECORD_FAILED;
    // A failed record does not prove that nothing reached the stream. A full
    // stream wait is the only remaining completion proof.
    std::fprintf(stderr, "Triton workspace event record failed: %d\n", static_cast<int>(status));
    if (aclrtSynchronizeStream(stream_) == ACL_SUCCESS) {
      state_ = State::COMPLETED;
    } else {
      state_ = State::SYNC_FAILED;
    }
    return launch_status;
  }

  ~LaunchWorkspace() noexcept {
    // Destructors must never throw: c10::DeviceGuard's constructor can, and in
    // the task-queue path this body runs on TorchNPU's release thread where an
    // escaping exception would call std::terminate. If completion cannot be
    // proven, leaking the block is the only outcome that cannot corrupt a
    // later allocation. The cached member Tensor releases after this body; on
    // the task-queue path its own recorded stream use (and on an unexpected
    // synchronous failure, protect_pending_use) is what protects that path.
    try {
      if (event_ == nullptr) {
        if (state_ == State::UNKNOWN_COMPLETION && tensor_.defined()) {
          // No allocator stream use ever covered this block, so releasing the
          // Tensor here would return memory to the pool while the device may
          // still be reading it. Detach the TensorImpl from the owner and leak
          // the block deliberately; a leak cannot corrupt a later allocation.
          (void)tensor_.unsafeReleaseTensorImpl();
          std::fprintf(stderr,
                       "Triton leaked an unprovable workspace instead of freeing it\n");
        }
        state_ = State::FREED;
        return;
      }
      const c10::DeviceGuard guard(device_);
      bool complete = false;
      if (state_ == State::RECORDED) {
        complete = aclrtSynchronizeEvent(event_) == ACL_SUCCESS;
        state_ = complete ? State::COMPLETED : State::SYNC_FAILED;
      } else if (state_ == State::COMPLETED) {
        complete = true;
      } else {
        // retire() was skipped or failed. Only a successful stream wait proves
        // that the buffer is no longer used by the device.
        complete = aclrtSynchronizeStream(stream_) == ACL_SUCCESS;
        state_ = complete ? State::COMPLETED : State::UNKNOWN_COMPLETION;
      }
      if (!complete) {
        std::fprintf(stderr,
                     "Triton could not confirm workspace completion; leaking the block\n");
        return;
      }
      if (aclrtFree(data_) != ACL_SUCCESS) {
        state_ = State::FREE_FAILED;
        std::fprintf(stderr, "Triton could not free the workspace; leaking the block\n");
        return;
      }
      data_ = nullptr;
      if (aclrtDestroyEvent(event_) != ACL_SUCCESS) {
        state_ = State::DESTROY_FAILED;
        std::fprintf(stderr,
                     "Triton could not destroy the workspace event; leaking the handle\n");
        return;
      }
      event_ = nullptr;
      state_ = State::FREED;
    } catch (...) {
      state_ = State::UNKNOWN_COMPLETION;
      std::fprintf(stderr, "Triton workspace cleanup raised; leaking the block\n");
    }
  }

 private:
  at::Tensor tensor_;
  c10::Device device_{at::kPrivateUse1, 0};
  aclrtStream stream_;
  c10_npu::NPUStream current_;
  aclrtEvent event_ = nullptr;
  void* data_ = nullptr;
  State state_ = State::ALLOCATED;
};
""", "workspace->data()", "ret = workspace->retire(ret);"


@backend_strategy_registry.register("mindspore", "allocate_memory")
def allocate_memory(size, stream, async_submission=True):
    # MindSpore keeps its MemBlock allocation and exposes the raw pointer to
    # workspace_addr_ptr; there is no owner to retire. The block is a local of
    # the launcher, so the launcher must run inline and drain the stream before
    # that local goes out of scope (see defer_submission in driver.py).
    return f'''auto work_ptr = std::make_shared<mindspore::kernel::pyboost::MemBlock>(device_context, {size}, reinterpret_cast<uint64_t>({stream}));
    workspace_addr_ptr = work_ptr->ptr_;'''


@backend_strategy_registry.register("torch_npu", "allocate_memory")
def allocate_memory(size, stream, async_submission):
    return (
        f"auto workspace = std::make_shared<LaunchWorkspace>"
        f"({size}, {stream}, {async_submission});"
    )


@backend_strategy_registry.register("mindspore", "allocate_sync_block_lock")
def allocate_sync_block_lock(size, stream, async_submission=True):
    return f'''auto sync_ptr = std::make_shared<mindspore::kernel::pyboost::MemBlock>(device_context, {size}, reinterpret_cast<uint64_t>({stream}));
    syncBlockLock_ptr = sync_ptr->ptr_;'''


@backend_strategy_registry.register("torch_npu", "allocate_sync_block_lock")
def allocate_sync_block_lock(size, stream, async_submission):
    # The sync-block lock is compiler scratch memory just like the workspace.
    # It must be owned through submission instead of being derived from a
    # temporary Tensor. Reuse the same owner so both buffers share one audited
    # lifecycle implementation.
    return f'''auto sync_block_lock = std::make_shared<LaunchWorkspace>({size}, {stream}, {async_submission});
    void *syncBlockLock_ptr = sync_block_lock->data();'''


@backend_strategy_registry.register("mindspore", "pre_launch")
def pre_launch(first_call):
    if first_call:
        return '''static auto device_context = mindspore::device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({mindspore::device::DeviceType::kAscend, mindspore::DeviceManagerConf::GetInstance()->device_id()});
        device_context->device_res_manager_->BindDeviceToCurrentThread(false);'''
    else:
        return '''device_context->device_res_manager_->BindDeviceToCurrentThread(false);'''


@backend_strategy_registry.register("torch_npu", "pre_launch")
def pre_launch(first_call):
    return ""


@backend_strategy_registry.register("mindspore", "async_launch")
def async_launch(func, needs_owner=False):
    return f'''mindspore::runtime::OpExecutor::DispatchLaunchTask({func});'''


@backend_strategy_registry.register("torch_npu", "async_launch")
def async_launch(func, needs_owner=False):
    if needs_owner:
        # RunOpApi moves the handler (and the workspace owner captured by it)
        # into TorchNPU's release path. SetCustomHandler(...).Run() executes the
        # handler in COMPILE_AND_EXECUTE mode, which does not transfer it.
        return f"at_npu::native::OpCommand::RunOpApi(name, std::move({func}));"
    return f'''at_npu::native::OpCommand cmd;
    cmd.Name(name.c_str()).SetCustomHandler({func}).Run();'''
