实用工具
============

最后更新时间：05/19/2025（API 文档字符串是自动生成的）。

本节介绍 VERL 库中的实用函数和类。

Python 函数式工具
------------------------------

.. automodule:: verl.utils.py_functional
   :members: append_to_dict

文件系统工具
------------------------

.. automodule:: verl.utils.fs
   :members: copy_to_local

追踪工具
---------------------

.. automodule:: verl.utils.tracking
   :members: Tracking

指标工具
---------------------

.. automodule::  verl.utils.metric
   :members: reduce_metrics

检查点管理
------------------------

.. automodule:: verl.utils.checkpoint.checkpoint_manager
   :members: find_latest_ckpt_path

.. automodule:: verl.utils.checkpoint.fsdp_checkpoint_manager
   :members: FSDPCheckpointManager

数据集工具
---------------------

.. automodule:: verl.utils.dataset.rl_dataset
   :members: RLHFDataset, collate_fn

Torch 函数式工具
-----------------------------

.. automodule:: verl.utils.torch_functional
   :members: get_constant_schedule_with_warmup, masked_whiten, masked_mean, logprobs_from_logits

序列长度平衡
----------------------------

.. automodule:: verl.utils.seqlen_balancing
   :members: get_reverse_idx, rearrange_micro_batches

Ulysses 工具
--------------------

.. automodule:: verl.utils.ulysses
   :members: gather_outputs_and_unpad, ulysses_pad_and_slice_inputs

FSDP 工具
------------------

.. automodule:: verl.utils.fsdp_utils
   :members: get_fsdp_wrap_policy, get_init_weight_context_manager, init_fn, load_fsdp_model_to_gpu, load_fsdp_optimizer, offload_fsdp_model_to_cpu, offload_fsdp_optimizer,

调试工具
-------------------

.. automodule:: verl.utils.profiler
   :members: log_gpu_memory_usage, GPUMemoryLogger