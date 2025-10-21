# 升级到 vllm >= 0.7

请注意：verl+vllm 0.8.3 已稳定，请参阅 ``docs/README_vllm0.8.md`` 获取升级指南。

## 安装

请注意：在撰写本文时，verl+vllm 0.7.x 支持用于训练的 **FSDP** 和用于放映的 **vLLM**。

```
# 创建 conda 环境
conda create -n verl python==3.10
conda activate verl

# 安装 verl
git clone https://github.com/volcengine/verl.git
cd verl
pip3 install -e .

# 安装最新稳定版 vLLM
pip3 install vllm==0.7.3

# 安装 flash-attn
pip3 install flash-attn --no-build-isolation

```

请注意，如果您安装的是较低版本的 vLLM（0.7.0、0.7.1、0.7.2），在执行完上述步骤后，需要手动对 vLLM（安装后的路径是 `/path/to/site-packages/vllm`）进行一些微小的修改：

- vllm/distributed/parallel_state.py：删除以下断言：

```
if (world_size
        != tensor_model_parallel_size * pipeline_model_parallel_size):
    raise RuntimeError(
        f"world_size ({world_size}) is not equal to "
        f"tensor_model_parallel_size ({tensor_model_parallel_size}) x "
        f"pipeline_model_parallel_size ({pipeline_model_parallel_size})")

```

- vllm/executor/uniproc_executor.py：将 `local_rank = rank` 改为 `local_rank = int(os.environ["LOCAL_RANK"])`
- vllm/model_executor/model_loader/weight_utils.py：删除 `pt_weights_iterator` 中的 `torch.cuda.empty_cache()`

## 功能

### 使用 cuda graph

安装完成后，即可使用 FSDP 作为训练后端。默认情况下，`enforce_eager` 设置为 True，这将禁用 cuda graph。要启用 vLLM>=0.7 的 cuda graphs 和 sleep 模式，请在 bash 脚本中添加以下行：

```
actor_rollout_ref.rollout.enforce_eager=False \
actor_rollout_ref.rollout.free_cache_engine=True \

```

对于像 examples/ppo_trainer/run_qwen2-7b_seq_balance.sh 这样的典型任务，使用 vLLM0.7.0 的放映生成时间为 85 秒。通过启用 cudagraph，生成时间进一步缩短到 62 秒。

**注意**：目前，如果 vLLM>=0.7 中的 `SamplingParams` 的 `n` 大于 1，在使用 vLLM 的 V0 引擎时，放映生成时间的稳定性可能存在性能问题（某些迭代会看到生成时间激增）。

### 使用 vLLM V1 引擎

使用 vLLM V1 引擎可以避免不稳定性问题并获得额外的性能提升。要使用 V1 引擎，您可以先卸载之前安装的 vLLM，然后按照以下步骤安装新版本。

```
git clone https://github.com/vllm-project/vllm.git
cd vllm
git checkout 2275784
sed -i "903a\    data_parallel_size = world_size // pipeline_model_parallel_size // tensor_model_parallel_size" ./vllm/distributed/parallel_state.py
VLLM_USE_PRECOMPILED=1 pip install --editable .
```

然后，您可以通过设置 `export VLLM_USE_V1=1` 来启用 V1 引擎。在一些基准测试中，V1 引擎相比 vLLM V0 引擎显示出 1.5 倍的速度提升。
verl main 分支已支持 vLLM V1 引擎。