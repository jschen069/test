# VBench 测评失败原因分析报告

## 一、执行命令与问题概览

- **执行命令**：
  ```bash
  ais_bench ais_bench/configs/vbench_examples/eval_vbench_standard.py --mode eval --max-num-workers 1
  ```
- **运行环境信息**（摘自日志）：
  - 视频目录：`videos_path=/home/g30024983/shangfei/vebench-result-1214`
  - 运行设备：`device=npu`（Python 3.12.13）
  - 缓存根目录：`VBENCH_CACHE_DIR=/home/g30024983/shangfei/vbench`
- **报错维度汇总**（日志目录：`logs/`）：

| 维度 | 日志文件 | 依赖模块 / 模型 | 核心报错 | 根因归类 |
| :--- | :--- | :--- | :--- | :--- |
| `object_class` | `logs/vbench_object_class.out` | GRiT (`grit_roi_heads.py`) | `OSError: Can't load tokenizer for '/home/g30024983/shangfei/vbench/bert_model/bert-base-uncased'` | 原因一：BERT 本地缓存缺失或不完整 |
| `multiple_objects` | `logs/vbench_multiple_objects.out` | GRiT (`grit_roi_heads.py`) | 同上 | 原因一：BERT 本地缓存缺失或不完整 |
| `color` | `logs/vbench_color.out` | GRiT (`grit_roi_heads.py`) | 同上 | 原因一：BERT 本地缓存缺失或不完整 |
| `spatial_relationship` | `logs/vbench_spatial_relationship.out` | GRiT (`grit_roi_heads.py`) | 同上 | 原因一：BERT 本地缓存缺失或不完整 |
| `scene` | `logs/vbench_scene.out` | Tag2Text (`tag2text.py`) | 同上 | 原因一：BERT 本地缓存缺失或不完整 |
| `human_action` | `logs/vbench_human_action.out` | UMT (`kinetics.py`) | `ModuleNotFoundError: No module named 'numpy.lib.function_base'` | 原因二：NumPy 2.x 兼容性问题 |

6 个失败维度实际上只对应 **2 个根因**；此外，所有日志中还存在一条关于缺少 `-1.mp4`～`-4.mp4` 视频的 `WARNING`（非报错退出原因，见第四节）。

---

## 二、根因一：`bert-base-uncased` 本地缓存缺失或不完整（影响 5 个维度）

### 1. 报错表现

在以下日志中均出现相同的 `OSError`：
- `logs/vbench_object_class.out`（第 68–73 行）
- `logs/vbench_multiple_objects.out`（第 72–77 行）
- `logs/vbench_color.out`（第 72–77 行）
- `logs/vbench_spatial_relationship.out`（第 72–77 行）
- `logs/vbench_scene.out`（第 47–52 行）

关键异常信息：
```text
OSError: Can't load tokenizer for '/home/g30024983/shangfei/vbench/bert_model/bert-base-uncased'.
If you were trying to load it from 'https://huggingface.co/models', make sure you don't have a local directory with the same name.
Otherwise, make sure '/home/g30024983/shangfei/vbench/bert_model/bert-base-uncased' is the correct path to a directory containing all relevant files for a BertTokenizer tokenizer.
```

### 2. 源码调用链分析

1. **GRiT 分支（`object_class` / `multiple_objects` / `color` / `spatial_relationship`）**：
   在 `benchmark/ais_bench/third_party/vbench/third_party/grit_src/grit/modeling/roi_heads/grit_roi_heads.py` 第 56–63 行（`GRiTROIHeadsAndTextDecoder.__init__`）：
   ```python
   cache_root = os.getenv("VBENCH_CACHE_DIR")
   if cache_root:
       local_bert = os.path.join(cache_root, "bert_model", "bert-base-uncased")
       tokenizer = BertTokenizer.from_pretrained(
           local_bert, do_lower_case=True, local_files_only=True
       )
   else:
       tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', do_lower_case=True)
   ```
2. **Tag2Text 分支（`scene`）**：
   在 `benchmark/ais_bench/third_party/vbench/third_party/tag2Text/tag2text.py` 第 335–341 行（`init_tokenizer`）：
   ```python
   cache_root = os.getenv("VBENCH_CACHE_DIR")
   if cache_root:
       local_bert = os.path.join(cache_root, "bert_model", "bert-base-uncased")
       tokenizer = BertTokenizer.from_pretrained(local_bert, local_files_only=True)
   else:
       tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
   ```
   并且 `Tag2Text_Caption.__init__` 第 100–106 行还会加载 `BertModel`：
   ```python
   cache_root = os.getenv("VBENCH_CACHE_DIR")
   local_bert = os.path.join(cache_root, "bert_model", "bert-base-uncased") if cache_root else None
   use_local = cache_root and local_bert and os.path.isdir(local_bert)
   if use_local:
       self.vision_multi = BertModel.from_pretrained(local_bert, config=q2l_config, add_pooling_layer=False, local_files_only=True)
   else:
       self.vision_multi = BertModel.from_pretrained('bert-base-uncased', config=q2l_config, add_pooling_layer=False)
   ```
3. **关键行为特征**：
   - 只要运行环境设置了 `VBENCH_CACHE_DIR`（当前为 `/home/g30024983/shangfei/vbench`），两处 `init_tokenizer` / `GRiTROIHeadsAndTextDecoder` 都会**直接拼接** `${VBENCH_CACHE_DIR}/bert_model/bert-base-uncased` 并以 **`local_files_only=True`** 强制从本地加载。
   - **不会**自动回退在线下载，也**未实现**文档（`vbench_cache_dependencies.md`）中提到的 `VBENCH_BERT_PATH` 环境变量读取逻辑。
   - 因此，`/home/g30024983/shangfei/vbench/bert_model/bert-base-uncased` 目录为空、不存在，或缺少 `BertTokenizer` / `BertModel` 所需文件（如 `vocab.txt`、`tokenizer_config.json`、`config.json`、`pytorch_model.bin` / `model.safetensors`）时，就会直接抛出上述 `OSError`。

### 3. 常见诱因

在 `benchmark/ais_bench/configs/vbench_examples/download_vbench_cache.sh` 第 210–231 行中：
- 脚本会先执行 `mkdir -p "${BERT_DIR}"` 创建目标目录；
- 若环境中未安装 `huggingface_hub`，脚本仅向 `stderr` 打印 `[warn] Python 环境未安装 huggingface_hub，跳过自动下载 bert-base-uncased` 并以 `sys.exit(0)` 正常退出，留下空目录；
- 若此前下载中途失败但目录下已有 `config.json`，脚本再次执行时也会直接输出 `[skip] bert-base-uncased already exists` 并跳过下载。

### 4. 排查与修复步骤

1. 检查本地目录内容是否完整：
   ```bash
   ls -la /home/g30024983/shangfei/vbench/bert_model/bert-base-uncased
   ```
   确认包含 `vocab.txt`、`tokenizer_config.json`、`tokenizer.json`、`config.json` 及权重文件（`pytorch_model.bin` 或 `model.safetensors`）。
2. 若缺失或不完整，使用 `huggingface-cli`（或人工从 HuggingFace / 镜像站下载完整仓库）补齐到该目录（参考 `benchmark/docs/source_zh_cn/extended_benchmark/lmm_generate/vbench_cache_dependencies.md` 第 401–447 行）：
   ```bash
   pip install "huggingface_hub[cli]"
   huggingface-cli download bert-base-uncased \
     --local-dir /home/g30024983/shangfei/vbench/bert_model/bert-base-uncased \
     --local-dir-use-symlinks False
   ```
   （若需通过镜像站下载，可在命令前设置 `export HF_ENDPOINT=https://hf-mirror.com`。）

---

## 三、根因二：NumPy 2.x 与 UMT 遗留导入不兼容（影响 1 个维度）

### 1. 报错表现

在 `logs/vbench_human_action.out`（第 46–68 行）中：
```text
  File "/home/g30024983/shangfei/benchmark/ais_bench/third_party/vbench/human_action.py", line 10, in <module>
    from vbench.third_party.umt.datasets.video_transforms import (
  ...
  File "/home/g30024983/shangfei/benchmark/ais_bench/third_party/vbench/third_party/umt/datasets/kinetics.py", line 5, in <module>
    from numpy.lib.function_base import disp
ModuleNotFoundError: No module named 'numpy.lib.function_base'
...
NotImplementedError: UnImplemented dimension human_action!, No module named 'numpy.lib.function_base'
```

### 2. 源码与依赖分析

1. `human_action` 导入 `vbench.third_party.umt.datasets.video_transforms` 时，会先执行包初始化文件 `umt/datasets/__init__.py` → `build.py` → `kinetics.py`。
2. `benchmark/ais_bench/third_party/vbench/third_party/umt/datasets/kinetics.py` 第 5 行（以及同目录下 `kinetics_sparse.py` 第 6 行）存在如下导入语句：
   ```python
   from numpy.lib.function_base import disp
   ```
3. 当前 Python 3.12 环境安装了 **NumPy 2.x**。NumPy 2.0 起已移除私有子模块 `numpy.lib.function_base` 以及废弃函数 `disp`，导致导入报错。
4. 仓库依赖文件 `benchmark/requirements/runtime.txt` 第 22 行明确限制了 NumPy 版本：
   ```text
   numpy>=1.23.4,<2.0.0
   ```
5. 经核查源码，`disp` 在 `kinetics.py` 和 `kinetics_sparse.py` 中**均未被调用**，属于上游 UMT 遗留的无效导入。

### 3. 修复方案

- **方案一（推荐，与仓库依赖对齐）**：降级 NumPy 至 `<2.0.0`（例如 `1.26.4`），可同时避免其他依赖模块潜在的 NumPy 2.x 兼容性问题：
  ```bash
  pip install "numpy>=1.23.4,<2.0.0"
  ```
- **方案二（若环境受限必须保留 NumPy 2.x）**：分别移除以下两处无用导入语句：
  - `benchmark/ais_bench/third_party/vbench/third_party/umt/datasets/kinetics.py` 第 5 行：`from numpy.lib.function_base import disp`
  - `benchmark/ais_bench/third_party/vbench/third_party/umt/datasets/kinetics_sparse.py` 第 6 行：`from numpy.lib.function_base import disp`

---

## 四、附带告警说明（非报错根因）

所有 6 份日志在加载模型前均打印了如下警告：
```text
WARNING!!! This required video is not found! Missing benchmark videos can lead to unfair evaluation result. The missing video is: xxx-1.mp4 / xxx-2.mp4 / xxx-3.mp4 / xxx-4.mp4
```

- **原因**：`vbench_standard` 模式在 `benchmark/ais_bench/third_party/vbench/__init__.py` 第 177–185 行默认按每条 prompt 查找 `0~4` 共 5 段视频（`{prompt}-{0..4}.mp4`），而 `/home/g30024983/shangfei/vebench-result-1214` 目录中每条 prompt 目前仅存在 `-0.mp4`。
- **影响**：该告警**不会导致任务报错退出**，但缺少 `-1`～`-4` 样本会使标准集测评样本数少于官方要求，若需与 VBench Standard 官方榜单严格对齐，建议补齐每条 prompt 对应的 5 段视频（`temporal_flickering` 若涉及 static filter，官方建议 25 段，至少保证 `0~4` 存在）。

---

## 五、修复后验证建议

1. 确认 `/home/g30024983/shangfei/vbench/bert_model/bert-base-uncased` 包含完整分词器与模型权重文件。
2. 确认 Python 环境 `numpy` 版本满足 `<2.0.0`（或已移除 `kinetics.py` / `kinetics_sparse.py` 中的 `disp` 导入）。
3. 重新执行原命令（或先针对失败维度单独测试）验证是否全部通过：
   ```bash
   ais_bench ais_bench/configs/vbench_examples/eval_vbench_standard.py --mode eval --max-num-workers 1
   ```
