# SpatialCytoScope

SpatialCytoScope 是一个空间转录组分析工作台。它把组织切片、空间 Spot、基因表达和微区（ROI）统计放在同一界面中。示例流程使用两张合成切片，对比仅依赖表达 PCA 的 Baseline 与使用空间近邻图的 Spatial-GAT-AE。也可以上传自己的切片进行无监督探索。

## 快速开始

在仓库根目录运行以下命令。建议用 Python 3.11 创建虚拟环境。CPU 可以运行示例，无需 GPU。首次安装依赖需要联网，之后合成数据流程可以离线运行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.data_loader --mode synthetic
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m src.models.spatial_gat
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

macOS 或 Linux 可先运行 `python3 -m venv .venv` 和 `source .venv/bin/activate`，再将上述安装和运行命令中的 `.\.venv\Scripts\python.exe` 换成 `python`。

打开 [工作台](http://localhost:8501)。若端口已被占用，在启动命令末尾加 `--server.port 8503`，再访问对应端口。训练集与测试集均由脚本生成，模型权重写入 `data/processed/models/`。首次运行 UMAP 可能因 Numba 编译而较慢。

## 功能验收

1. 在侧栏切换 Train / Test、Baseline / Spatial-GAT-AE，观察组织分型、单基因表达和示例切片的细胞浸润。Spatial-GAT 使用其潜在嵌入计算 UMAP，Baseline 与上传切片使用基于表达 PCA 的 UMAP。
2. 调节 H&E 透明度、Spot 不透明度与半径，检查组织底图和散点叠加。UMAP 工具栏支持缩放、平移和复位。
3. 在组织画布上套索或框选部分 Spot，查看 ROI 与背景的差异表达。点击「清空圈选」后可按结构域或聚类选择 ROI。展开「Top 8 差异表达统计」即可下载 CSV。
4. 切到「上传数据」，选择本地 `.h5ad` 后点击「分析切片」。可以先用管线生成的 `data/processed/slice_test.h5ad` 验证上传流程。

## 上传数据要求

| 项目 | 要求 |
| --- | --- |
| 文件 | 单切片 AnnData `.h5ad`，最大 100 MB |
| 大小 | 31–5,000 个 Spot，31–30,000 个基因。质控后需至少 31 个 Spot 和 31 个保留基因 |
| 空间坐标 | `obsm["spatial"]`，每个 Spot 有一对有限的 `(x, y)` 坐标 |
| 表达计数 | 优先读取 `layers["counts"]`，否则读取 `X`。需要非负整数原始计数，且基因名唯一 |
| H&E 底图 | 可选。可使用 `uns["spatial_meta"]` 中的 `hires_image` 与 `scalefactor`，或单文库的 Visium `uns["spatial"]`。支持 RGB/RGBA，每边最多 4096 像素 |

上传切片在当前 Streamlit 会话中分析，支持质控、Leiden 聚类、UMAP、Moran’s I 空间高变基因与 ROI 差异表达。上传模式暂未接入细胞比例预测或监督分型。H&E 缺失时仍可在空间散点图上圈选。仓库另有真实 Visium 下载入口，加载器提供基于标志基因的参考标签。

## API 与容器

生成示例数据后，可以在另一个终端启动 API。以下命令使用前面创建的 Windows 虚拟环境。

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

打开 [API 文档](http://localhost:8000/docs)。如需在工作台调用服务，在侧栏选择「FastAPI 模式」并填写 API 地址。API 读取已生成的示例切片，上传分析由 Streamlit 本地模式处理。

| 方法 | 路径 | 功能 |
| --- | --- | --- |
| GET | `/api/v1/health` | 服务状态和已加载切片 |
| GET | `/api/v1/slice/{slice_name}/summary` | Spot 数、基因、空间高变基因和模型指标 |
| POST | `/api/v1/slice/{slice_name}/roi_analysis` | ROI 差异表达与平均细胞比例 |

切片名称为 `slice_train` 或 `slice_test`。ROI 请求使用从 0 开始的 `spot_indices`，`model_type` 可选 `spatial_gat` 或 `baseline`。圈选后须留有背景 Spot。

仓库提供 `docker compose up --build` 配置，默认映射工作台 `8501` 和 API `8000`。首次构建会安装依赖并生成、训练示例数据。Compose 配置已校验，镜像构建与容器启动尚未实测。

## 复现与评估

完成示例训练后，在已激活的虚拟环境中运行：

```powershell
python -m src.evaluation
python -m pytest -q tests/test_pipeline.py
```

评估命令生成 [评估报告](EVALUATION_REPORT.md) 和 [`docs/figures/`](docs/figures/) 下的图表、CSV 源数据。冻结模型在独立合成测试切片上的结果如下：

| 测试集模型 | ARI ↑ | Macro-F1 ↑ | 解卷积 RMSE ↓ | PAS ↓ |
| --- | ---: | ---: | ---: | ---: |
| Baseline，共享训练 PCA 基底 | 0.6215 | 0.8088 | 0.0432 | 17.83% |
| Spatial-GAT-AE | 0.5953 | 0.7093 | 0.0966 | 0.92% |

Spatial-GAT-AE 的异常 Spot 更少，Baseline 在共享训练 PCA 的对照中有更高的分类分数和更低的解卷积误差。报告也保留了原管线中测试切片单独拟合 PCA 的 Baseline 结果；该结果与共享训练基底的对照应分开解读。实验仅使用一对共享组织几何模板的合成切片，尚未验证在真实患者切片上的泛化。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [`config/config.yaml`](config/config.yaml) | 随机种子、质控、空间图和训练参数 |
| [`src/data_loader.py`](src/data_loader.py)、[`src/preprocessing.py`](src/preprocessing.py) | 切片生成、质控、降维、空间图与 Moran’s I |
| [`src/models/`](src/models/) | PCA Baseline 和纯 PyTorch 稀疏图注意力模型 |
| [`app/`](app/) | Streamlit 工作台、上传分析与 FastAPI |
| [`src/evaluation.py`](src/evaluation.py)、[`tests/test_pipeline.py`](tests/test_pipeline.py) | 跨切片评估和单元测试 |
