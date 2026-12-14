"""Prepare user-provided spatial count data for an exploratory workbench session."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import anndata as ad
import numpy as np
from scipy import sparse


def analyze_upload(file: BinaryIO) -> ad.AnnData:
    """Read counts and compute clustering, UMAP and spatial statistics.

    Args:
        file: H5AD stream containing spatial coordinates and raw gene counts.

    Returns:
        Processed slice with unsupervised Leiden clusters and optional histology.

    Raises:
        ValueError: If the file or its spatial/count data cannot be analyzed.
    """
    from src.config_schema import load_config
    from src.preprocessing import build_spatial_graph, compute_morans_i, run_qc_and_manifold

    file.seek(0)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "upload.h5ad"
        with path.open("wb") as target:
            remaining = 100 * 1024**2
            while chunk := file.read(1024**2):
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError("文件大小上限为 100 MB。")
                target.write(chunk)
        try:
            backed = ad.read_h5ad(path, backed="r")
            with closing(backed.file):
                if not (31 <= backed.n_obs <= 5000 and 31 <= backed.n_vars <= 30000):
                    raise ValueError("请上传含 31–5,000 个 Spot、31–30,000 个基因的单切片。")
                counts = backed.layers.get("counts", backed.X)
                counts = counts.to_memory() if hasattr(counts, "to_memory") else counts[:]
                coords = np.asarray(backed.obsm.get("spatial", []), dtype=float)
                if coords.shape != (backed.n_obs, 2) or not np.isfinite(coords).all():
                    raise ValueError('obsm["spatial"] 必须包含每个 Spot 的两个有限坐标。')
                if not backed.var_names.is_unique:
                    raise ValueError("基因名有重复，请先按基因名整理表达矩阵。")
                values = counts.data if sparse.issparse(counts) else np.asarray(counts)
                if (not np.isfinite(values).all() or np.any(values < 0)
                        or np.any(values != np.rint(values))):
                    raise ValueError('需要非负整数原始计数，优先读取 layers["counts"]，否则读取 X。')
                data = ad.AnnData(X=sparse.csr_matrix(counts, dtype=np.float32),
                                  obs=backed.obs.iloc[:, :0].copy(), var=backed.var.iloc[:, :0].copy())
                data.obs_names_make_unique()
                data.obsm["spatial"] = coords
                meta = backed.uns.get("spatial_meta", {})
                if not meta and backed.uns.get("spatial"):
                    libraries = backed.uns["spatial"]
                    if len(libraries) == 1:
                        library = next(iter(libraries.values()))
                        meta = {"hires_image": library.get("images", {}).get("hires"),
                                "scalefactor": library.get("scalefactors", {}).get("tissue_hires_scalef", 1)}
                if meta.get("hires_image") is not None:
                    image = np.asarray(meta["hires_image"])
                    scale = float(meta.get("scalefactor", 1))
                    if (image.ndim != 3 or image.shape[2] not in (3, 4) or image.size == 0
                            or max(image.shape[:2]) > 4096 or not np.isfinite(image).all()
                            or not np.isfinite(scale) or scale <= 0):
                        raise ValueError("H&E 底图需要 RGB/RGBA 图像、有效缩放比例，且每边不超过 4096 像素。")
                    image = image[..., :3]
                    if np.issubdtype(image.dtype, np.floating) and image.max() <= 1:
                        image = image * 255
                    data.uns["spatial_meta"] = {"hires_image": np.clip(image, 0, 255).astype(np.uint8), "scalefactor": scale}
        except (OSError, TypeError, KeyError) as error:
            raise ValueError("无法读取该 H5AD 文件，请用 AnnData 重新导出。") from error

    cfg = load_config()
    # Small targeted panels cannot meet the full transcriptome default.
    minimum_genes = min(cfg.qc.min_genes, max(1, data.n_vars // 5)) if data.n_vars < cfg.qc.min_genes else cfg.qc.min_genes
    cfg.qc.min_genes = minimum_genes
    try:
        data = run_qc_and_manifold(data, cfg)
    except ValueError as error:
        raise ValueError(f"质控或降维未完成（至少 {cfg.qc.min_counts} reads、{minimum_genes} 个检出基因，"
                         f"线粒体比例不超过 {cfg.qc.max_mt_pct:g}%）。{error}") from error
    build_spatial_graph(data, cfg.spatial.n_neighbors, cfg.spatial.sigma)
    compute_morans_i(data)
    return data
