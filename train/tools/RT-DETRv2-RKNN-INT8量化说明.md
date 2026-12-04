# RT-DETRv2 → RKNN INT8 量化说明

入口：`scanly/train/tools/convert_rtdetr_rknn.py`  
关联设计：`scanly/doc/02-dr/缺陷训练/09.RT-DETRv2导出RKNN.md`

## 做什么

对已导出的 **RKNN 友好 ONNX**（单输入 `images` → `pred_logits` / `pred_boxes`）做 **训练后量化（PTQ，Post-Training Quantization）**，生成 INT8 `.rknn`，目标平台 `rk3588`。

| 项 | 说明 |
|:---|:---|
| 要不要重训 | **不要** |
| 要不要全量训练集 | **不要**；从 VOC `train` 抽一部分作校准即可 |
| 要不要标签 | 量化过程 **不读框标签**；抽样时只用标注判断「是否含交付类」以便优先入选 |
| 默认校准源 | `scanly/样本数据/cam-all-1105-voc/train` |
| 默认张数 | `CALIB_N=100`（`CALIB_SEED=42` 可复现） |
| 产物名 | `rtdetr_rknn_imgsz{边长}_i8.rknn`（fp 为 `_fp`） |

## 校准集怎么抽

1. 读 `VOC_CALIB_DIR/JPEGImages`。
2. 若存在同名 `Annotations/*.xml`，优先保留含 `CLASS_NAMES`（默认 GlueSeam / Tackless / GlueGap）的图。
3. 固定 `CALIB_SEED` 打乱后取前 `CALIB_N` 张。
4. 每张图按与推理一致的方式处理：BGR→RGB，拉伸到 `IMGSZ×IMGSZ`，写成 **RGB uint8 `.npy`，形状 `(1,3,H,W)` NCHW**（toolkit2 对 npy 要求 nchw；避免 JPEG+OpenCV 拧通道）；文件名用 `0000.npy`（无空格）。
5. 写出：
   - `OUT_DIR/calib/images/*.npy`
   - `OUT_DIR/calib/dataset.txt`（每行一张绝对路径，供 toolkit2）
   - `OUT_DIR/calib/calib_meta.json`（抽样元数据）

## 怎么跑

改脚本末尾 `__main__` 变量后运行（本机导出 + 3588 转换推荐）：

| 变量 | 建议 |
|:---|:---|
| `DO_QUANTIZATION` | `True` |
| `VOC_CALIB_DIR` | `…/cam-all-1105-voc/train` |
| `CALIB_N` | `100`（可 50～200） |
| `DO_EXPORT` / `DO_CONVERT` / `DO_SMOKE` | 按需 |
| `RUN_CONVERT_ON` | `remote`（板上 toolkit2）或本机有 toolkit2 时用 `local` |
| `RK3588_SSH_PASS` | 仅环境变量，勿写入脚本 |

远端模式会把 `calib/` 一并 scp 到板子，并在板上重写 `dataset.txt` 为远端路径后再 `build(do_quantization=True)`。

关闭量化：`DO_QUANTIZATION=False`，产物名为 `*_fp.rknn`。

## 预处理约定（须与推理一致）

| 项 | 值 |
|:---|:---|
| 颜色 | RGB uint8 |
| 归一化 | `mean=[0,0,0]`，`std=[255,255,255]`（等价 /255） |
| 尺寸 | 直接拉伸到 `IMGSZ`（与 `RtdetrRknnSession` 相同） |
| toolkit | 尽量 `quant_img_RGB2BGR=False`（旧版无该参数时已打日志） |

## 验收建议

1. 转换成功：得到非空 `*_i8.rknn`，冒烟能出框。
2. **时延**：与现网 fp 包同图对比 `rknn.inference` / 服务 `elapsed_ms`（预期明显低于约 320～350 ms）。
3. **精度**：同一测试集（如 `样本数据/测试/glueSeam&tackless`）对比检出框与分数；掉太多可加大 `CALIB_N` 或换更贴产线的校准图，仍不够再考虑 QAT。

## 实测记录（v3.3.16 @640，同图，3588 NPU）

| 包 | 体积 | `inference` mean | 同图 max score / dets@0.1 | 结论 |
|:---|---:|---:|:---|:---|
| fp（现网） | ~51 MB | ~343 ms | 0.46 / 7 | 可用 |
| 纯 INT8 PTQ | ~29 MB | ~209 ms（约 1.6×） | ~0.03 / 0 | **分数塌掉，不可用** |
| INT8 + `auto_hybrid` | ~50 MB | ~300 ms（约 1.14×） | 0.17 / 分数分布异常 | **加速有限且精度不达标** |

说明：RT-DETRv2 注意力对 PTQ 很敏感；当前默认 `AUTO_HYBRID=1`。边端现网请继续用 **fp** `.rknn`，直到混精/QAT 或换 YOLO 骨干验收通过。

## 不做

- 不在量化步骤里重新训练或改 `.pth`
- 不把口令、未公开主机路径写进本说明以外的工具台账
- 不替代产线 HTTP 契约；边端加载仍走 `scanly/defects` 的 `.rknn` 会话
