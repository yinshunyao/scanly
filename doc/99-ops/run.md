# 缺陷推理服务运行说明

实现入口：`scanly/defects/predict/serve.py`。接口契约：`scanly/doc/02-dr/缺陷推理/01.HTTP接口文档.md`。  
**4090 现网启停 / supervisor / 开机注册**以 `scanly/defects/readme.md` 为准；本文保留接口与配置细则。

## 依赖

建议在已有 YOLO/Ultralytics 环境中安装：

```bash
pip install -r scanly/defects/predict/requirements.txt
```

## 配置

| 文件 | 作用 |
|:---|:---|
| `scanly/defects/predict/config/predict.json` | 权重、`infer_type`、切片、`mm_per_px`、端口；字段说明见同文件 `_readme` |
| `scanly/defects/predict/models/` | 默认模型目录；配置写文件名如 `cam2-0819.pt` 即加载此目录下文件 |
| `scanly/defects/predict/config/scheme.json` | 默认方案；也可由 `PUT/POST /v1/scheme` 覆盖写回 |

### `infer_type` 怎么配

| 目标 | `infer_type` | 权重 |
|:---|:---|:---|
| 轴对齐检测（YOLO / RT-DETRv2 / 检测 mark `.pth`） | `detect` | `model_path` → `.pt`、明文 `.onnx` 或训练检查点 `.pth` |
| 旋转框（仅 YOLO-OBB） | `obb`（也可省略，默认） | `obb_model_path`；或只配 `model_path` 且留空 `obb_model_path` |

`infer_type` 选的是**任务类型**，不是文件后缀。RT-DETRv2 训练导出的 `.onnx`（输入 `images`+`orig_target_sizes`）只能 `detect`，并配 `imgsz`（与训练一致，常见 `1024`）、`class_names`（单类默认 `["defect"]`）。检测 mark 的 `.pth` 也只能 `detect`：`imgsz` 与训练边长一致，类名优先读检查点（本版 `GlueSeam`、`Tackless`、`ResidualTape`）。YOLO 经 Ultralytics/`convert_2_onnx` 导出的 `.onnx` 仍按 detect/obb 走 Ultralytics。加密 `.onnx.enc` 仍用 Go 服务，本 Python 入口不解密。加载 `.pth` 需要 `rfdetr`；机器上已有 CUDA 版 torch 时不要重装 torch。

`model_path` / `obb_model_path` 都可空：服务能起来，但对应类型的预测与 `/health/ready` 会显示未就绪。相对路径相对 `models/` 解析；绝对路径原样。

### 检出后分类（可选）

| 字段 | 说明 |
|:---|:---|
| `cls_enable` | `true` 时检测后再跑分类 |
| `cls_backend` | 首版 `vlm` |
| `cls_model_path` | Qwen3-VL LoRA `best.pt`（4090 现用 `/root/autodl-tmp/models/scanly-cls-v1.1.1/best.pt`） |
| `cls_vlm_base` | 底座目录（4090：`/root/autodl-tmp/models/Qwen3-VL-4B-Instruct`） |
| `cls_class_names` | `GlueSeam` / `Tackless` / `GlueGap` / `other` |
| `cls_imgsz` / `cls_pad_ratio` / `cls_batch_size` / `cls_conf` | 224 / 0.05 / 4 / 0 |
| `cls_drop_names` | 默认丢弃 `other` |

分类加载失败时降级为仅检测，`/health/ready` 的 `cls_loaded=false`。结果可含 `det_name` / `det_score`。

`ng_enable`（默认 `true`）：设为 `false` 时不做 NG 尺寸判定，结果 `ng` 恒为 false、画图不带 `[NG]`；贴标/排出仍走 `scheme.json`。

也可在 `serve.py` 的 `__main__` 变量 `MODEL_PATH` / `OBB_MODEL_PATH` / `INFER_TYPE` / `SERVER_PORT` 覆盖（IDE 直接运行）。

预测请求对象可带 `infer_type` 覆盖本次类型；不传则用服务默认。需要检测时显式传：

```json
{"infer_type":"detect","cameras":[{"camera":"ch1","images":["/data/a.bmp"]}]}
```

缺陷结果统一带 `obb.points`；detect 时为矩形四顶点、`angle=0`。

## 目录批量离线（画框 + VOC）

入口：`scanly/defects/predict/predict_dir.py`。改 `__main__` 里 `INPUT_DIR` / `OUTPUT_DIR`（默认输入 `cam2-test`）后 IDE 运行。输出：

| 路径 | 内容 |
|:---|:---|
| `JPEGImages/` | 原图硬链或复制 |
| `Annotations/*.xml` | Pascal VOC |
| `vis/` | 画框图 |
| `predefined_classes.txt` / `summary.json` | 类名与汇总 |

试跑可设 `LIMIT=3`。依赖与权重与 `serve.py` 相同（读同一份 `predict.json`）。

## 启动

在 IDE 打开 `serve.py` 后运行，或：

```bash
python scanly/defects/predict/serve.py
```

默认 `0.0.0.0:37870`。

| 地址 | 用途 |
|:---|:---|
| `http://<host>:37870/` | Gradio 调试 |
| `http://<host>:37870/v1/predict` | 边端推理（本机路径 JSON） |
| `http://<host>:37870/v1/predict/upload` | 跨机/调试：multipart 上传图像 |
| `http://<host>:37870/docs` | Swagger |
| `http://<host>:37870/health/ready` | 就绪 |

日志走 stdout/stderr。后台建议：`nohup python serve.py > web.log 2>&1 &`。

4090D 部署目录是 `/root/autodl-tmp/scanly/defects/predict`。这台机器对外只映射 `6008`，端口写在 `predict.json` 的 `port`（`serve.py` 里 `SERVER_PORT` 为空时用该值）。当前权重是 RT-DETRv2 导出的 `3.3.1.onnx`，放在 `/root/autodl-tmp/models/`，`model_path` 写该绝对路径，`class_names` 顺序为 GlueSeam、Tackless、GlueGap，`imgsz=1024`。检测 mark 的 `.pth` 仍可配绝对路径，但不要把 core 的 `best.pth` 当成 mark 检查点。`.venv` 为 `--system-site-packages`，沿用机器上已有的 CUDA 版 torch，不另装 torch。RT-DETRv2 ONNX 走 onnxruntime；没有 CUDAExecutionProvider 时会回退 CPU。启动：

现网用 **supervisord** 托管（不要长期手搓 `nohup`）：

```bash
CONF=/root/autodl-tmp/scanly/defects/predict/supervisor/supervisord.conf
/root/miniconda3/bin/supervisord -c $CONF          # 仅守护未起时
/root/miniconda3/bin/supervisorctl -c $CONF restart scanly-predict
```

开机注册：`bash .../predict/supervisor/install-autostart.sh`（有 systemd 则装 unit，否则 cron @reboot）。详见 `scanly/defects/readme.md`。

连接信息见 `study/配置信息/云服务重要信息.md` 的 4090D 一节。同机训练时只重启 `scanly-predict`，不要 `pkill python`。

## 与边端同机约定

- 边端采图落盘后，把**本机绝对路径**放入 JSON（产线主路径）。
- 跨机或无共享盘可用 `/v1/predict/upload` 直接传图。
- 路径模式下服务必须与采图进程看到同一文件系统路径（Windows 盘符、Linux 挂载点一致）。
- 第一版不鉴权，仅内网监听。
