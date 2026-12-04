# 背景

封边缺陷检测 core 训练（RT-DETRv2）已能导出双输入 ONNX（`images` + `orig_target_sizes`，含图内 TopK），供 GPU/CPU 的 onnxruntime 评估与推理。瑞芯微 RK3588 边端要用 NPU（RKNN），现有 ONNX 形态不利于转换；板端现有转换栈只适配 YOLO11，不能直接吃 RT-DETRv2 现网导出。

需要在 scanly 内提供一条可重复的导出与转换链路：从 `.pth` 得到 RK3588 可跑的 `.rknn`，并支持改输入边长做首通冒烟；在 fp 通后须支持 INT8 训练后量化以压 NPU 时延。

# 目标

1. 从 RT-DETRv2 训练检查点导出 **RKNN 友好** ONNX（单输入、无图内 TopK）。
2. 将友好 ONNX 转为目标平台 `rk3588` 的 `.rknn`（支持 **fp** 与 **INT8 PTQ**）。
3. 在 RK3588 上对单张图冒烟推理并出框（后处理在 CPU）。
4. 入口用 `__main__` 变量配置路径与 `imgsz`，不强制命令行解析。

# 要求

## 功能性要求

1. **友好 ONNX**：只导出 `model.deploy()`；输入 `images` `[1,3,H,W]`；输出 `pred_logits`、`pred_boxes`（cxcywh 归一化）。TopK、框缩放到原图放在 CPU 后处理。
2. **imgsz 可配**：默认 640（先求 NPU 转通）；可改为与训练一致的 1024（精度另评，本需求不要求重训）。
3. **RKNN 转换**：`rknn-toolkit2`，`target_platform=rk3588`。
   - **fp**：`do_quantization=False`（对照与排障）。
   - **INT8**：`do_quantization=True`；校准图从训练 VOC（默认 `样本数据/cam-all-1105-voc/train`）抽样，无需重训、无需全量数据；产物名区分 `_i8` / `_fp`。
4. **冒烟**：加载 `.rknn`，预处理到 `imgsz`，NPU 推理，CPU 做 sigmoid/TopK/框缩放，写出带框图；类名可配（默认三类 GlueSeam / Tackless / GlueGap）。
5. **入口**：`scanly/train/tools/convert_rtdetr_rknn.py`；可复用 `detect_core` 的配置加载与 checkpoint 读取。说明见同目录 `RT-DETRv2-RKNN-INT8量化说明.md`。

## 非功能性要求

1. 不修改板端现有 YOLO11 专用转换/HTTP 服务。
2. 不接产线 HTTP 契约；不加密权重。
3. 口令、主机不写进工具源码；远端转换时口令只走环境变量。
4. 算子不支持导致 `build` 失败时须明确报错，并保留已生成的友好 ONNX。

# 当前工作项

# 已完成工作项

## 需求

- RT-DETRv2 友好 ONNX + RK3588 fp `.rknn` 导出与冒烟
- INT8 PTQ：训练 VOC 抽样校准 + 转换脚本开关与说明文档

## 问题

（无）
