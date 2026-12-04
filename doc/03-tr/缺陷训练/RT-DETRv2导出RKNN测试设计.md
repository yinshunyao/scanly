# 关联文档

| 类型 | 文档路径 |
|:---|:---|
| 原始需求 | `scanly/doc/01-or/【缺陷训练】RT-DETRv2导出RKNN.md` |
| 开发设计 | `scanly/doc/02-dr/缺陷训练/09.RT-DETRv2导出RKNN.md` |
| INT8 说明 | `scanly/train/tools/RT-DETRv2-RKNN-INT8量化说明.md` |

# 测试范围

- 友好 ONNX 导出（输入/输出名与形状）
- RKNN fp / INT8 转换（rk3588）
- 校准集抽样与 `dataset.txt`
- 3588 单图冒烟（出框图、坐标合法）
- `IMGSZ` 可改

# 测试用例

| 编号 | 前置 | 步骤 | 预期 | 自动化 |
|:---|:---|:---|:---|:---|
| T1 | 有 RT-DETRv2 `.pth` 与对应 yml | 跑导出，`IMGSZ=640` | 得到单输入 ONNX；输入名 `images`；输出含 `pred_logits`、`pred_boxes`；batch=1 | 手工 / 脚本自检 |
| T2 | T1 成功；3588 有 toolkit2 | `DO_QUANTIZATION=False` 转 `.rknn` | 得到 `*_fp.rknn` 且非空 | 手工（板上） |
| T3 | T2 成功；有测试图 | 冒烟推理 | 进程成功；写出带框图；框坐标在图像范围内 | 手工（板上） |
| T4 | 同权重 | `IMGSZ=1024` 再导出（可选） | 友好 ONNX 边长为 1024；转换是否成功视 NPU 资源 | 手工 |
| T5 | 有 `cam-all-1105-voc/train` | `DO_QUANTIZATION=True`，`CALIB_N=100` | 生成 `calib/dataset.txt` 与 `*_i8.rknn`；冒烟可出框 | 手工 |
| T6 | T3 与 T5 均有产物 | 同图对比 fp vs i8 的 `inference` 时延与框 | i8 时延应低于 fp；精度可接受或记录掉点 | 手工 |

# 自动化测试标识

本迭代不强制单元测试；以入口脚本自检日志 + 3588 冒烟产物为准。
