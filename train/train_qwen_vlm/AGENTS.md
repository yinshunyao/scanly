# train_qwen_vlm

scanly 缺陷裁剪四分类：Qwen3-VL-4B + LoRA + 线性头。参考 FgBgAug `qwen3_vl/`，本目录自洽，不依赖论文实验代码树。

## 文件

| 文件 | 作用 |
|:---|:---|
| `train.py` | 读 ImageFolder、分层划分、训练；文末 `CONFIG_PATH` |
| `lora.py` | 加载本地 4B、LoRA、分类头、`best.pt` |
| `train_config.json` | 数据/权重/输出/超参（4090 路径） |
| `依赖与下载.md` | 依赖对齐与权重/数据地址 |

## 运行

```bash
cd /root/autodl-tmp/scanly/train
/root/miniconda3/bin/python -u train_qwen_vlm/train.py
```

类顺序固定：`GlueSeam`、`Tackless`、`GlueGap`、`other`。验证最优 checkpoint 上只测一次 test。
