# 问题描述

Gradio 调试页结果图上的中文标签显示为方框（豆腐块）。

1. **整页中文皆方框**（早期）：例如「短带 0.37」中汉字不可读，英文数字正常。常见于无中文字体的 Ubuntu。
2. **部分中文方框**（2026-10-29）：同图「开胶」正常，另一框「其它」显示为两个方框 + 分数（如 `☐☐ 0.88`）。出现在开启 VLM 分类且 `cls_drop_names=[]`、保留 `other` 时。

# 关联文档

| 类型 | 文档路径 |
|:---|:---|
| 原始需求 | `scanly/doc/01-or/【缺陷推理】边端HTTP推理服务.md` |
| 开发设计 | `scanly/doc/02-dr/缺陷推理/02.推理服务与判定逻辑.md` |
| 测试设计 | `scanly/doc/03-tr/缺陷推理/HTTP接口与推理服务测试设计.md` |
| 运维 | `scanly/defects/readme.md` |

# 根因分析

`predict_all.draw_results` 用 Pillow 画「胶缝 / 开胶 / 其它 …」。

1. **无系统字体**：4090 镜像原先没有文泉驿/Noto，候选落空后回退 `ImageFont.load_default()`，无中文轮廓。
2. **随包子集缺字（本次）**：`fonts/NotoSansSC-label.ttf` 是标签用汉字子集，含「开胶/崩缺/胶缝」等，**不含「其」「它」**。分类类 `other` 的 `cn_name=其它` 时，Pillow 画 `.notdef` 方框；`getbbox` 仍有宽度，旧的「能画中文」探针（只测「短带胶缝」）会误判子集可用，且解析顺序把子集排在系统字体之前，即使后来装了 Noto 也不会用。

# 涉及文件

| 文件 | 修改摘要 |
|:---|:---|
| `scanly/defects/predict/predict_all.py` | 优先系统全量 CJK；探针含「其它」；逐字 mask 校验；中文缺字回退英文名 |
| `scanly/defects/predict/fonts/NotoSansSC-label.ttf` | 离线后备子集（仍缺「其它」；有系统字体时不走它） |

# 现网处理（4090）

```bash
sudo apt-get install -y fonts-wqy-microhei fonts-noto-cjk
# 再 restart scanly-predict（supervisor）
```

# 设计约束更新

结果图画字：**有系统中文字体时优先用系统全量字体**；随包子集仅离线后备。选字体时探针须覆盖「其它」等分类名，且不得只靠总宽度判定。单条标签若中文缺字，改画英文 `name`，避免方框。
