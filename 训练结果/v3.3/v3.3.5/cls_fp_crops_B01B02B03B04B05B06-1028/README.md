# 分类裁剪：三类 + other

- 模型：`/Volumes/shunyao-h1/scanly/训练结果/v3.3/v3.3.5/3.3.5.onnx`
- 置信度 / IoU：`0.25` / `0.3`
- 裁剪合计 **4343**

## 各类张数

- `GlueSeam`：1495
- `Tackless`：1093
- `GlueGap`：714
- `other`：1041

## 本次追加标注（按包）

- `CAM1_GlueSeam1000张-voc`：{'GlueSeam': 1244, 'Tackless': 40}
- `tackless合并-1013-voc`：{'Tackless': 1004, 'GlueSeam': 54}

目录：`crops/GlueSeam|Tackless|GlueGap|other/`。
