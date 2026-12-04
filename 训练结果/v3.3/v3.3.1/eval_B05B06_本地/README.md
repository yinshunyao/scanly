# ONNX VOC 差异评测

- 模型：`/Volumes/shunyao-h1/scanly/训练结果/v3.3/v3.3.1/3.3.1.onnx`
- 置信度 / IoU：`0.5` / `0.5`
- 评测类：GlueSeam, Tackless, GlueGap
- 合计 TP/FP/FN = 179/111/133；R=0.574 P=0.617 F1=0.595

各包目录含 `summary.json`、`predictions.jsonl`、`vis_diff/`（仅有差异的图）。
框色：绿=TP，红=FP，黄=漏检 GT。VOC 里未训类只记在 jsonl 的 `ground_truth_ignored`。
