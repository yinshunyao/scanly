# train_detect_core

检测 core 训练配置。数据源、类别与 `output_dir` 只改 `../train_detect_cfg/`。训练超参、yaml、预训练改本目录 `train_config.json`。入口脚本：`../train_core.py`（训练）、`../export_core.py`（单独转 ONNX）、`../test_core.py`（`.pth`/`.onnx` 评估；ONNX 强制 batch=1）。

## 配置约定

- 公共：`train_detect_cfg/data_cfg.json`（含 `output_dir`）
- 本目录：`backbone`（`r18` / `r34` / `r50`，自动关联 yaml）/ `tuning` / `run_prefix` / `skip_prepare` / `single_cls` / `save_vis` / `train` 段
- v3.3 主数据：见公共 `data_cfg`；**当前磁盘为 v3.3.21** 七类（胶缝/开胶/崩缺/夹胶/残胶/**过长**/残带；残带不进 `val_classes`）
- v3.3.5：崩缺源 `B01B02B03B04B05B06-1028-voc`，r34 三类；staging `/root/autodl-tmp/output/v3.3.5`；已结束（选模 epoch 23，val AP 0.363，test AP 0.346；崩缺未抬升）；归档见训练结果 `v3.3/v3.3.5/`
- v3.3.6：崩缺源换 `B01B02B03B04B05B06-1029-voc`（B05 用 1029 新标），r34 三类超参对齐 v3.3.1；staging `/root/autodl-tmp/output/v3.3.6`；进行中；配置快照见 `v3.3/v3.3.6/`
- v3.3.7：崩缺源换 `B01B02B03B04B05B06-1030-voc`（B05/B06 均为 1030 新标），r34 三类超参对齐 v3.3.1；staging `/root/autodl-tmp/output/v3.3.7`；排队接 v3.3.6；配置见 `v3.3/v3.3.7/`
- v3.3.8：同 1030 包换 r50；staging `/root/autodl-tmp/output/v3.3.8`；已结束（test AP 未抬、时延近翻倍）；见 `v3.3/v3.3.8/`
- v3.3.9：崩缺源换 `B01-B10-1104-voc`（773 张），r34 三类超参对齐 v3.3.1；5080 staging `/data/samples/output/v3.3.9`；已结束（选模 epoch 53，val AP 0.351，test AP 0.344；崩缺 AP 0.301 再落，旧两类共享 F1 0.814）；归档见 `v3.3/v3.3.9/`
- v3.3.10：预划分 VOC `/data/samples/base/cam-all-1105-voc`（`voc_split.use_existing_splits=true`，2219/277/277），r34 三类超参对齐 v3.3.9；5080 staging `/data/samples/output/v3.3.10`；已结束（选模 epoch 22，val AP 0.372，test AP 0.376；本包最佳 F1 0.782@0.51；崩缺 AP 0.287 仍弱）；归档见 `v3.3/v3.3.10/`
- v3.3.15：同 1105 卷换 r50；5080 staging `/data/samples/output/v3.3.15`；已结束（选模 epoch 30，val AP 0.371，test AP 0.386；最佳 F1 0.769@0.50；时延约 18.7 ms）；指标见 `v3.3/v3.3.15/`，权重仍在训练机 `core_r50/`
- v3.3.16：同 1105 卷换 r18；5080 staging `/data/samples/output/v3.3.16`；已结束（选模 epoch 64，val AP 0.381，test AP 0.392；最佳 F1 0.781@0.53，与 3.3.10 持平；CUDA ONNX 约 10.8 ms）；归档见 `v3.3/v3.3.16/`
- v3.3.17：新卷预划分 `cam-all-1118-voc`（4643/995/995），r50 三类超参对齐 v3.3.15；5080 staging `/data/samples/output/v3.3.17`；已结束（选模 epoch 33，val AP 0.461，test AP 0.460；本包最佳 F1 0.736@0.52；与 1105 不同池）；归档见 `v3.3/v3.3.17/`
- v3.3.18：成都四线各 8:1:1 + `cam-all-1105-voc` 预划分混合（`use_existing_splits=true` 多项），r50 三类超参对齐 v3.3.15；5080 staging `/data/samples/output/v3.3.18`；已结束（选模 epoch 36，test AP 0.500，全体 F1 0.782@0.52；test-1111 外卷 F1 0.783@0.52）；见 `v3.3/v3.3.18/`
- v3.3.19：同 3.3.18 产线形态叶子 8:1:1 + `cam-all-1105-voc` 预划分；A线大板→`A线大板_1120`；r50 三类；5080 staging `/data/samples/output/v3.3.19`；已结束（选模 epoch 47，成都 F1 0.825@0.73，test-1111 F1 0.763@0.50）；见 `v3.3/v3.3.19/`
- v3.3.20：同 3.3.19 图划分；六类（+ClampGlue/GlueResidue/ResidualTape）；r50；5080 staging `/data/samples/output/v3.3.20`；已结束；见 `v3.3/v3.3.20/`
- v3.3.21：同 3.3.20 + `过长-voc`；七类（+Longer）；r50；5080 staging `/data/samples/output/v3.3.21`；已结束；外盘 RK3588 `…/scanly/v3.3/v3.3.21/`；见 `v3.3/v3.3.21/`
- v3.3.22：同 3.3.21 数据、七类、划分与训练超参，仅换 r18 及对应预训练；5080 staging `/data/samples/output/v3.3.22`；**活动配置**；预测低阈留档 `vis_conf=0.2`；见 `v3.3/v3.3.22/`
- `single_cls=true`：检测不区分分类，框并成一类 `defect`（`run_prefix` 建议带 `s1`，归档 v3.3.2）；分类由后续独立模型完成。此时本目录须覆盖 `val_classes: []`
- Nano 对照（归档 v3.3.3）走 `train_detect_mark`，`size=n`
- 训练 run 写在 `output_dir/<run_prefix>`（自动编号）。test 画框在该目录的 `vis/`
- 实现树：`../detect_core/`（YAML 在 `configs/core/`）
- ONNX：训练结束可由 `export_onnx` 自动导出；补导出用 `export_core.py`。评估与部署有效 batch=1。
