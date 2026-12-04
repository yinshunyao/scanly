# v3.3.21 部署（5080）

配置已写入本仓 `scanly/train/train_detect_cfg/data_cfg.json` 与 `train_detect_core/train_config.json`。

## 1. 同步数据

```bash
rsync -av --progress \
  "/Users/shunyaoyin/Documents/ai-company/scanly/samples/过长-voc/" \
  beyond@8.137.33.38:/data/samples/base/过长-voc/
# SSH: ssh -p 37443 beyond@8.137.33.38
```

## 2. 加密并上传

```bash
cd /Users/shunyaoyin/Documents/ai-company/scanly/train
python3 -m pyfernet encrypt . \
  -o ../script/runt_temp/train_core_v3321.enc \
  -e train_core.py

scp -P 37443 ../script/runt_temp/train_core_v3321.enc \
  beyond@8.137.33.38:/home/beyond/train-ysy/
```

## 3. 开训（5080 上）

```bash
read -s PYFERNET_PASSWORD && export PYFERNET_PASSWORD
nohup /home/beyond/.conda/envs/yolo11/bin/python3 -m pyfernet run \
  /home/beyond/train-ysy/train_core_v3321.enc \
  --password-env PYFERNET_PASSWORD \
  > /home/beyond/train-ysy/scanly_v3321.log 2>&1 &
unset PYFERNET_PASSWORD
```

开训前 `nvidia-smi` 确认 GPU 空闲；batch=4@1024 r50 与 v3.3.20 相同。