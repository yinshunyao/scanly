# scanly/defects

封边缺陷：推理服务、配置与 4090 运维。接口设计见 `scanly/doc/02-dr/缺陷推理/`；训练结果归档在 `/Volumes/shunyao-h1/scanly/训练结果/`。

## 目录

| 路径 | 作用 |
|:---|:---|
| `predict/serve.py` | HTTP + Gradio 入口（端口见配置；无 gradio 时仅 HTTP） |
| `predict/config/predict.json` | 4090/GPU：检测/分类/NG 与端口 |
| `predict/config/predict.rk3588.json` | RK3588：`.rknn` + 端口 `39000` |
| `predict/config/scheme.json` | 方案阈值（NG/贴标/排出尺寸） |
| `predict/supervisor/` | supervisord 配置与开机注册脚本 |
| `scanly/doc/99-ops/run.md` | 更细的运行说明 |

## RK3588（瑞芯微）

| 项 | 值 |
|:---|:---|
| 配置 | `predict/config/predict.rk3588.json` |
| 本机端口 | `39000`（与原 `rest_predict_rxw` 一致） |
| 公网（frpc） | `http://8.137.33.38:49001/`（映本机 `39000`） |
| 权重 | RT-DETRv2 友好 `.rknn`（见 `models/` 或板上路径） |
| NPU | `RKNPU_DRM_DEVICE=/dev/dri/renderD129`；进程建议 root 或 `video` 组 |
| 健康检查 | 局域网 `http://192.168.2.123:39000/health/ready`；公网 `http://8.137.33.38:49001/health/ready` |
| 连接备忘 | `study/配置信息/瑞芯微-RK3588.md` |
| 接口压测 | `test/test_rk3588_upload_perf.py`（默认局域网 upload + `样本数据/测试/glueSeam&tackless`，出耗时统计与画框图） |

启动示例（板上 toolkit2 环境）：

```bash
export RKNPU_DRM_DEVICE=/dev/dri/renderD129
cd /home/shunyao/scanly/defects/predict
# serve.py 末尾 PREDICT_JSON 指到 predict.rk3588.json，或：
sudo -n env RKNPU_DRM_DEVICE=/dev/dri/renderD129 \
  /home/shunyao/miniforge3/envs/toolkit2/bin/python -c "
from pathlib import Path
import serve, uvicorn
from scheme import load_json
cfg=load_json(Path('config/predict.rk3588.json'))
app=serve.create_serving_app(predict_cfg=cfg, enable_gradio=False)
uvicorn.run(app, host='0.0.0.0', port=39000, log_config=None)
"
```

## 现网（4090 AutoDL）

| 项 | 值 |
|:---|:---|
| 代码 | `/root/autodl-tmp/scanly/defects/predict` |
| 端口 | `6008`（实例只映射该端口） |
| 检测 | `/root/autodl-tmp/models/3.3.21.onnx`（七类） |
| 分类 | `/root/autodl-tmp/models/scanly-cls-v1.1.1/best.pt` + Qwen3-VL-4B 底座 |
| 进程管理 | **supervisord**（独立配置，不并入 AutoDL 系统 supervisor） |
| 健康检查 | `http://127.0.0.1:6008/health/ready`（公网须带 API Key） |
| API Key | 机内 `predict/.api_key`（或 `SCANLY_API_KEY`）；公网映射必配 |

当前常用开关（`predict.json`）：

| 字段 | 现网 | 含义 |
|:---|:---|:---|
| `cls_enable` | `true` | 检出后再跑 VLM 分类 |
| `cls_drop_names` | `[]` | 空=分类结果全部保留（含 `other`） |
| `ng_enable` | `false` | 关闭 NG 尺寸判定，画图不带 `[NG]` |

改配置后须 **restart** 推理进程才会生效。

## Supervisor 常用命令

配置文件：`predict/supervisor/supervisord.conf`  
解释器：`/root/miniconda3/bin/supervisord` / `supervisorctl`（与训练环境一致，勿另装）。

```bash
CONF=/root/autodl-tmp/scanly/defects/predict/supervisor/supervisord.conf
CTL="/root/miniconda3/bin/supervisorctl -c $CONF"

# 首次 / 守护进程未起
/root/miniconda3/bin/supervisord -c $CONF

# 状态 / 重启 / 停 / 看日志尾
$CTL status
$CTL restart scanly-predict
$CTL stop scanly-predict
$CTL tail -f scanly-predict

# 关掉整个 supervisord（一般不必）
$CTL shutdown
```

程序名：`scanly-predict`。日志：`predict/supervisor/serve.log`、`supervisord.log`。

**不要**用 `pkill python`；同机常有训练任务。只操作 `scanly-predict`。

## 注册开机自启（系统服务）

目标机执行一次：

```bash
bash /root/autodl-tmp/scanly/defects/predict/supervisor/install-autostart.sh
```

| 环境 | 行为 |
|:---|:---|
| 有可用 **systemd** | 安装 `scanly-predict.service` 并 `enable --now` |
| 有 **crontab** | `@reboot` 拉起上述 supervisord |
| **AutoDL**（常见无 systemd/crontab） | 写入 `/etc/autodl.sh`，由开机 `customer.cmd.sh` 调用 |

systemd 手工（有 systemd 时）：

```bash
cp /root/autodl-tmp/scanly/defects/predict/supervisor/scanly-predict.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now scanly-predict.service
systemctl status scanly-predict.service
```

## 部署代码（本机 → 4090）

在仓库根：

```bash
DEPLOY_LOCAL=scanly/defects/predict \
DEPLOY_REMOTE=root@<host>:/root/autodl-tmp/scanly/defects/predict \
DEPLOY_SSH_PORT=<port> DEPLOY_SSH_PASS=<pass> DEPLOY_DELETE=0 \
DEPLOY_EXCLUDES='.git .venv __pycache__ .DS_Store *.log runs models *.pt *.pth *.onnx supervisor/*.sock supervisor/*.pid supervisor/*.log' \
bash .cursor/tools/shell/rsync-ssh-deploy.sh
```

上传后：

```bash
CONF=/root/autodl-tmp/scanly/defects/predict/supervisor/supervisord.conf
/root/miniconda3/bin/supervisorctl -c $CONF restart scanly-predict
# 若提示 sock 不存在：先 supervisord -c $CONF，再 status
curl -sS http://127.0.0.1:6008/health/ready
```

VLM 冷启动约 20～40 秒，`startsecs=20`；`ready=true` 且 `cls_loaded` 符合预期后再测图。

## 结果图中文乱码

若 Gradio 画框图汉字成方框：多半是缺系统中文字体，或随包子集不含该类名（如「其它」）。

```bash
sudo apt-get install -y fonts-wqy-microhei fonts-noto-cjk
/root/miniconda3/bin/supervisorctl -c /root/autodl-tmp/scanly/defects/predict/supervisor/supervisord.conf restart scanly-predict
```

现网已装文泉驿/Noto；画字优先用系统全量字体。详见 `scanly/doc/91-qa/【缺陷推理】Gradio中文标签乱码.md`。

## 使用入口

| 地址 | 用途 |
|:---|:---|
| `http://<映射主机>:6008/` | Gradio 调试图 |
| `http://<映射主机>:6008/v1/predict` | 本机路径 JSON 推理 |
| `http://<映射主机>:6008/v1/predict/upload` | multipart 上传推理 |
| `http://<映射主机>:6008/v1/chat/completions` | OpenAI Chat Completions 兼容（hipp-cv） |
| `http://<映射主机>:6008/docs` | Swagger |
| `http://<映射主机>:6008/health/ready` | 就绪（含 `cls_loaded` / `ng` 相关配置生效后的服务态） |

边端主路径：请求里传本机图像绝对路径。跨机调试用 upload。

## 流水线摘要

```
图 → 检测(RT-DETRv2 ONNX) →（可选）VLM 分类改名 → 方案过滤 → NG/贴标/排出
```

- NG 由 `ng_enable` + `scheme.json` 尺寸规则决定，**不是** VLM 训练出来的。
- `cls_drop_names` 含 `other` 时分类为其它的框会被丢掉；现网空列表则保留。

## 离线批量

`predict/predict_dir.py`：改 `__main__` 的 `INPUT_DIR` / `OUTPUT_DIR` 后运行，出画框图与 VOC。读同一份 `predict.json`。
