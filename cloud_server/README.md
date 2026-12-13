# 云端 GPU 推理后端（Cloud Studio 部署指南）

本目录为 `video-subtitle-extractor` 的独立云端 GPU 推理服务，部署到 **Tencent Cloud Studio（GPU 工作空间）** 或任意带 NVIDIA GPU 的 Linux 服务器后，本地客户端只需裁剪字幕区域并批量发送到云端识别，即可借助云端高算力显卡大幅提升字幕提取速度。

## 快速部署到 Cloud Studio

1. 在 [Cloud Studio](https://cloudstudio.net/) 创建一个 **GPU 规格** 的工作空间（如 T4 / A10 / V100 / 4090）。
2. 将整个仓库克隆到工作空间，或者只上传 `cloud_server/` 目录即可（无需上传本地模型，服务会自动从官方源下载 PP-OCRv5 模型；若存在 `backend/models/V5/` 则自动优先使用本地模型）。
3. 在终端执行一键部署与启动脚本：

```bash
bash cloud_server/start_cloudstudio.sh
```

可选设置访问密钥与端口：

```bash
PORT=8000 VSE_API_KEY="my-secret-key" bash cloud_server/start_cloudstudio.sh
```

4. 启动成功后，在 Cloud Studio 的「端口」面板中找到 **8000** 端口，开启公开访问并复制预览地址（例如 `https://xxxx-8000.preview.cloudstudio.work`）。
5. 打开本地字幕提取器，进入 **高级设置 -> 云端 GPU 加速**：
   - 打开「启用云端 GPU 加速」开关
   - 填入刚才复制的云端服务地址（若设置了 `VSE_API_KEY` 则一并填入）
   - 点击「测试云端连接」，确认返回云端 GPU 型号即可开始提取！

## 接口说明

- `GET /health`：健康检查，返回云端 GPU 型号、CUDA 状态、已加载模型。
- `POST /ocr/batch`：批量字幕图片 OCR 推理（`multipart/form-data`，字段 `images`、`lang`、`mode`，可选请求头 `X-API-Key`）。
