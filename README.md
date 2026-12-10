# MiniMind 64M 完整复现 (Pretrain -> SFT -> DPO)

本项目为手敲复现代码，完整跑通了 MiniMind (64M) 的预训练、监督微调 (SFT) 和 强化学习对齐 (DPO) 全流程。
## 项目来源
本项目代码复现自开源项目 [MiniMind](https://github.com/jingyaogong/minimind)，在原项目基础上完成了从零训练、SFT 到 DPO 的全流程实践。
## 🚀 训练环境
- GPU: 阿里云 Tesla V100 (24GB/32GB)
- PyTorch: 2.3.1 (CUDA 12.1)

## 📦 权重文件
- 预训练权重 (`pretrain_768.pth`)：已跑通，Loss 降至 1.9。
- SFT 权重 (`full_sft_768.pth`)：已跑通，模型学会对话格式。
- DPO 权重 (`dpo_768.pth`)：已跑通，完成人类偏好对齐。

*(权重文件较大，未上传至仓库，可在 Releases 中下载)*

## 💻 快速开始
下载后，可 'python dpo_text.py'与模型交互
