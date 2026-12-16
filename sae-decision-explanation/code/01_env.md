# 环境（阶段 A，路径 Y）

- 模型：EleutherAI/pythia-70m
- SAE：SAELens 托管的 Pythia-70M 现成 SAE
- HF 镜像：`export HF_ENDPOINT=https://hf-mirror.com`
- WordNet：nltk + wordnet（实验一已备，本地 nltk_data 已就绪）
- 安装：`pip install sae-lens transformer-lens`（用国内镜像）

验证命令：
  python -c "import sae_lens, transformer_lens; print('ok')"
