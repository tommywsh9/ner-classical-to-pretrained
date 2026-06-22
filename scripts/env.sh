#!/usr/bin/env bash
# 下载/运行环境配置:绕开 Claude Code 自带代理,改用清华 PyPI 源 + HuggingFace 镜像。
# 用法:  source scripts/env.sh   然后再执行 pip install / 数据下载脚本。
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
export PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_ENDPOINT="https://hf-mirror.com"
echo "[env] proxy cleared | PIP_INDEX_URL=$PIP_INDEX_URL | HF_ENDPOINT=$HF_ENDPOINT"
