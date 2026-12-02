# AutoResearch 代码执行沙箱镜像
# 构建：
#   docker build -t autoresearch-sandbox:latest -f sandbox/Dockerfile sandbox
# 运行由 main.execute_python_code(CODE_EXEC_BACKEND=docker) 负责：
#   --network none --read-only --cap-drop ALL --pids-limit 128 --memory 512m
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

# 允许构建时换 PyPI 镜像（国内网络可传清华源）
ARG PIP_INDEX_URL=https://pypi.org/simple

# 只装数据分析所需依赖；镜像内不包含项目源码/密钥。
RUN pip install --no-cache-dir --index-url ${PIP_INDEX_URL} \
    pandas==2.2.3 \
    numpy==2.1.3 \
    matplotlib==3.9.2

WORKDIR /work
# 容器内以 root 运行，但通过 --cap-drop ALL / --read-only / --no-new-privileges
# / --network none 限制；高安全场景可再配 seccomp/AppArmor。
CMD ["python", "-I", "-B", "script.py"]
