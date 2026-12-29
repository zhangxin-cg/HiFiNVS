ARG BASE_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04
FROM ${BASE_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-venv python3-dev g++ && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/hifinvs-env \
    && /opt/hifinvs-env/bin/python -m pip install --no-cache-dir --upgrade pip
ENV PATH="/opt/hifinvs-env/bin:${PATH}" CUDA_HOME=/usr/local/cuda PYTHONUNBUFFERED=1
WORKDIR /opt/hifinvs
COPY . .
ARG PIP_CONSTRAINT
RUN python -m pip install --no-cache-dir -r requirements.txt
CMD ["bash"]
