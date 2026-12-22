FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

ARG USER_ID=1000
ARG GROUP_ID=1000

WORKDIR /work

ENV HF_HOME=/cache/huggingface \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONPATH=/work/src \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends git sqlite3 && \
    rm -rf /var/lib/apt/lists/* && \
    (getent group ${GROUP_ID} >/dev/null || groupadd -g ${GROUP_ID} dev) && \
    (id -u ${USER_ID} >/dev/null 2>&1 || useradd -m -u ${USER_ID} -g ${GROUP_ID} -s /bin/bash dev)

# Constrain torch packages to the exact CUDA builds preinstalled in the base image.
RUN set -e; \
    python -c "import importlib.metadata as m; installed = {(d.metadata.get('Name') or '').lower() for d in m.distributions()}; lines = [f'{p}=={m.version(p)}' for p in ('torch', 'torchvision', 'torchaudio') if p in installed]; assert any(l.startswith('torch==') for l in lines), 'torch not found in base image'; open('/tmp/torch-constraint.txt', 'w').write('\n'.join(lines) + '\n'); print('Pinned base constraints:\n' + '\n'.join(lines))"; \
    python -m pip install --no-cache-dir -c /tmp/torch-constraint.txt \
        "trl==0.26.1" \
        "transformers>=4.56,<5" \
        "huggingface_hub<1" \
        "peft>=0.17,<0.19" \
        accelerate \
        datasets \
        sqlglot \
        pytest \
        pyyaml \
        pandas \
        matplotlib \
        jupyterlab \
        ipykernel \
        ipywidgets \
        bitsandbytes \
        scipy \
        sqlalchemy \
        smolagents \
        math-verify \
        sentencepiece \
        protobuf \
        einops \
        jmespath \
        dataclass-csv; \
    rm -f /tmp/torch-constraint.txt; \
    python -m ipykernel install --sys-prefix --name verified-sql-5070ti --display-name "Python (verified-sql-5070ti)"; \
    python -m pip check; \
    python -c "import torch, bitsandbytes, jupyterlab; assert torch.version.cuda is not None, 'CPU torch installed!'; print('Verified build torch:', torch.__version__, 'CUDA:', torch.version.cuda, 'bnb:', bitsandbytes.__version__, 'jupyterlab:', jupyterlab.__version__)"

CMD ["bash"]
