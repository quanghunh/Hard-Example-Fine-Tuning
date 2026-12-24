# M35 · môi trường train YOLO có GPU + JupyterLab
# RTX 5050 (Blackwell) cần CUDA 12.8 trở lên.
FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 zip unzip \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir ultralytics==8.4.235 jupyterlab pyyaml pandas matplotlib

ENV M35_ROOT=/workspace \
    YOLO_CONFIG_DIR=/workspace/.ultralytics
WORKDIR /workspace
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", \
     "--ServerApp.token=m35", "--notebook-dir=/workspace"]
