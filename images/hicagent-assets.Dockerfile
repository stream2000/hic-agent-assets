# hicagent-assets (images.yaml): the Conda environment of hicagent-assets.environment.yml at /opt/hicagent-assets on
# Ubuntu 24.04, with the DejaVu and Noto fonts. The OCI form of the core repository's
# scripts/runtime/build-assets-image.sh (which packs an activated environment into a SIF).
# Built from the asset set's root: docker build -f images/hicagent-assets.Dockerfile .
FROM docker.io/mambaorg/micromamba@sha256:8d0d4cad074afe3ac93b58dce88bd2659153d3fa6de3a6968f501710e8d3c832 AS env
USER root
COPY images/hicagent-assets.environment.yml /tmp/environment.yml
RUN micromamba create -y -p /opt/hicagent-assets -f /tmp/environment.yml && micromamba clean -a -y

FROM docker.io/ubuntu@sha256:73b999393d07f2bf65a40373778a44dc9a6d54ad7718d29247d8ff9413c4d6a8
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core fonts-noto-core \
 && rm -rf /var/lib/apt/lists/*
COPY --from=env /opt/hicagent-assets /opt/hicagent-assets
RUN OPENBLAS_NUM_THREADS=1 /opt/hicagent-assets/bin/python -c "import sys, cooler, cooltools, numpy, pandas, pyarrow, scipy, skimage, bioframe, yaml, threadpoolctl, hicreppy; assert sys.version_info[:2] == (3, 12); assert cooler.__version__ == '0.9.3' and cooltools.__version__ == '0.7.0' and pandas.__version__ == '2.3.3'; assert tuple(map(int, numpy.__version__.split('.')[:2])) < (2, 1); print('ok')"
LABEL org.opencontainers.image.title="hicagent hicagent-assets"
