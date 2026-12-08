# hmmlearn-0.2.2 (images.yaml): Python 3.10.13 (conda-forge) at /opt/micromamba/envs/python_base with hmmlearn 0.2.2
# and the numerical stack of the gap-fill subcompartment reference, at the versions the registered SIF holds.
# hmmlearn 0.2.2 has no wheel for Python 3.10: it is compiled in a build stage.
# Built from the asset set's root: docker build -f images/hmmlearn-0.2.2.Dockerfile .
FROM docker.io/mambaorg/micromamba@sha256:8d0d4cad074afe3ac93b58dce88bd2659153d3fa6de3a6968f501710e8d3c832 AS build
USER root
RUN micromamba create -y -p /opt/build -c conda-forge python=3.10.13 c-compiler cxx-compiler \
 && micromamba run -p /opt/build python -m pip wheel --no-cache-dir --no-deps -w /wheels hmmlearn==0.2.2

FROM docker.io/mambaorg/micromamba@sha256:8d0d4cad074afe3ac93b58dce88bd2659153d3fa6de3a6968f501710e8d3c832 AS env
USER root
COPY --from=build /wheels /wheels
RUN micromamba create -y -p /opt/micromamba/envs/python_base -c conda-forge python=3.10.13 && micromamba clean -a -y \
 && /opt/micromamba/envs/python_base/bin/python -m pip install --no-cache-dir /wheels/hmmlearn-0.2.2-*.whl \
      numpy==2.2.6 scipy==1.15.2 scikit-learn==1.7.2 pandas==2.3.3 cooler==0.10.4 pyarrow==19.0.1 pyfaidx==0.9.0.4 \
      h5py==3.16.0 joblib==1.5.3 threadpoolctl==3.6.0 \
 && /opt/micromamba/envs/python_base/bin/python -c "import hmmlearn, numpy, cooler; from hmmlearn.hmm import GaussianHMM; print('ok', hmmlearn.__version__, numpy.__version__, cooler.__version__)"

FROM docker.io/ubuntu@sha256:73b999393d07f2bf65a40373778a44dc9a6d54ad7718d29247d8ff9413c4d6a8
COPY --from=env /opt/micromamba/envs/python_base /opt/micromamba/envs/python_base
LABEL org.opencontainers.image.title="hicagent hmmlearn-0.2.2"
