# macs3-3.0.4 (images.yaml): the BioContainers MACS3 image with pyBigWig and pandas, the OCI form of macs3-3.0.4.def.
# Built from the asset set's root: docker build -f images/macs3-3.0.4.Dockerfile .
FROM quay.io/biocontainers/macs3@sha256:d3bcbb3a7b4927f226650099475ef079980115222344ba65d1e76510ae3c237f
RUN echo "numpy==2.4.2" > /tmp/constraints.txt \
 && python -m pip install --no-cache-dir --only-binary=:all: -c /tmp/constraints.txt pyBigWig==0.3.24 pandas==2.3.3 \
 && python -c "import pyBigWig, pandas, numpy, MACS3; print('ok', pandas.__version__, numpy.__version__, pyBigWig.numpy)" \
 && rm -f /tmp/constraints.txt
LABEL org.opencontainers.image.title="hicagent macs3-3.0.4" \
      contains="MACS3 3.0.4 (biocontainers macs3:3.0.4--py311hbd8efe9_0), pyBigWig 0.3.24, pandas 2.3.3, numpy 2.4.2"
