FROM nvcr.io/nvidia/isaac-sim:6.2.0

# The trusted simulator uses the same scientific package versions as the
# native project. The official 6.2.0 image has no usable FFmpeg, so include the
# pinned offline fallback for trial recordings. Only use staged local inputs.
USER root
WORKDIR /isaac-sim
RUN --mount=type=bind,source=wheels,target=/mnt/isaac-wheels \
    ./python.sh -m pip --isolated install --no-index --no-deps --no-cache-dir \
        --only-binary=:all: --find-links=/mnt/isaac-wheels \
        -r /mnt/isaac-wheels/requirements.txt
USER 1234:1234
RUN ./python.sh -c "import numpy, scipy, yaml, PIL, threadpoolctl; assert (numpy.__version__, scipy.__version__, yaml.__version__, PIL.__version__, threadpoolctl.__version__) == ('2.3.1', '1.17.0', '6.0.3', '12.3.0', '3.7.0')"

# No data, host configuration, privileges or license acceptance baked in.
ENTRYPOINT []
CMD ["sleep", "infinity"]
