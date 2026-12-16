# Image Processing Studio: the app, the pipeline and the scripts, without any satellite data.
#
#   docker build -t image-processing-studio .
#   docker run --rm -p 8501:8501 -v "$PWD/data:/data" image-processing-studio
#
# Then open http://localhost:8501. Products and tiles stay on the host and are mounted at /data
# (data/raw and data/processed, as in the repository); see data/README.md for getting them.
# Mount experiments/results too to keep the runs the app or the pipeline saves:
#
#   docker run --rm -p 8501:8501 -v "$PWD/data:/data" \
#       -v "$PWD/experiments/results:/app/experiments/results" image-processing-studio
#
# Any command of the project runs the same way, for example the pipeline on one product:
#
#   docker run --rm -v "$PWD/data:/data" -v "$PWD/experiments/results:/app/experiments/results" \
#       image-processing-studio python -m ipstudio.pipeline /data/raw/<product> --damage-test

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    IPSTUDIO_DATA_DIR=/data \
    MPLBACKEND=Agg

WORKDIR /app

# The rasterio wheels bundle GDAL with the JP2OpenJPEG driver that SPOT and Pleiades files need,
# but load the XML parser (expat) from the system, which the slim image leaves out.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install -r requirements.txt
# Fail the build, not the app, if a library cannot load or GDAL cannot read JP2 files.
RUN python -c "import cv2, matplotlib, pywt, rasterio, scipy, skimage, streamlit; \
    drivers = rasterio.Env().__enter__().drivers(); \
    assert 'JP2OpenJPEG' in drivers, 'GDAL has no JP2 driver'; \
    print('libraries load; GDAL', rasterio.__gdal_version__, 'reads JP2')"

# The code runs from source, so configs/ and experiments/ sit where the code expects them.
COPY pyproject.toml README.md LICENSE ./
COPY configs ./configs
COPY scripts ./scripts
COPY src ./src

# An ordinary user (uid 1000, the usual first user on Linux hosts) owns what the container writes.
RUN useradd --create-home --uid 1000 studio \
    && mkdir -p /data/raw /data/processed experiments/results experiments/figures experiments/logs \
    && chown -R studio:studio /data /app/experiments
USER studio

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "src/ipstudio/app/main.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
