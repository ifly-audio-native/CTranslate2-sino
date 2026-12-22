ARG BASE
FROM $BASE
ARG BACKEND
ARG BACKEND_SHA256
ARG FRONTEND_SHA256
COPY $BACKEND /tmp/wheels/
COPY faster_whisper-1.2.1+sino.1.0.0-py3-none-any.whl /tmp/wheels/
RUN cd /tmp/wheels && echo "$BACKEND_SHA256  $BACKEND" | sha256sum -c - && echo "$FRONTEND_SHA256  faster_whisper-1.2.1+sino.1.0.0-py3-none-any.whl" | sha256sum -c - && python3.10 -m pip install --no-index --no-deps "./$BACKEND" ./faster_whisper-1.2.1+sino.1.0.0-py3-none-any.whl && python3.10 -m pip check
