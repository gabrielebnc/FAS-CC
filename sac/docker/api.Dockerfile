# CrowdNav API image for training. Build with the CrowdNav checkout's api/ folder as the context:
#   docker build -f docker/api.Dockerfile -t crowdnav-sac/api:local <crowdnav>/api
# Upstream leaves aiokafka unpinned. Recent releases write record formats that the Kafka broker image
# (spotify/kafka, 0.10.1) rejects with CorruptRecordException, so /execute fails. 0.12.0 works.
FROM python:3.11
WORKDIR /code
COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir -r /code/requirements.txt "aiokafka==0.12.0"
