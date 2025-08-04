FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

ENV TZ=Asia/Tokyo
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

ENV DEBIAN_FRONTEND=noninteractive
ENV NVIDIA_VISIBLE_DEVICES all
ENV NVIDIA_DRIVER_CAPABILITIES video,compute,utility

RUN apt update && \
    apt install -y --no-install-recommends \
    ffmpeg=7:4.4.2-0ubuntu0.22.04.1 \
    awscli=1.22.34-1 

WORKDIR /opt

ADD formation_analysis/ /opt/formation_analysis/

ARG update=1 
WORKDIR /opt
RUN cd formation_analysis && \
    pip3 install -r requirements.txt
RUN pip3 install ultralytics
COPY ["yolov10s.pt", "/opt/formation_analysis/"]

ENV PYTHONPATH /opt/formation_analysis

WORKDIR /opt/formation_analysis
