#!/usr/bin/env bash
set -e

mkdir -p datasets
cd datasets

# DTD
if [ ! -d dtd/images ]; then
    wget -O dtd-r1.0.1.tar.gz \
        https://thor.robots.ox.ac.uk/dtd/dtd-r1.0.1.tar.gz

    tar -xf dtd-r1.0.1.tar.gz
    rm dtd-r1.0.1.tar.gz
fi

# MVTec AD
mkdir -p mvtec

if [ ! -f mvtec/.extracted ]; then
    wget -O mvtec_anomaly_detection.tar.xz \
        "https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/resolve/c67a6eab4c08d65c1990db9a273127039af7f9cc/mvtec_anomaly_detection.tar.xz"

    tar -xf mvtec_anomaly_detection.tar.xz -C mvtec
    touch mvtec/.extracted
    rm mvtec_anomaly_detection.tar.xz
fi
