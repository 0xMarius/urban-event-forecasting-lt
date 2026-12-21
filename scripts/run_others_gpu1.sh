#!/bin/bash
cd /workspace/tp_weather
export CUDA_VISIBLE_DEVICES=1
.venv/bin/python src/bpc_weather_forecast.py > logs/bpc_category.log 2>&1
.venv/bin/python src/bpc_weather_forecast.py --granularity leaf > logs/bpc_leaf.log 2>&1
.venv/bin/python src/ket_weather_forecast.py > logs/ket_article.log 2>&1
.venv/bin/python src/ket_weather_forecast.py --granularity part > logs/ket_part.log 2>&1
touch logs/OTHERS_DONE
