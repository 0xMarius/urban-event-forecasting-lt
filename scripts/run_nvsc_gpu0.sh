#!/bin/bash
cd /workspace/tp_weather
CUDA_VISIBLE_DEVICES=0 .venv/bin/python src/nvsc_weather_forecast.py > logs/nvsc_weather.log 2>&1
touch logs/NVSC_DONE
