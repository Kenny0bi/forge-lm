#!/bin/sh
# First 150MB of TinyStories v2 (GPT-4-generated tier). The preprocessing in
# forge/data.py trims the range-cut tail to the last complete story.
cd "$(dirname "$0")/../data"
curl -L -r 0-157286399 -o tinystories_raw.txt \
  "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
ls -la tinystories_raw.txt
