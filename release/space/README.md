---
title: qwen3.5-router
emoji: 🔀
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Pick a route for a conversation, in your browser
models:
  - rasheq/qwen3.5-router-0.8b
tags:
  - router
  - intent-classification
  - onnx
---

# qwen3.5-router

Write a list of routes (name + description) and a conversation. [rasheq/qwen3.5-router-0.8b](https://huggingface.co/rasheq/qwen3.5-router-0.8b) picks the one route for what the user wants now, or `other`.

The model runs in your browser with ONNX Runtime Web (4-bit weights, about 620 MB, cached after the first load). The answer can only be one of the listed names.
