#!/bin/bash
# Re-download all datasets (run from workspace root)
HF_HOME=$PWD/.hf_cache .venv/bin/python scripts/download_datasets.py
