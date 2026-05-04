---
name: SCP datasets and models to servers
description: Always download datasets/models locally first and SCP to remote servers with restricted networks
type: feedback
originSessionId: 31820232-1c0b-41db-9f5f-7e990e27563e
---
When a remote server can't access HuggingFace/PyPI (like the Chen server), always download locally and SCP — don't waste time trying mirrors or patches.

**Why:** The Chen server (122.225.39.134) has no access to huggingface.co. Spent hours trying mirrors, offline mode patches, etc. SCP from local is always faster and more reliable.

**How to apply:**
1. Download datasets: `datasets.load_dataset(...)` locally, then tar the HF cache and SCP
2. Download models: cache locally, tar `~/.cache/huggingface/hub/models--*`, SCP
3. Download pip wheels: `pip download -d /tmp/wheels/`, tar and SCP, `pip install --no-index --find-links=`
4. Always do this proactively — don't try network solutions on restricted servers first
