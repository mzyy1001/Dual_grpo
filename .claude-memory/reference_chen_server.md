---
name: Chen GPU server (8x A100-80GB)
description: Powerful GPU server with 8x A100-80GB, 64 cores, 2TB RAM for large-scale experiments
type: reference
originSessionId: 31820232-1c0b-41db-9f5f-7e990e27563e
---
Chen GPU server:
- Host: 122.225.39.134
- Port: 2222
- User: chenhongrui
- SSH key: ~/.ssh/id_server_chen
- Password: f6d5f588-19e0 (backup)
- Connect: `ssh -i ~/.ssh/id_server_chen -p 2222 chenhongrui@122.225.39.134`
- GPUs: 8x NVIDIA A100-SXM4-80GB
- CPU: 64 cores, 2TB RAM
- Data dir: /data/chenhongrui (3.5TB, use for big files)
- Conda env: /data/anaconda3/envs/med_rec (Python 3.12, torch 2.5.1+cu124, transformers, peft)
- Project deployed at: /data/chenhongrui/multi-agent-train
- Note: Network is very slow for pip downloads — download locally and SCP instead
