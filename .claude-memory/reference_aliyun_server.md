---
name: Aliyun GPU server
description: Remote Aliyun server for running experiments in parallel with local RTX 4090
type: reference
originSessionId: 31820232-1c0b-41db-9f5f-7e990e27563e
---
Aliyun server for parallel experiment execution:
- Public IP: 42.121.161.85 (private VPC: 172.17.249.53)
- SSH key: ~/.ssh/aliyun4.pem (copied from Windows)
- User: root
- Connect: `ssh -i ~/.ssh/aliyun4.pem root@42.121.161.85`
- Note: User plans to replace with a GPU instance for parallel training
