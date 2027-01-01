---
viewer_mode: traces
pretty_name: Chat traces
tags:
- agent-traces
- format:agent-traces
- traces
configs:
- config_name: default
  default: true
  data_files:
  - split: train
    path:
    - '*.jsonl'
---

# Chat traces · Nuclide Research |||

Chat sessions pushed from the share menu, one `.jsonl` file per conversation in the Hub's
[Session Traces Format](https://huggingface.co/docs/hub/session-traces-format).

Published by **Nuclide Research |||** ([www.nuclide-research.com](https://www.nuclide-research.com/)).
