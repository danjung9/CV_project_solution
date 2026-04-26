# RAFT-Stereo Attribution

This directory vendors a minimal inference-only subset of RAFT-Stereo:

- Upstream: https://github.com/princeton-vl/RAFT-Stereo
- License: MIT
- Upstream copyright: Copyright (c) 2021 Princeton Vision & Learning Lab

Copied files:

- `core/raft_stereo.py`
- `core/update.py`
- `core/extractor.py`
- `core/corr.py`
- `core/utils/utils.py`
- Supporting `__init__.py` files
- `LICENSE`

Compatibility patch:

- Removed the unused `from opt_einsum import contract` import from `core/update.py` so the ROS runtime does not need an unused dependency.
