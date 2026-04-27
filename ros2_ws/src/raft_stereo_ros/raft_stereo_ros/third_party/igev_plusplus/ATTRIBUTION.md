Vendored IGEV++ inference code
==============================

Upstream: https://github.com/gangweix/IGEV-plusplus
Pinned commit: 099dec97989780d151700459c682df1cc2c18e88
License: MIT

Copied files:

- LICENSE
- core/__init__.py
- core/igev_stereo.py
- core/update.py
- core/extractor.py
- core/geometry.py
- core/submodule.py
- core/utils/__init__.py
- core/utils/utils.py

Only inference dependencies required by `core.igev_stereo.IGEVStereo` are vendored.
Training scripts, dataset loaders, evaluation scripts, demo images, and real-time
IGEV files are intentionally excluded.
