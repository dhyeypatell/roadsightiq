"""Download the pinned baseline checkpoint (5.5 MB) and verify its SHA-256.

With --depth, download the depth model of the M7 research experiment (99 MB) instead.
"""

import argparse

from ml.checkpoints import PinnedFile, fetch, load_spec
from ml.depth import load_depth_spec

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", action="store_true", help="fetch the depth model instead")
    args = parser.parse_args()
    spec: PinnedFile = load_depth_spec() if args.depth else load_spec()
    fetch(spec)
    print(f"OK {spec.model_version}: {spec.size_bytes} bytes, sha256 {spec.sha256}")
