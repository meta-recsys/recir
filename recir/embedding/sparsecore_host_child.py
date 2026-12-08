# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Entry point of the SparseCore host-input process (`sparsecore_host_process`)."""

from recir.embedding.sparsecore_host_process import child_main
from recir.embedding.sparsecore_rowwise import host_arrays


def main() -> None:
    child_main(host_arrays)


if __name__ == "__main__":
    main()
