"""
Build the model library for libfranka < 0.18 clients into the package's prebuilt directory.

Without --cc, a compiler for the requested architecture is searched for (see find_compiler). Example
(x64 and ARM64 on an x86_64 Debian/Ubuntu machine with gcc-aarch64-linux-gnu installed):

    python -m franky_sim.model_library --arch x64
    python -m franky_sim.model_library --arch arm64
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from . import (
    ARCHITECTURE_NAMES,
    PREBUILT_DIR,
    ModelLibraryError,
    System,
    build_model_library,
    compiler_target,
    find_compiler,
    library_filename,
)


def main() -> None:
    names = {v: k for k, v in ARCHITECTURE_NAMES.items()}
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--arch",
        choices=sorted(names),
        default=None,
        help="Target architecture of the library (default: that of the C compiler).",
    )
    parser.add_argument(
        "--cc",
        default=None,
        help="C compiler to use (default: one building for --arch, or $CC or cc without --arch).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PREBUILT_DIR, help="Directory to place the library in."
    )
    args = parser.parse_args()

    if args.arch is not None and args.cc is None:
        arch = names[args.arch]
        try:
            compiler = find_compiler(arch)
        except ModelLibraryError as e:
            parser.error(str(e))
    else:
        compiler = args.cc or os.environ.get("CC") or "cc"
        target = compiler_target(compiler)
        if target is None:
            parser.error(f"C compiler {compiler} not found.")
        arch, system = target
        if arch is None or system != System.kLinux:
            parser.error(f"{compiler} does not build for a supported Linux architecture.")
        if args.arch is not None and names[args.arch] != arch:
            parser.error(f"{compiler} builds for {ARCHITECTURE_NAMES[arch]}, not {args.arch}.")
    path = build_model_library(args.output_dir / library_filename(arch), compiler=compiler)
    print(f"Built {path}")


if __name__ == "__main__":
    main()
