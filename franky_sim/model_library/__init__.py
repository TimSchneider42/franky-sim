"""
Model library served to clients with libfranka < 0.18 (robot server versions < 10).

These libfranka versions do not compute kinematics and dynamics themselves but download a shared
library implementing them from the robot (``LoadModelLibrary`` command). ``fcimodels.c`` implements
this ABI for the simulated robot, with the robot parameters taken from the URDF the simulation uses.

The shared library is looked up in this order:

1. A prebuilt binary shipped with the package (``prebuilt/``, built by ``python -m
   franky_sim.model_library``, e.g. when building the wheel).
2. A binary in the user cache directory that was compiled earlier.
3. Otherwise, the library is compiled and cached in the user cache directory, if a C compiler for
   the client platform is available (see ``find_compiler``).
"""

from __future__ import annotations

import enum
import hashlib
import logging
import os
import shlex
import shutil
import subprocess
import tempfile
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..urdf import FR3_URDF

logger = logging.getLogger(__name__)

SOURCE_PATH = Path(__file__).parent / "fcimodels.c"
PREBUILT_DIR = Path(__file__).parent / "prebuilt"


class Architecture(enum.IntEnum):
    """CPU architectures as encoded in libfranka's LoadModelLibrary request."""

    kX64 = 0
    kX86 = 1
    kARM = 2
    kARM64 = 3


class System(enum.IntEnum):
    """Operating systems as encoded in libfranka's LoadModelLibrary request."""

    kLinux = 0
    kWindows = 1


ARCHITECTURE_NAMES = {
    Architecture.kX64: "x64",
    Architecture.kX86: "x86",
    Architecture.kARM: "arm",
    Architecture.kARM64: "arm64",
}


class ModelLibraryError(Exception):
    pass


# Architecture prefixes of the target triples reported by `<compiler> -dumpmachine`
_TRIPLE_ARCHITECTURES = (
    (("x86_64", "amd64"), Architecture.kX64),
    (("i386", "i486", "i586", "i686"), Architecture.kX86),
    (("aarch64", "arm64"), Architecture.kARM64),
    (("arm",), Architecture.kARM),
)

# Target triples of common (cross) compilers, which are named `<triple>-gcc`
_CROSS_COMPILER_TRIPLES = {
    Architecture.kX64: ("x86_64-linux-gnu",),
    Architecture.kX86: ("i686-linux-gnu",),
    Architecture.kARM64: ("aarch64-linux-gnu",),
    Architecture.kARM: ("arm-linux-gnueabihf", "arm-linux-gnueabi"),
}


def _parse_target_triple(triple: str) -> tuple[Optional[Architecture], Optional[System]]:
    triple = triple.lower()
    cpu = triple.split("-", 1)[0]
    architecture = next(
        (arch for prefixes, arch in _TRIPLE_ARCHITECTURES if cpu.startswith(prefixes)), None
    )
    if "linux" in triple:
        system = System.kLinux
    elif "mingw" in triple or "windows" in triple:
        system = System.kWindows
    else:
        system = None
    return architecture, system


def compiler_target(compiler: str) -> Optional[tuple[Optional[Architecture], Optional[System]]]:
    """
    Return the platform the given C compiler builds for, or None if the compiler is not available.
    """
    cmd = shlex.split(compiler)
    if not cmd or shutil.which(cmd[0]) is None:
        return None
    try:
        result = subprocess.run(
            [*cmd, "-dumpmachine"], check=True, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return _parse_target_triple(result.stdout.strip())


def find_compiler(architecture: Architecture, system: System = System.kLinux) -> str:
    """
    Find a C compiler that builds for the given platform: ``$CC``, the default compilers (``cc``,
    ``gcc``, ``clang``) and cross compilers named ``<triple>-gcc`` are tried in this order.
    """
    candidates = [os.environ["CC"]] if os.environ.get("CC") else []
    candidates += ["cc", "gcc", "clang"]
    if system == System.kLinux:
        candidates += [f"{triple}-gcc" for triple in _CROSS_COMPILER_TRIPLES[architecture]]

    found = []
    for compiler in dict.fromkeys(candidates):
        target = compiler_target(compiler)
        if target is None:
            continue
        if target == (architecture, system):
            return compiler
        found.append(compiler)
    raise ModelLibraryError(
        f"No C compiler for {ARCHITECTURE_NAMES[architecture]} {system.name[1:]} found "
        f"(tried {', '.join(dict.fromkeys(candidates))}; found but building for other platforms: "
        f"{', '.join(found) or 'none'}). Install one, e.g. "
        f"{_CROSS_COMPILER_TRIPLES[architecture][0]}-gcc, or point $CC to one."
    )


def _rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _parse_origin(element: Optional[ET.Element]) -> tuple[np.ndarray, np.ndarray]:
    if element is None:
        return np.eye(3), np.zeros(3)
    xyz = np.array([float(v) for v in element.get("xyz", "0 0 0").split()])
    rpy = [float(v) for v in element.get("rpy", "0 0 0").split()]
    return _rpy_to_matrix(rpy), xyz


def generate_params_header(urdf: str = FR3_URDF, flange_link: str = "link8") -> str:
    """Generate the C header with the robot parameters used by fcimodels.c from a URDF."""
    root = ET.fromstring(urdf)
    links = {link.get("name"): link for link in root.findall("link")}
    joints_by_child = {joint.find("child").get("link"): joint for joint in root.findall("joint")}

    # Walk from the flange back to the root of the chain
    chain = []
    link = flange_link
    while link in joints_by_child:
        joint = joints_by_child[link]
        chain.append(joint)
        link = joint.find("parent").get("link")
    chain.reverse()

    revolute = [j for j in chain if j.get("type") in ("revolute", "continuous")]
    if len(revolute) != 7:
        raise ValueError(f"Expected 7 revolute joints up to {flange_link}, found {len(revolute)}.")

    # Fixed joints before the first revolute joint are merged into the base, fixed joints after the
    # last revolute joint form the flange transform.
    first, last = chain.index(revolute[0]), chain.index(revolute[-1])
    if any(j.get("type") != "fixed" for j in chain[:first] + chain[last + 1 :]):
        raise ValueError("Unsupported joint type in kinematic chain.")
    if last - first != 6:
        raise ValueError("Fixed joints between revolute joints are not supported.")

    base = np.eye(4)
    for joint in chain[:first]:
        R, p = _parse_origin(joint.find("origin"))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        base = base @ T

    joint_R, joint_p, masses, coms, inertias = [], [], [], [], []
    for i, joint in enumerate(revolute):
        axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()])
        if not np.allclose(axis, [0, 0, 1]):
            raise ValueError(f"Joint {joint.get('name')}: only z-axis joints are supported.")
        R, p = _parse_origin(joint.find("origin"))
        if i == 0:
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, p
            T = base @ T
            R, p = T[:3, :3], T[:3, 3]
        joint_R.append(R)
        joint_p.append(p)

        inertial = links[joint.find("child").get("link")].find("inertial")
        if inertial is None:
            masses.append(0.0)
            coms.append(np.zeros(3))
            inertias.append(np.zeros((3, 3)))
            continue
        R_in, com = _parse_origin(inertial.find("origin"))
        a = inertial.find("inertia").attrib
        inertia = np.array(
            [
                [float(a["ixx"]), float(a["ixy"]), float(a["ixz"])],
                [float(a["ixy"]), float(a["iyy"]), float(a["iyz"])],
                [float(a["ixz"]), float(a["iyz"]), float(a["izz"])],
            ]
        )
        masses.append(float(inertial.find("mass").get("value")))
        coms.append(com)
        inertias.append(R_in @ inertia @ R_in.T)

    flange = np.eye(4)
    for joint in chain[last + 1 :]:
        R, p = _parse_origin(joint.find("origin"))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        flange = flange @ T
        if links[joint.find("child").get("link")].find("inertial") is not None:
            raise ValueError("Links with inertia after the last revolute joint are not supported.")

    def fmt(a) -> str:
        a = np.asarray(a)
        if a.ndim == 0:
            return repr(float(a))
        return "{" + ", ".join(fmt(e) for e in a) + "}"

    lines = [
        "/* Generated by franky_sim.model_library from the URDF. Do not edit. */",
        "#pragma once",
        f"static const double kJointOriginR[7][3][3] = {fmt(joint_R)};",
        f"static const double kJointOriginP[7][3] = {fmt(joint_p)};",
        f"static const double kFlangeR[3][3] = {fmt(flange[:3, :3])};",
        f"static const double kFlangeP[3] = {fmt(flange[:3, 3])};",
        f"static const double kLinkMass[7] = {fmt(masses)};",
        f"static const double kLinkCom[7][3] = {fmt(coms)};",
        f"static const double kLinkInertia[7][3][3] = {fmt(inertias)};",
        "",
    ]
    return "\n".join(lines)


def source_hash(urdf: str = FR3_URDF) -> str:
    """Hash identifying a build of the model library (source code and robot parameters)."""
    h = hashlib.sha256()
    h.update(SOURCE_PATH.read_bytes())
    h.update(generate_params_header(urdf).encode())
    return h.hexdigest()[:16]


def library_filename(architecture: Architecture, urdf: str = FR3_URDF) -> str:
    return f"libfcimodels-linux-{ARCHITECTURE_NAMES[architecture]}-{source_hash(urdf)}.so"


def build_model_library(
    output_path: Path | str,
    compiler: Optional[str] = None,
    urdf: str = FR3_URDF,
    extra_flags: Sequence[str] = (),
) -> Path:
    """Compile the model library into output_path using the given C compiler."""
    output_path = Path(output_path)
    if compiler is None:
        compiler = os.environ.get("CC", "cc")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "fcimodels_params.h").write_text(generate_params_header(urdf))
        tmp_output = Path(tmp) / output_path.name
        cmd = [
            *shlex.split(compiler),
            "-O2",
            "-std=c99",
            "-shared",
            "-fPIC",
            "-fvisibility=hidden",
            "-I",
            tmp,
            *extra_flags,
            str(SOURCE_PATH),
            "-o",
            str(tmp_output),
            "-lm",
        ]
        logger.info(f"Building model library: {' '.join(cmd)}")
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        # Atomic replace, so that concurrent builds do not observe partially written files
        tmp_target = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
        tmp_target.write_bytes(tmp_output.read_bytes())
        os.replace(tmp_target, output_path)
    return output_path


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "franky-sim" / "model_library"


_library_cache: dict[tuple[Architecture, System], bytes] = {}
_library_cache_lock = threading.Lock()


def get_model_library(
    architecture: Architecture | int, system: System | int = System.kLinux
) -> bytes:
    """
    Return the model library binary for the given client platform.

    :raises ModelLibraryError: If no library is available for this platform and none can be built.
    """
    try:
        architecture = Architecture(architecture)
        system = System(system)
    except ValueError:
        raise ModelLibraryError(
            f"Unknown client platform (architecture {architecture}, system {system})."
        )
    if system != System.kLinux:
        raise ModelLibraryError("The simulated model library is only available for Linux clients.")

    with _library_cache_lock:
        key = (architecture, system)
        if key not in _library_cache:
            _library_cache[key] = _load_model_library(architecture)
        return _library_cache[key]


def _load_model_library(architecture: Architecture) -> bytes:
    filename = library_filename(architecture)
    for directory in (PREBUILT_DIR, _cache_dir()):
        path = directory / filename
        if path.exists():
            return path.read_bytes()

    compiler = find_compiler(architecture)
    path = _cache_dir() / filename
    try:
        build_model_library(path, compiler=compiler)
    except (OSError, subprocess.CalledProcessError) as e:
        details = e.stderr if isinstance(e, subprocess.CalledProcessError) else str(e)
        raise ModelLibraryError(f"Failed to compile the model library with {compiler}: {details}")
    return path.read_bytes()
