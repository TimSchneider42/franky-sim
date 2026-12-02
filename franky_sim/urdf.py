from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

URDF_PATH = Path(__file__).parent / "assets" / "fr3_clean.urdf"

with URDF_PATH.open() as f:
    FR3_URDF = f.read()


def _remove_accelerometers(urdf: str) -> str:
    """Remove the accelerometer links (and the joints attaching them) from a URDF."""
    root = ET.fromstring(urdf)
    removed_links = set()
    for link in list(root.findall("link")):
        if "accelerometer" in link.get("name", ""):
            root.remove(link)
            removed_links.add(link.get("name"))
    for joint in list(root.findall("joint")):
        if joint.find("child").get("link") in removed_links:
            root.remove(joint)
    return '<?xml version="1.0" ?>\n' + ET.tostring(root, encoding="unicode")


# Robot servers before version 10 provide a URDF without accelerometers. libfranka 0.14 to 0.17
# relies on this, as it attaches the load to the last frame of the model.
FR3_URDF_WITHOUT_ACCELEROMETERS = _remove_accelerometers(FR3_URDF)
