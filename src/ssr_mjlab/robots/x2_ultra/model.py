"""AgiBot X2 Ultra 31-DoF MJCF builder with fitted capsule colliders and SSR sites."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ssr_mjlab import DOCS_ROOT, get_x2_source_dir
from ssr_mjlab.robots.x2_ultra.config import (
    ALL_DEFAULT_JOINT_POS,
    ALL_EFFORT_LIMITS_NM,
    ALL_JOINT_NAMES,
    CAMERA_MOUNTS,
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    FOOT_SOLE_OFFSET,
    JOINT_ARMATURE,
    JOINT_FRICTIONLOSS,
    JOINT_SOFT_LIMIT_FACTOR,
    TERMINATION_EXCLUDED_BODIES,
)

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg

DECIMATED_MESH_DIR: Path = Path(__file__).resolve().parent / "meshes_decimated"

_NO_HEAD_REF_XML: Path = DOCS_ROOT / "x2_ultra_no_head.xml"

_CONTACT_EXCLUSIONS: tuple[tuple[str, str], ...] = (
    ("pelvis", "left_hip_roll_link"),
    ("pelvis", "right_hip_roll_link"),
    ("left_elbow_link", "left_wrist_pitch_link"),
    ("right_elbow_link", "right_wrist_pitch_link"),
)


def _parse_vec(text: str | None, default: tuple[float, ...]) -> np.ndarray:
    if not text:
        return np.array(default, dtype=np.float64)
    return np.fromstring(text, sep=" ", dtype=np.float64)


def _fmt_vec(arr: np.ndarray | tuple[float, ...]) -> str:
    return " ".join(f"{float(x):.8g}" for x in arr)


def _quat_wxyz_to_rot(q_wxyz: np.ndarray) -> Rotation:
    return Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])


def _rot_to_quat_wxyz(rot: Rotation) -> np.ndarray:
    x, y, z, w = rot.as_quat()
    return np.array([w, x, y, z], dtype=np.float64)


def _element_transform(elem: ET.Element) -> tuple[np.ndarray, Rotation]:
    pos = _parse_vec(elem.attrib.get("pos"), (0.0, 0.0, 0.0))
    if "quat" in elem.attrib:
        rot = _quat_wxyz_to_rot(_parse_vec(elem.attrib["quat"], (1.0, 0.0, 0.0, 0.0)))
    elif "euler" in elem.attrib:
        euler = _parse_vec(elem.attrib["euler"], (0.0, 0.0, 0.0))
        rot = Rotation.from_euler("XYZ", euler)
    else:
        rot = Rotation.identity()
    return pos, rot


def _apply_capsule_collisions_from_reference(root: ET.Element) -> None:
    """Replace heavy official mesh colliders with the fitted capsules from docs/x2_ultra_no_head.xml."""
    if not _NO_HEAD_REF_XML.exists():
        raise FileNotFoundError(f"Missing reference collision XML: {_NO_HEAD_REF_XML}")
    ref_root = ET.parse(_NO_HEAD_REF_XML).getroot()

    ref_geoms_by_body: dict[str, list[ET.Element]] = {}
    ref_sites_by_body: dict[str, list[ET.Element]] = {}
    for body in ref_root.iter("body"):
        bname = body.attrib["name"]
        cols = [
            ET.fromstring(ET.tostring(g, encoding="unicode"))
            for g in body.findall("geom")
            if g.attrib.get("class") in ("collision", "foot")
        ]
        sites = [
            ET.fromstring(ET.tostring(s, encoding="unicode"))
            for s in body.findall("site")
            if s.attrib.get("name") in ("left_foot", "right_foot")
        ]
        ref_geoms_by_body[bname] = cols
        if sites:
            ref_sites_by_body[bname] = sites

    for body in root.iter("body"):
        bname = body.attrib["name"]
        # Remove original mesh collision geoms
        for g in list(body.findall("geom")):
            if g.attrib.get("class") in ("collision", "foot") or g.attrib.get("group") == "3":
                body.remove(g)
        for col in ref_geoms_by_body.get(bname, []):
            body.append(col)
        for site in ref_sites_by_body.get(bname, []):
            body.append(site)

    # Sync <default class="collision"> and <default class="foot"> from reference XML
    ref_defaults = ref_root.find("default")
    orig_defaults = root.find("default")
    if ref_defaults is not None and orig_defaults is not None:
        root.remove(orig_defaults)
        root.insert(2, ET.fromstring(ET.tostring(ref_defaults, encoding="unicode")))

    # Restore all 4 adjacent-body contact exclusions from docs/x2_ultra_no_head.xml
    old_contact = root.find("contact")
    if old_contact is not None:
        root.remove(old_contact)
    contact_el = ET.SubElement(root, "contact")
    for body1, body2 in _CONTACT_EXCLUSIONS:
        ET.SubElement(contact_el, "exclude", {"body1": body1, "body2": body2})


def _add_ssr_sites(root: ET.Element) -> None:
    """Attach canonical foot sole, hand palm, and depth camera sites on the 31-DoF tree."""
    bodies = {b.attrib["name"]: b for b in root.iter("body")}

    # Sole sites at center bottom of the 7 foot sole capsules
    for side in ("right", "left"):
        foot_body = bodies[f"{side}_ankle_roll_link"]
        ET.SubElement(
            foot_body,
            "site",
            {
                "name": f"{side}_foot_sole",
                "pos": _fmt_vec(FOOT_SOLE_OFFSET),
                "size": "0.01",
            },
        )

    # Hand palm sites on *_wrist_roll_link at the midpoint of *_hand_collision
    for side in ("right", "left"):
        wrist_body = bodies[f"{side}_wrist_roll_link"]
        hand_geom = next(
            g
            for g in wrist_body.findall("geom")
            if g.attrib.get("name") == f"{side}_hand_collision"
        )
        ft = _parse_vec(hand_geom.attrib["fromto"], (0.0,) * 6)
        palm_center = 0.5 * (ft[:3] + ft[3:])
        ET.SubElement(
            wrist_body,
            "site",
            {"name": f"{side}_hand", "pos": _fmt_vec(palm_center), "size": "0.01"},
        )

    # Depth camera sites for all supported camera mounts (waist D435i on waist_yaw_link,
    # head Gemini 335 on head_pitch_link). Each site's +X points along optical forward pitched
    # downward by pitch_down_deg about +Y.
    for mount in CAMERA_MOUNTS.values():
        cam_pos = mount["pos"]
        cam_pitch_rad = np.deg2rad(float(mount["pitch_down_deg"]))
        cam_rot = Rotation.from_euler("y", cam_pitch_rad)
        ET.SubElement(
            bodies[str(mount["parent_body"])],
            "site",
            {
                "name": str(mount["site_name"]),
                "pos": _fmt_vec(cam_pos),
                "quat": _fmt_vec(_rot_to_quat_wxyz(cam_rot)),
                "size": "0.015",
            },
        )


def _strip_xml_sections(root: ET.Element) -> None:
    """Strip <actuator>, <sensor>, and <option>; MJLab/sim2sim configs own them."""
    for tag in ("actuator", "sensor", "option"):
        el = root.find(tag)
        if el is not None:
            root.remove(el)


def build_x2_ultra_xml() -> str:
    """Return the processed 31-DoF AgiBot X2 Ultra MJCF XML string (all 31 joints articulated)."""
    source_xml = get_x2_source_dir() / "x2_ultra.xml"
    tree = ET.parse(source_xml)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str((get_x2_source_dir() / "meshes").resolve()))
        compiler.set("fusestatic", "false")

    _apply_capsule_collisions_from_reference(root)
    _add_ssr_sites(root)
    _strip_xml_sections(root)
    return ET.tostring(root, encoding="unicode")


def build_x2_ultra_spec(
    *, contact_priority: int = 1, enable_self_collision: bool = False
) -> mujoco.MjSpec:
    """Build the MuJoCo MjSpec for the full 31-DoF AgiBot X2 Ultra."""
    xml_str = build_x2_ultra_xml()
    spec = mujoco.MjSpec.from_string(xml_str)
    for geom in spec.geoms:
        is_collision = geom.group == 3 or (geom.contype != 0)
        if is_collision:
            geom.contype = 1
            geom.conaffinity = 1 if enable_self_collision else 0
            geom.priority = contact_priority
            is_foot = geom.name and "foot" in geom.name and "collision" in geom.name
            geom.condim = 3 if is_foot else 1
        else:
            geom.contype = 0
            geom.conaffinity = 0
    for jnt in spec.joints:
        if jnt.type != mujoco.mjtJoint.mjJNT_FREE:
            jnt.armature = JOINT_ARMATURE
            jnt.frictionloss = JOINT_FRICTIONLOSS
    return spec


@lru_cache(maxsize=1)
def get_termination_contact_bodies() -> tuple[str, ...]:
    """Return non-excluded robot bodies that carry at least one active collision geom."""
    spec = build_x2_ultra_spec(contact_priority=1)
    excluded = set(TERMINATION_EXCLUDED_BODIES)
    bodies: list[str] = []
    for body in spec.bodies:
        if body.name == "world" or body.name in excluded:
            continue
        if any(g.contype != 0 or g.conaffinity != 0 for g in body.geoms):
            bodies.append(body.name)
    return tuple(bodies)


def make_x2_ultra_cfg(*, contact_priority: int = 1) -> EntityCfg:
    """Create MJLab EntityCfg for the full 31-DoF AgiBot X2 Ultra using HOME_KEYFRAME."""
    from mjlab.actuator import BuiltinMotorActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    return EntityCfg(
        spec_fn=lambda: build_x2_ultra_spec(contact_priority=contact_priority),
        init_state=EntityCfg.InitialStateCfg(
            pos=DEFAULT_ROOT_POS,
            rot=DEFAULT_ROOT_QUAT_WXYZ,
            lin_vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
            joint_pos=dict(
                zip(ALL_JOINT_NAMES, ALL_DEFAULT_JOINT_POS, strict=True)
            ),
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(
                BuiltinMotorActuatorCfg(
                    target_names_expr=(name,),
                    effort_limit=effort,
                    armature=JOINT_ARMATURE,
                )
                for name, effort in zip(
                    ALL_JOINT_NAMES, ALL_EFFORT_LIMITS_NM, strict=True
                )
            ),
            soft_joint_pos_limit_factor=JOINT_SOFT_LIMIT_FACTOR,
        ),
    )


def get_occluder_mesh_manifest() -> dict[str, list[dict[str, object]]]:
    """Return decimated STL paths and body-local transforms for all moving links."""
    xml_str = build_x2_ultra_xml()
    root = ET.fromstring(xml_str)
    asset_el = root.find("asset")
    assert asset_el is not None
    mesh_files: dict[str, tuple[str, np.ndarray]] = {}
    for m in asset_el.findall("mesh"):
        name = m.attrib["name"]
        fname = Path(m.attrib["file"]).name
        scale = _parse_vec(m.attrib.get("scale"), (1.0, 1.0, 1.0))
        mesh_files[name] = (fname, scale)

    manifest: dict[str, list[dict[str, object]]] = {}
    for body in root.iter("body"):
        bname = body.attrib["name"]
        entries: list[dict[str, object]] = []
        for g in body.findall("geom"):
            if g.attrib.get("type") != "mesh" or "mesh" not in g.attrib:
                continue
            mname = g.attrib["mesh"]
            if "imu" in mname:
                continue
            fname, scale = mesh_files[mname]
            dec_path = DECIMATED_MESH_DIR / fname
            pos, rot = _element_transform(g)
            entries.append(
                {
                    "mesh_name": mname,
                    "decimated_path": dec_path,
                    "source_path": (get_x2_source_dir() / "meshes" / fname).resolve(),
                    "pos": pos.astype(np.float32),
                    "quat_wxyz": _rot_to_quat_wxyz(rot).astype(np.float32),
                    "scale": scale.astype(np.float32),
                }
            )
        if entries:
            manifest[bname] = entries
    return manifest
