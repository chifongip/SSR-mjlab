"""AgiBot X2 Ultra MJCF builder with excluded head joints, fixed-link inertia merging, and fitted capsule colliders."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ssr_mjlab import DOCS_ROOT, PACKAGE_ROOT, get_x2_source_dir
from ssr_mjlab.robots.x2_ultra.config import (
    CANONICAL_JOINT_NAMES,
    DEFAULT_JOINT_POS,
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    EFFORT_LIMITS_NM,
    EXCLUDED_JOINTS,
    FOOT_SOLE_OFFSET,
    JOINT_ARMATURE,
    JOINT_FRICTIONLOSS,
    JOINT_SOFT_LIMIT_FACTOR,
    TERMINATION_EXCLUDED_BODIES,
    WAIST_CAMERA_MOUNT,
)

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg

DECIMATED_MESH_DIR: Path = Path(__file__).resolve().parent / "meshes_decimated"

_NO_HEAD_REF_XML: Path = DOCS_ROOT / "x2_ultra_no_head.xml"

# Collapse order matters: leaves must merge into parents before parents merge upward.
_MERGE_STEPS: tuple[tuple[str, str], ...] = (
    # Head links (2 head joints excluded per user specification) -> torso_link
    ("head_pitch_link", "head_yaw_link"),
    ("head_yaw_link", "torso_link"),
    # Wrist links -> elbow_link (6 wrist joints welded)
    ("left_wrist_roll_link", "left_wrist_pitch_link"),
    ("left_wrist_pitch_link", "left_wrist_yaw_link"),
    ("left_wrist_yaw_link", "left_elbow_link"),
    ("right_wrist_roll_link", "right_wrist_pitch_link"),
    ("right_wrist_pitch_link", "right_wrist_yaw_link"),
    ("right_wrist_yaw_link", "right_elbow_link"),
    # Waist pitch/roll welded: merge torso_link up or weld waist_pitch_link into torso_link
    # while keeping torso_link rigidly attached to waist_yaw_link at waist_pitch_link's offset.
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


def _inertial_in_parent(
    inertial_el: ET.Element, parent_pos: np.ndarray, parent_rot: Rotation
) -> tuple[float, np.ndarray, np.ndarray]:
    mass = float(inertial_el.attrib["mass"])
    local_pos, local_rot = _element_transform(inertial_el)
    diag = _parse_vec(inertial_el.attrib["diaginertia"], (1e-6, 1e-6, 1e-6))
    rot = parent_rot * local_rot
    rmat = rot.as_matrix()
    inertia = rmat @ np.diag(diag) @ rmat.T
    center = parent_pos + parent_rot.apply(local_pos)
    return mass, center, inertia


def _write_merged_inertial(
    parent_body: ET.Element, mass: float, center: np.ndarray, inertia: np.ndarray
) -> None:
    sym = 0.5 * (inertia + inertia.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    # Ensure a proper right-handed rotation matrix (det == +1)
    if np.linalg.det(eigvecs) < 0.0:
        eigvecs[:, 0] *= -1.0
    eigvals = np.maximum(eigvals, 1e-9)
    q_wxyz = _rot_to_quat_wxyz(Rotation.from_matrix(eigvecs))

    old = parent_body.find("inertial")
    if old is not None:
        parent_body.remove(old)
    el = ET.Element(
        "inertial",
        {
            "pos": _fmt_vec(center),
            "quat": _fmt_vec(q_wxyz),
            "mass": f"{mass:.8g}",
            "diaginertia": _fmt_vec(eigvals),
        },
    )
    parent_body.insert(0, el)


def _merge_inertial_pair(
    parent_body: ET.Element,
    child_body: ET.Element,
    rel_pos: np.ndarray,
    rel_rot: Rotation,
) -> None:
    c_in = child_body.find("inertial")
    if c_in is None:
        return
    p_in = parent_body.find("inertial")
    if p_in is None:
        m1, c1, i1 = _inertial_in_parent(c_in, rel_pos, rel_rot)
        _write_merged_inertial(parent_body, m1, c1, i1)
        return

    m0, c0, i0 = _inertial_in_parent(p_in, np.zeros(3), Rotation.identity())
    m1, c1, i1 = _inertial_in_parent(c_in, rel_pos, rel_rot)
    total_mass = m0 + m1
    center = (m0 * c0 + m1 * c1) / total_mass
    inertia = i0 + i1
    for m, d in ((m0, c0 - center), (m1, c1 - center)):
        inertia += m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    _write_merged_inertial(parent_body, total_mass, center, inertia)


def _transform_geom_or_site(
    elem: ET.Element, rel_pos: np.ndarray, rel_rot: Rotation
) -> None:
    if "fromto" in elem.attrib:
        ft = _parse_vec(elem.attrib["fromto"], (0.0,) * 6)
        p0 = rel_pos + rel_rot.apply(ft[:3])
        p1 = rel_pos + rel_rot.apply(ft[3:])
        elem.set("fromto", _fmt_vec(np.concatenate([p0, p1])))
        return
    l_pos, l_rot = _element_transform(elem)
    new_pos = rel_pos + rel_rot.apply(l_pos)
    new_rot = rel_rot * l_rot
    elem.set("pos", _fmt_vec(new_pos))
    elem.attrib.pop("euler", None)
    elem.set("quat", _fmt_vec(_rot_to_quat_wxyz(new_rot)))


def _find_body_and_parent(
    root: ET.Element, name: str
) -> tuple[ET.Element, ET.Element] | None:
    for parent in root.iter("body"):
        for child in parent.findall("body"):
            if child.attrib.get("name") == name:
                return child, parent
    return None


def _merge_child_into_parent(
    worldbody: ET.Element, child_name: str, expected_parent_name: str
) -> None:
    found = _find_body_and_parent(worldbody, child_name)
    if found is None:
        raise ValueError(f"Body {child_name!r} not found in MJCF worldbody")
    child, parent = found
    if parent.attrib.get("name") != expected_parent_name:
        raise ValueError(
            f"Expected {child_name!r} parent to be {expected_parent_name!r}, "
            f"got {parent.attrib.get('name')!r}"
        )

    rel_pos, rel_rot = _element_transform(child)
    _merge_inertial_pair(parent, child, rel_pos, rel_rot)

    for tag in ("geom", "site"):
        for sub in list(child.findall(tag)):
            _transform_geom_or_site(sub, rel_pos, rel_rot)
            parent.append(sub)

    for grandchild in list(child.findall("body")):
        g_pos, g_rot = _element_transform(grandchild)
        new_pos = rel_pos + rel_rot.apply(g_pos)
        new_rot = rel_rot * g_rot
        grandchild.set("pos", _fmt_vec(new_pos))
        grandchild.attrib.pop("euler", None)
        grandchild.set("quat", _fmt_vec(_rot_to_quat_wxyz(new_rot)))
        parent.append(grandchild)

    parent.remove(child)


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

    # Add contact exclusions for adjacent bodies (only pairs that remain after merging)
    old_contact = root.find("contact")
    if old_contact is not None:
        root.remove(old_contact)
    contact_el = ET.SubElement(root, "contact")
    ET.SubElement(
        contact_el, "exclude", {"body1": "pelvis", "body2": "left_hip_roll_link"}
    )
    ET.SubElement(
        contact_el, "exclude", {"body1": "pelvis", "body2": "right_hip_roll_link"}
    )


def _add_ssr_sites_and_weld_waist(root: ET.Element) -> None:
    bodies = {b.attrib["name"]: b for b in root.iter("body")}

    # Weld waist_pitch_link into torso_link while keeping torso_link as a rigidly attached body under waist_yaw_link
    worldbody = root.find("worldbody")
    assert worldbody is not None
    torso = bodies["torso_link"]
    waist_pitch = bodies["waist_pitch_link"]
    waist_yaw = bodies["waist_yaw_link"]

    # Remove waist_roll_joint from torso_link and waist_pitch_joint from waist_pitch_link
    for b in (torso, waist_pitch):
        for j in list(b.findall("joint")):
            if j.attrib.get("name") in ("waist_roll_joint", "waist_pitch_joint"):
                b.remove(j)

    # Transfer torso_link directly under waist_yaw_link with waist_pitch_link's offset,
    # and merge waist_pitch_link's inertial + visuals into waist_yaw_link below.
    wp_pos, wp_rot = _element_transform(waist_pitch)
    t_pos, t_rot = _element_transform(torso)
    combined_pos = wp_pos + wp_rot.apply(t_pos)
    combined_rot = wp_rot * t_rot

    waist_pitch.remove(torso)
    torso.set("pos", _fmt_vec(combined_pos))
    torso.set("quat", _fmt_vec(_rot_to_quat_wxyz(combined_rot)))
    waist_yaw.append(torso)

    # Now waist_pitch_link has no child bodies; merge its inertial and geoms into waist_yaw_link
    _merge_child_into_parent(worldbody, "waist_pitch_link", "waist_yaw_link")

    # Re-index bodies after merging head & wrists (already merged in build step before/after)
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

    # Hand palm sites on elbow_link (transformed center of hand_collision (0,0,-0.11) on wrist_roll_link)
    # Use the transformed capsule midpoint of left/right_hand_collision!
    for side in ("right", "left"):
        elbow_body = bodies[f"{side}_elbow_link"]
        hand_geom = next(
            g
            for g in elbow_body.findall("geom")
            if g.attrib.get("name") == f"{side}_hand_collision"
        )
        ft = _parse_vec(hand_geom.attrib["fromto"], (0.0,) * 6)
        palm_center = 0.5 * (ft[:3] + ft[3:])
        ET.SubElement(
            elbow_body,
            "site",
            {"name": f"{side}_hand", "pos": _fmt_vec(palm_center), "size": "0.01"},
        )

    # Waist depth camera site on waist_yaw_link (pitched down 50 deg about +Y from +X forward).
    # Note: Warp kernel rays shoot along local [tx, ty, 1] or [tx, ty, -1] explicitly in frame;
    # Here the camera site's +X points along optical forward axis (matching base link frame)
    # pitched downward +50 deg about +Y.
    cam_pos = WAIST_CAMERA_MOUNT["pos"]
    cam_pitch_rad = np.deg2rad(float(WAIST_CAMERA_MOUNT["pitch_down_deg"]))
    cam_rot = Rotation.from_euler("y", cam_pitch_rad)
    ET.SubElement(
        bodies[str(WAIST_CAMERA_MOUNT["parent_body"])],
        "site",
        {
            "name": str(WAIST_CAMERA_MOUNT["site_name"]),
            "pos": _fmt_vec(cam_pos),
            "quat": _fmt_vec(_rot_to_quat_wxyz(cam_rot)),
            "size": "0.015",
        },
    )


def _prune_excluded_joints_and_xml_sections(root: ET.Element) -> None:
    # Remove joints in EXCLUDED_JOINTS on remaining links (head/wrist joints vanish when merged,
    # but handle defensively in case any survived).
    excluded = set(EXCLUDED_JOINTS)
    for body in root.iter("body"):
        for j in list(body.findall("joint")):
            if j.attrib.get("name") in excluded:
                body.remove(j)

    # Strip <actuator>, <sensor>, and <option>; MJLab configs own timestep, actuators, and sensors
    for tag in ("actuator", "sensor", "option"):
        el = root.find(tag)
        if el is not None:
            root.remove(el)


def build_x2_ultra_xml() -> str:
    """Return the processed 21-DoF AgiBot X2 Ultra MJCF XML string."""
    source_xml = get_x2_source_dir() / "x2_ultra.xml"
    tree = ET.parse(source_xml)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str((get_x2_source_dir() / "meshes").resolve()))
        compiler.set("fusestatic", "false")

    _apply_capsule_collisions_from_reference(root)
    worldbody = root.find("worldbody")
    assert worldbody is not None

    for child_name, parent_name in _MERGE_STEPS:
        _merge_child_into_parent(worldbody, child_name, parent_name)

    _add_ssr_sites_and_weld_waist(root)
    _prune_excluded_joints_and_xml_sections(root)
    return ET.tostring(root, encoding="unicode")


def build_x2_ultra_spec(
    *, contact_priority: int = 1, enable_self_collision: bool = False
) -> mujoco.MjSpec:
    """Build the MuJoCo MjSpec for the 21-DoF AgiBot X2 Ultra."""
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
    """Create MJLab EntityCfg for the 21-DoF AgiBot X2 Ultra using HOME_KEYFRAME."""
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
                zip(CANONICAL_JOINT_NAMES, DEFAULT_JOINT_POS, strict=True)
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
                    CANONICAL_JOINT_NAMES, EFFORT_LIMITS_NM, strict=True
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
