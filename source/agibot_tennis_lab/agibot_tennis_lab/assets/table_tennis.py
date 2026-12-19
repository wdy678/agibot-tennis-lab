"""Procedural, regulation-size table-tennis table for Isaac Lab scenes."""

from __future__ import annotations

from collections.abc import Callable

import isaacsim.core.utils.prims as prim_utils
from pxr import Usd

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass


TABLE_LENGTH = 2.74
TABLE_WIDTH = 1.525
TABLE_HEIGHT = 0.76
NET_HEIGHT = 0.1525
NET_LENGTH = 1.83
TABLE_TOP_THICKNESS = 0.04

# The robot stands at the origin and strikes in +X.  A 0.60 m clearance keeps
# the near table edge outside the demonstrated racket workspace.
TABLE_NEAR_EDGE_X = 0.60
TABLE_CENTER_X = TABLE_NEAR_EDGE_X + 0.5 * TABLE_LENGTH


def _cuboid(
    prim_path: str,
    *,
    size: tuple[float, float, float],
    translation: tuple[float, float, float],
    color: tuple[float, float, float],
    collision: bool,
    physics_material: sim_utils.RigidBodyMaterialCfg | None = None,
    opacity: float = 1.0,
) -> None:
    cfg = sim_utils.CuboidCfg(
        size=size,
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=True,
            contact_offset=0.002,
            rest_offset=0.0,
        )
        if collision
        else None,
        physics_material=physics_material,
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=color,
            roughness=0.65,
            opacity=opacity,
        ),
    )
    cfg.func(prim_path, cfg, translation=translation)


def _cylinder(
    prim_path: str,
    *,
    radius: float,
    height: float,
    translation: tuple[float, float, float],
    color: tuple[float, float, float],
) -> None:
    cfg = sim_utils.CylinderCfg(
        radius=radius,
        height=height,
        axis="Z",
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, metallic=0.35, roughness=0.4),
    )
    cfg.func(prim_path, cfg, translation=translation)


@sim_utils.clone
def spawn_table_tennis_table(
    prim_path: str,
    cfg: "TableTennisTableCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **_: object,
) -> Usd.Prim:
    """Spawn one compound table and let Isaac Lab clone it across environments."""

    if prim_utils.is_prim_path_valid(prim_path):
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")
    root = prim_utils.create_prim(
        prim_path,
        prim_type="Xform",
        translation=translation,
        orientation=orientation,
    )

    top_surface_z = cfg.height
    top_center_z = top_surface_z - 0.5 * cfg.top_thickness
    half_length = 0.5 * cfg.length
    half_width = 0.5 * cfg.width

    table_material = sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="average",
        restitution_combine_mode="max",
        static_friction=0.25,
        dynamic_friction=0.20,
        restitution=0.88,
    )
    net_material = sim_utils.RigidBodyMaterialCfg(
        static_friction=0.45,
        dynamic_friction=0.35,
        restitution=0.10,
    )

    # Playing surface and regulation white markings.
    _cuboid(
        f"{prim_path}/Top",
        size=(cfg.length, cfg.width, cfg.top_thickness),
        translation=(0.0, 0.0, top_center_z),
        color=(0.025, 0.18, 0.32),
        collision=True,
        physics_material=table_material,
    )
    line_width = 0.02
    line_height = 0.001
    line_z = top_surface_z + 0.5 * line_height
    for name, size, pos in (
        ("SideLineLeft", (cfg.length, line_width, line_height), (0.0, half_width - 0.5 * line_width, line_z)),
        ("SideLineRight", (cfg.length, line_width, line_height), (0.0, -half_width + 0.5 * line_width, line_z)),
        ("EndLineNear", (line_width, cfg.width, line_height), (-half_length + 0.5 * line_width, 0.0, line_z)),
        ("EndLineFar", (line_width, cfg.width, line_height), (half_length - 0.5 * line_width, 0.0, line_z)),
        ("CenterLine", (cfg.length, 0.003, line_height), (0.0, 0.0, line_z)),
    ):
        _cuboid(
            f"{prim_path}/{name}",
            size=size,
            translation=pos,
            color=(0.95, 0.95, 0.95),
            collision=False,
        )

    # A thin collidable net gives the ball physically meaningful faults while
    # remaining cheap enough to clone in batched training scenes.
    net_center_z = top_surface_z + 0.5 * cfg.net_height
    _cuboid(
        f"{prim_path}/Net",
        size=(0.012, cfg.net_length, cfg.net_height),
        translation=(0.0, 0.0, net_center_z),
        color=(0.035, 0.055, 0.075),
        collision=True,
        physics_material=net_material,
        opacity=0.72,
    )
    _cuboid(
        f"{prim_path}/NetTopBand",
        size=(0.014, cfg.net_length, 0.012),
        translation=(0.0, 0.0, top_surface_z + cfg.net_height - 0.006),
        color=(0.96, 0.96, 0.96),
        collision=False,
    )

    frame_color = (0.10, 0.11, 0.12)
    post_height = cfg.net_height + 0.055
    for side, y in (("Left", 0.5 * cfg.net_length), ("Right", -0.5 * cfg.net_length)):
        _cylinder(
            f"{prim_path}/NetPost{side}",
            radius=0.014,
            height=post_height,
            translation=(0.0, y, top_surface_z + 0.5 * post_height - 0.015),
            color=frame_color,
        )

    # Four legs and two lateral braces form a stable, collidable underframe.
    leg_height = cfg.height - cfg.top_thickness
    leg_x = half_length - 0.34
    leg_y = half_width - 0.20
    for x_name, x in (("Near", -leg_x), ("Far", leg_x)):
        for y_name, y in (("Left", leg_y), ("Right", -leg_y)):
            _cuboid(
                f"{prim_path}/Leg{x_name}{y_name}",
                size=(0.055, 0.055, leg_height),
                translation=(x, y, 0.5 * leg_height),
                color=frame_color,
                collision=True,
            )
        _cuboid(
            f"{prim_path}/Brace{x_name}",
            size=(0.045, 2.0 * leg_y, 0.045),
            translation=(x, 0.0, 0.43),
            color=frame_color,
            collision=True,
        )

    return root


@configclass
class TableTennisTableCfg(sim_utils.SpawnerCfg):
    """Spawner configuration for a static table-tennis table."""

    func: Callable = spawn_table_tennis_table

    length: float = TABLE_LENGTH
    width: float = TABLE_WIDTH
    height: float = TABLE_HEIGHT
    net_height: float = NET_HEIGHT
    net_length: float = NET_LENGTH
    top_thickness: float = TABLE_TOP_THICKNESS


def make_table_tennis_table_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Table",
    center_x: float = TABLE_CENTER_X,
) -> AssetBaseCfg:
    """Return a scene asset positioned for a robot striking along +X."""

    return AssetBaseCfg(
        prim_path=prim_path,
        spawn=TableTennisTableCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(center_x, 0.0, 0.0)),
    )
