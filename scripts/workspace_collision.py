"""Mesh collisions for the offline left-arm workspace scan."""

import io

import numpy as np
import trimesh

from pico_teleop.sim.instrument import instrument_model
from pico_teleop.sim.official_urdf_state import official_arm_state_to_json
from pico_teleop.sim.transforms import pose_matrix
from pico_teleop.webxr_server import JAKA_DESCRIPTION_ROOT, ROOT


def load_scene_mesh(state, url):
    if url in state.solid_tool_assets:
        return trimesh.load_mesh(io.BytesIO(state.solid_tool_assets[url]), file_type="stl")
    if url.startswith("/assets/grip_urdf/"):
        return trimesh.load_mesh(ROOT / "grip_urdf" / url.removeprefix("/assets/grip_urdf/"))
    return trimesh.load_mesh(JAKA_DESCRIPTION_ROOT / url.removeprefix("/assets/jaka_description/"))


class WorkspaceCollision:
    def __init__(self, state, clearance):
        self.config = state.sim_config_data
        self.model = state.official_models["left"]
        self.clearance = clearance
        self.meshes = {}
        self.left = trimesh.collision.CollisionManager()
        self.left_body = trimesh.collision.CollisionManager()
        self.other = trimesh.collision.CollisionManager()
        self.frame = trimesh.collision.CollisionManager()
        self.frame.add_object("frame", trimesh.creation.box(
            extents=self.config["frame"]["size"],
            transform=pose_matrix(**self.config["frame"]["origin_in_world"]),
        ))

        for arm in state.sim_state()["arms"]:
            for part in arm["meshes"]:
                url = part["collision_mesh"] or part["visual_mesh"]
                if url is None:
                    continue
                if url not in self.meshes:
                    self.meshes[url] = load_scene_mesh(state, url)
                mesh = self.meshes[url]
                transform = np.asarray(part["transform"])
                name = part["link"]
                if arm["name"] == "left":
                    self.left.add_object(name, mesh, transform)
                    # Link_0 is bolted to the support frame.
                    if name != "Link_0":
                        self.left_body.add_object(name, mesh, transform)
                else:
                    self.other.add_object(f"{arm['name']}/{name}", mesh, transform)

        self.adjacent = {frozenset((j.parent, j.child)) for j in self.model.joints}
        tool = instrument_model(self.config["arms"]["left"]["instrument"]["urdf"])
        self.adjacent.update(frozenset(("instrument_" + j.parent, "instrument_" + j.child)) for j in tool.joints)
        self.adjacent.update((
            frozenset(("Link_6", "instrument_base_link")),
            # Shared hinge contact in the supplied jaw meshes.
            frozenset(("instrument_jaw_c3", "instrument_jaw_c6")),
        ))

    def set_port(self, rcm, center, radii, rotation, radius, *, additional_ports=()):
        shell = trimesh.creation.icosphere(subdivisions=5)
        shell.vertices = (shell.vertices * radii) @ rotation.T + center
        keep = np.ones(len(shell.faces),dtype=bool)
        for port in (rcm,*additional_ports):
            inside_port = np.linalg.norm(shell.vertices - port, axis=1) <= radius
            keep &= ~inside_port[shell.faces].all(axis=1)
        shell.update_faces(keep)
        shell.remove_unreferenced_vertices()
        self.wall = trimesh.collision.CollisionManager()
        self.wall.add_object("abdomen_wall", shell)

    def check(self, q):
        arm = official_arm_state_to_json("left", self.config, self.model, q)
        for part in arm["meshes"]:
            if part["collision_mesh"] is None and part["visual_mesh"] is None:
                continue
            name = part["link"]
            transform = np.asarray(part["transform"])
            self.left.set_transform(name, transform)
            if name != "Link_0":
                self.left_body.set_transform(name, transform)
        _, intersecting = self.left.in_collision_internal(return_names=True)
        return {
            "self_collision": bool({frozenset(pair) for pair in intersecting} - self.adjacent),
            "frame_collision": self._collides(self.left_body, self.frame),
            "abdomen_collision": self._collides(self.left, self.wall),
            "inter_arm_collision": self._collides(self.left, self.other),
        }

    def _collides(self, arm, obstacle):
        return arm.in_collision_other(obstacle) or (
            self.clearance > 0.0 and arm.min_distance_other(obstacle) < self.clearance
        )
