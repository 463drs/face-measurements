"""Runs inside Blender, started by scripts/synthetic/generate.py: face parameters -> photo and its ground truth.

    blender -b -P blender_render.py -- FACES.json OUT_DIR

The truth is measured on separate renders where only the iris glows, seen through the cornea and without
eyelids: from an orthographic camera (millimetres) and from the photo camera (pixels).
"""
import json
import sys
import tempfile
from pathlib import Path

import addon_utils
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

# In-memory only: the preferences file is not saved.
addon_utils.enable("bl_ext.blender_org.mpfb", default_set=True)
from bl_ext.blender_org.mpfb.services import HumanService, LocationService, TargetService  # noqa: E402

ASSETS = Path(LocationService.get_user_data())
IRIS_MM = 11.7
FOCAL_MM, SENSOR_MM, SIZE_PX = 85.0, 28.5, (1900, 1900)  # of the clean series
SAMPLES, SAMPLES_AROUND = 96, 24  # `mixed` spends the full number only on the eyes
FOCAL_PX = FOCAL_MM / SENSOR_MM * SIZE_PX[0]
ORTHO_MM, ORTHO_PX = 100.0, (2000, 2000)
MM_PER_ORTHO_PX = ORTHO_MM / ORTHO_PX[0]
PANORAMAS = Path(bpy.utils.resource_path("LOCAL")) / "datafiles/studiolights/world"
FACE_LUMINANCE = {"african": 0.10, "asian": 0.20, "caucasian": 0.22}  # what the automatic exposure aims at

IRIS_COLORS = {  # major, minor, border
    "dark_brown": ((0.045, 0.020, 0.010), (0.020, 0.009, 0.005), (0.010, 0.006, 0.004)),
    "brown": ((0.10, 0.045, 0.018), (0.045, 0.018, 0.008), (0.020, 0.010, 0.006)),
    "hazel": ((0.17, 0.11, 0.035), (0.08, 0.045, 0.015), (0.030, 0.022, 0.012)),
    "green": ((0.13, 0.17, 0.08), (0.06, 0.08, 0.035), (0.025, 0.035, 0.025)),
    "blue": ((0.16, 0.27, 0.40), (0.08, 0.13, 0.22), (0.030, 0.050, 0.080)),
    "grey": ((0.24, 0.28, 0.31), (0.12, 0.14, 0.16), (0.045, 0.055, 0.065)),
}
SHAPE_TARGETS = {  # column -> targets for negative and positive values
    "head_width": ("head/head-scale-horiz-decr", "head/head-scale-horiz-incr"),
    "head_height": ("head/head-scale-vert-decr", "head/head-scale-vert-incr"),
    "head_fat": ("head/head-fat-decr", "head/head-fat-incr"),
    "nose_width": ("nose/nose-scale-horiz-decr", "nose/nose-scale-horiz-incr"),
    "nose_length": ("nose/nose-scale-vert-decr", "nose/nose-scale-vert-incr"),
    "nose_bridge_width": ("nose/nose-width1-decr", "nose/nose-width1-incr"),
    "nose_tip": ("nose/nose-point-down", "nose/nose-point-up"),
}


def load_shape(human, target: str, weight: float) -> None:
    folder = Path(LocationService.get_mpfb_data("targets"))
    TargetService.load_target(human, str(folder / f"{target}.target.gz"), weight=weight)


def key_coordinates(key) -> np.ndarray:
    out = np.empty(len(key.data) * 3, np.float32)
    key.data.foreach_get("co", out)
    return out.reshape(-1, 3)


def shift_eyes(human, shift_mm: float) -> None:
    """Move each eye with its lids by `shift_mm` away from the nose."""
    group = human.vertex_groups["helper-l-eye"].index
    eye = [v.index for v in human.data.vertices if any(g.group == group for g in v.groups)]
    basis = key_coordinates(human.data.shape_keys.key_blocks[0])[eye]
    for side in "lr":
        load_shape(human, f"eyes/{side}-eye-trans-{'out' if shift_mm > 0 else 'in'}", 0.0)
        key = human.data.shape_keys.key_blocks[-1]
        if side == "l":
            step_mm = abs((key_coordinates(key)[eye] - basis)[:, 0].mean()) * 1000
        key.slider_max = 10.0
        key.value = abs(shift_mm) / step_mm


def build_face(params: dict):
    """Returns the eyes object."""
    macro = TargetService.get_default_macro_info_dict()
    macro["gender"] = {"female": 0.0, "male": 1.0}[params["gender"]]
    macro["age"] = {"young": 0.5, "middleage": 0.68, "old": 0.85}[params["age"]]
    macro["weight"] = params["weight"]
    macro["race"] = {race: float(race == params["race"]) for race in macro["race"]}
    human = HumanService.create_human(macro_detail_dict=macro)
    for name, pair in SHAPE_TARGETS.items():
        load_shape(human, pair[params[name] > 0], abs(params[name]))
    shift_eyes(human, params["eye_shift_mm"])
    skin = f"{params['age']}_{params['race']}_{params['gender']}"
    HumanService.set_character_skin(str(ASSETS / "skins" / skin / f"{skin}.mhmat"), human)
    eyes = HumanService.add_mhclo_asset(str(ASSETS / "eyes/high-poly/high-poly.mhclo"), human, asset_type="Eyes",
                                        subdiv_levels=1, material_type="PROCEDURAL_EYES")
    for kind in ("Eyebrows", "Eyelashes"):
        name = params[kind.lower()]
        HumanService.add_mhclo_asset(str(ASSETS / kind.lower() / name / f"{name}.mhclo"), human, asset_type=kind)
    if "clothes" in params:
        name = params["clothes"]
        clothes = HumanService.add_mhclo_asset(str(ASSETS / "clothes" / name / f"{name}.mhclo"), human,
                                               asset_type="Clothes")
        if clothes is None or clothes.hide_render:
            raise RuntimeError(f"{params['image_id']}: clothes {name} were not put on")
    elif "environment" in params:
        raise ValueError(f"{params['image_id']}: a wide shot needs clothes")
    hair = params.get("hair", "none")
    if hair != "none":
        HumanService.add_mhclo_asset(str(ASSETS / "hair" / hair / f"{hair}.mhclo"), human, asset_type="Hair")
    human.scale = [params["head_scale"]] * 3  # everything else is parented to it
    bpy.context.view_layer.update()
    return eyes


class EyeMaterial:
    """Iris size and colour, and the switch to the glowing ground-truth mode (red: iris, green: pupil)."""

    def __init__(self, eyes, params: dict):
        node = next(n for n in eyes.material_slots[0].material.node_tree.nodes if n.type == "GROUP")
        self.inputs = node.inputs
        names = ("IrisMajorColor", "IrisMinorColor", "IrisSection4Color")
        for name, color in zip(names, IRIS_COLORS[params["iris_color"]]):
            self.inputs[name].default_value = (*color, 1)
        self.inputs["EyeWhiteColor"].default_value = (0.82, 0.77, 0.73, 1)
        self.inputs["PupilSize"].default_value = params["pupil_size"]

        tree = node.node_tree
        shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
        where = next(n for n in tree.nodes if n.type == "GROUP" and n.node_tree.name.startswith("EyeCoordinateInfo"))
        source = next(n for n in tree.nodes if n.type == "GROUP_INPUT")

        # The stock material fades to white inside the iris, which would put the visible edge 2% inside the true one.
        iris_colors = next(n for n in tree.nodes if n.type == "GROUP" and n.node_tree.name.startswith("IrisMain"))
        tree.links.new(source.outputs["IrisSection4Color"], iris_colors.inputs["EyeWhiteColor"])

        def math(operation, a, b):
            n = tree.nodes.new("ShaderNodeMath")
            n.operation = operation
            for socket, value in zip(n.inputs, (a, b)):
                if isinstance(value, float):
                    socket.default_value = value
                else:
                    tree.links.new(value, socket)
            return n.outputs[0]

        position, on_iris_layer = where.outputs["PositionWithinIris"], where.outputs["IsInRange"]
        color = tree.nodes.new("ShaderNodeCombineColor")
        tree.links.new(math("MULTIPLY", math("LESS_THAN", position, 1.0), on_iris_layer), color.inputs[0])
        in_pupil = math("LESS_THAN", position, source.outputs["PupilSize"])
        tree.links.new(math("MULTIPLY", in_pupil, on_iris_layer), color.inputs[1])
        tree.links.new(color.outputs[0], shader.inputs["Emission Color"])
        self.glow = shader.inputs["Emission Strength"]
        self.glow.default_value = 0.0

        self.mesh = eyes.data
        self.widen(1 / 0.967)

    def widen(self, factor: float) -> None:
        """Stretch the iris horizontally: the eye mesh maps a circle to a slightly narrow ellipse."""
        layer = self.mesh.uv_layers[0].data
        uv = np.empty(len(layer) * 2, np.float32)
        layer.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        for center in ((0.295, 0.3), (0.705, 0.7)):  # iris centres hard-coded in the material
            near = np.linalg.norm(uv - center, axis=1) < 0.29
            uv[near, 0] = center[0] + (uv[near, 0] - center[0]) / factor
        layer.foreach_set("uv", uv.ravel())
        self.mesh.update()

    @property
    def iris_size(self) -> float:
        return self.inputs["IrisToEyeWhiteRelation"].default_value

    @iris_size.setter
    def iris_size(self, value: float) -> None:
        self.inputs["IrisToEyeWhiteRelation"].default_value = value


def add_camera(name: str, target_mm: np.ndarray, distance_mm: float):
    camera = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    camera.location = (target_mm + (0, -distance_mm, 0)) / 1000
    camera.rotation_euler = (np.pi / 2, 0, 0)
    bpy.context.scene.collection.objects.link(camera)
    return camera


def setup_cycles() -> None:
    scene = bpy.context.scene
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == "OPTIX"
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.use_denoising = False  # it would smooth the iris edge
    scene.render.use_persistent_data = True
    scene.render.dither_intensity = 0.0
    scene.render.image_settings.color_mode = "RGBA"
    scene.world = scene.world or bpy.data.worlds.new("World")
    scene.world.use_nodes = True


def add_light(name: str, target, location, energy: float, size: float):
    light = bpy.data.objects.new(name, bpy.data.lights.new(name, "AREA"))
    light.data.energy, light.data.size, light.location = energy, size, location
    track = light.constraints.new("TRACK_TO")
    track.target, track.track_axis, track.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
    bpy.context.scene.collection.objects.link(light)
    return light


def setup_studio(eyes, target_mm: np.ndarray, distance_mm: float):
    """The fixed light and camera of the clean series."""
    scene = bpy.context.scene
    photo = add_camera("Photo", target_mm, distance_mm)
    photo.data.lens, photo.data.sensor_width = FOCAL_MM, SENSOR_MM
    for name, offset, energy, size in (("Key", (-0.9, -1.1, 0.7), 18, 0.7), ("Fill", (1.0, -1.1, 0.3), 9, 0.9)):
        add_light(name, eyes, target_mm / 1000 + offset, energy, size)
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.35, 0.35, 0.37, 1)
    return photo


def eye_centers(eyes) -> dict[str, Vector]:
    """World coordinates in metres."""
    points = [v.co for v in eyes.data.vertices]
    split = sum((p.x for p in points)) / len(points)
    halves = {"r": [p for p in points if p.x < split], "l": [p for p in points if p.x >= split]}
    return {side: eyes.matrix_world @ (sum(half, Vector()) / len(half)) for side, half in halves.items()}


def turn_head(eyes, yaw: float, pitch: float, roll: float) -> None:
    """Turn the head about the point between the eyes, signs as in `HeadPose`. The eyes keep looking along the camera
    axis and stay parallel, so the true PD does not change."""
    human = eyes.parent
    before = eye_centers(eyes)
    pivot = (before["r"] + before["l"]) / 2
    turn = (Matrix.Rotation(np.radians(roll), 4, "Y") @ Matrix.Rotation(-np.radians(pitch), 4, "X")
            @ Matrix.Rotation(np.radians(yaw), 4, "Z"))
    split = sum(v.co.x for v in eyes.data.vertices) / len(eyes.data.vertices)
    human.matrix_world = Matrix.Translation(pivot) @ turn @ Matrix.Translation(-pivot) @ human.matrix_world
    bpy.context.view_layer.update()

    to_world, back = eyes.matrix_world.copy(), turn.inverted()
    to_local = to_world.inverted()
    after = eye_centers(eyes)
    for v in eyes.data.vertices:
        center = after["r" if v.co.x < split else "l"]
        v.co = to_local @ (center + back @ (to_world @ v.co - center))
    eyes.data.update()


def setup_phone(eyes, target_mm: np.ndarray, params: dict):
    """A phone camera in a panorama with one more light. The eyes land at `face_x`, `face_y` of the frame."""
    scene = bpy.context.scene
    photo = add_camera("Photo", target_mm, params["distance_mm"])
    width, height = params["width"], params["height"]
    photo.data.sensor_fit = "VERTICAL"
    photo.data.sensor_height, photo.data.lens = 24.0, params["focal_px"] * 24.0 / height
    aim_x = np.arctan((params["face_x"] - 0.5) * width / params["focal_px"])
    aim_y = np.arctan((0.5 - params["face_y"]) * height / params["focal_px"])
    photo.rotation_euler = (np.pi / 2 - aim_y, 0, aim_x)

    azimuth, elevation = np.radians(params["light_azimuth_deg"]), np.radians(params["light_elevation_deg"])
    offset = 1.3 * np.array([np.sin(azimuth) * np.cos(elevation), -np.cos(azimuth) * np.cos(elevation),
                             np.sin(elevation)])
    light = add_light("Key", eyes, target_mm / 1000 + offset, params["light_watts"], params["light_size_m"])
    light.data.use_temperature, light.data.temperature = True, params["light_kelvin"]

    nodes, links = scene.world.node_tree.nodes, scene.world.node_tree.links
    panorama = nodes.new("ShaderNodeTexEnvironment")
    panorama.image = bpy.data.images.load(str(PANORAMAS / f"{params['environment']}.exr"))
    mapping, coordinates = nodes.new("ShaderNodeMapping"), nodes.new("ShaderNodeTexCoord")
    mapping.inputs["Rotation"].default_value[2] = np.radians(params["environment_deg"])
    links.new(coordinates.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], panorama.inputs["Vector"])
    links.new(panorama.outputs["Color"], nodes["Background"].inputs["Color"])
    return photo


def set_exposure(camera, size: tuple[int, int], eyes, params: dict) -> None:
    """Automatic exposure by the brightness between the eyes and the mouth, plus the error `exposure_ev`."""
    scene = bpy.context.scene
    small = (size[0] // 10, size[1] // 10)
    scene.render.image_settings.file_format = "OPEN_EXR"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "preview.exr"
        render(camera, path, small, samples=16)
        pixels = read_pixels(path)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "8"  # EXR leaves it at 16
    r, l = (pixel_position(camera, c, small) for c in eye_centers(eyes).values())
    span = int(l[0] - r[0])
    face = pixels[max(int(r[1]), 0):int(r[1]) + span, int(r[0]):int(l[0]) + 1, :3]
    luminance = float((face @ (0.2126, 0.7152, 0.0722)).mean())
    scene.view_settings.exposure = float(np.log2(FACE_LUMINANCE[params["race"]] / luminance)) + params["exposure_ev"]


def pixel_position(camera, point: Vector, size: tuple[int, int]) -> tuple[float, float]:
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = size
    bpy.context.view_layer.update()
    x, y, _ = world_to_camera_view(scene, camera, point)
    return x * size[0] - 0.5, (1 - y) * size[1] - 0.5


def read_pixels(path: Path) -> np.ndarray:
    """(H, W, C) values as stored in the file, first row at the top."""
    image = bpy.data.images.load(str(path))
    image.colorspace_settings.name = "Non-Color"
    width, height = image.size
    pixels = np.empty(width * height * image.channels, np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    return pixels.reshape(height, width, -1)[::-1]  # Blender rows go bottom to top


def render(camera, path: Path, size: tuple[int, int], samples: int, border=(0.0, 1.0, 0.0, 1.0)) -> None:
    """`border` is the rendered part of the frame: left, right, bottom, top as fractions."""
    scene = bpy.context.scene
    scene.render.use_border = border != (0.0, 1.0, 0.0, 1.0)
    (scene.render.border_min_x, scene.render.border_max_x,
     scene.render.border_min_y, scene.render.border_max_y) = border
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.cycles.samples = samples
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def eyes_border(camera, size: tuple[int, int], eyes) -> tuple[float, float, float, float]:
    r, l = (pixel_position(camera, c, size) for c in eye_centers(eyes).values())
    margin = 0.45 * (l[0] - r[0])
    edges = ((r[0] - margin) / size[0], (l[0] + margin) / size[0],
             1 - (max(r[1], l[1]) + margin) / size[1], 1 - (min(r[1], l[1]) - margin) / size[1])
    return tuple(float(np.clip(e, 0, 1)) for e in edges)


def render_truth(camera, size: tuple[int, int], eyes, material: EyeMaterial) -> dict:
    """Side ("r"/"l", the subject's) -> iris and pupil in pixels of `camera`."""
    scene = bpy.context.scene
    background, view = scene.world.node_tree.nodes["Background"].inputs["Strength"], scene.view_settings
    hidden = [o for o in scene.objects if o.type in ("MESH", "LIGHT") and o != eyes and not o.hide_render]
    transform, look, exposure = view.view_transform, view.look, view.exposure
    for o in hidden:
        o.hide_render = True
    background.default_value, material.glow.default_value = 0.0, 1.0
    view.view_transform, view.exposure = "Raw", 0.0
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "truth.png"
        render(camera, path, size, samples=16, border=eyes_border(camera, size, eyes))
        pixels = read_pixels(path)
    for o in hidden:
        o.hide_render = False
    background.default_value, material.glow.default_value = 1.0, 0.0
    view.view_transform, view.look, view.exposure = transform, look, exposure

    r, l = (pixel_position(camera, c, size) for c in eye_centers(eyes).values())
    middle = int((r[0] + l[0]) / 2)
    return {side: {part: blob(pixels[:, columns, channel], x0) for part, channel in (("iris", 0), ("pupil", 1))}
            for side, columns, x0 in (("r", slice(0, middle), 0), ("l", slice(middle, None), middle))}


def blob(mask: np.ndarray, x0: int) -> dict:
    """Centre and size of a glowing disc; pixel centres are at integer coordinates, as in OpenCV."""
    mask = mask > 0.5  # drops the faint glow around the iris
    ys, xs = np.indices(mask.shape)
    area = mask.sum()
    return {
        "x": float((mask * xs).sum() / area + x0), "y": float((mask * ys).sum() / area),
        "diameter": float(2 * np.sqrt(area / np.pi)),
        "width": float(mask.sum(axis=1).max()), "height": float(mask.sum(axis=0).max()),
    }


def pair_distance(truth: dict, part: str) -> float:
    r, l = truth["r"][part], truth["l"][part]
    return float(np.hypot(l["x"] - r["x"], l["y"] - r["y"]))


def fit_iris_size(camera, eyes, material: EyeMaterial) -> dict:
    """Make the visible iris a circle of `IRIS_MM`; returns the final truth in pixels of `camera`."""
    for _ in range(5):
        truth = render_truth(camera, ORTHO_PX, eyes, material)
        iris_mm = np.mean([truth[s]["iris"]["diameter"] for s in "rl"]) * MM_PER_ORTHO_PX
        aspect = np.mean([truth[s]["iris"]["width"] / truth[s]["iris"]["height"] for s in "rl"])
        if abs(iris_mm - IRIS_MM) < 0.02 and abs(aspect - 1) < 0.01:
            return truth
        material.widen(1 / aspect)
        material.iris_size *= IRIS_MM / (iris_mm / np.sqrt(aspect))
    raise RuntimeError(f"iris size did not converge: {iris_mm:.3f} mm, aspect {aspect:.3f}")


def render_face(params: dict, image_path: Path) -> dict:
    bpy.ops.wm.read_homefile(use_empty=True)
    eyes = build_face(params)
    material = EyeMaterial(eyes, params)
    v = np.array([eyes.matrix_world @ v.co for v in eyes.data.vertices]) * 1000
    target = np.array([0.0, v[:, 1].min(), (v[:, 2].min() + v[:, 2].max()) / 2])
    setup_cycles()
    ortho = add_camera("Ortho", target, distance_mm=1000.0)
    ortho.data.type, ortho.data.ortho_scale = "ORTHO", ORTHO_MM / 1000
    truth = fit_iris_size(ortho, eyes, material)

    if "environment" in params:
        size, focal_px = (params["width"], params["height"]), params["focal_px"]
        turn_head(eyes, params["yaw_deg"], params["pitch_deg"], params["roll_deg"])
        photo = setup_phone(eyes, target, params)
        set_exposure(photo, size, eyes, params)
    else:
        size, focal_px = SIZE_PX, FOCAL_PX
        photo = setup_studio(eyes, target, params["distance_mm"])
    in_photo = render_truth(photo, size, eyes, material)
    if "environment" in params:
        render(photo, image_path, size, SAMPLES_AROUND)
        render(photo, image_path.with_suffix(".eyes.png"), size, SAMPLES, eyes_border(photo, size, eyes))
    else:
        render(photo, image_path, size, SAMPLES)
    row = {
        "pd_mm": pair_distance(truth, "iris") * MM_PER_ORTHO_PX,
        "iris_mm": float(np.mean([truth[s]["iris"]["diameter"] for s in "rl"])) * MM_PER_ORTHO_PX,
        "focal_px": focal_px,
    }
    for side in "rl":
        for name in ("x", "y", "diameter"):
            row[f"iris_{side}_{name}_px"] = in_photo[side]["iris"][name]
    return row


def main() -> None:
    faces, out = sys.argv[sys.argv.index("--") + 1:]
    for params in json.loads(Path(faces).read_text()):
        name = params["image_id"].split("/")[-1]
        truth = render_face(params, Path(out) / f"{name}.png")
        (Path(out) / f"{name}.json").write_text(json.dumps(truth))
        print(f"FACE {params['image_id']}: PD {truth['pd_mm']:.2f} mm", flush=True)


main()
