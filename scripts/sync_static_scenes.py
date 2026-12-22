"""Build the five NCR scene-v4.pyscene files from their scene-animation.pyscene siblings.

Run with --check to detect drift or --write to regenerate. Rebuild the diffuse
table and training pool after changes. Like Mogwai, only run trusted scenes.
"""

import argparse
import ast
from pathlib import Path
from textwrap import indent
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1] / "media/scenes"
PAIRS = ("veach-ajar", "bathroom", "kitchen", "cornell-box", "living-room")


def first_keys(block, nodes, lights):
    """Evaluate just the animation loops with symbolic node IDs, without loading meshes."""
    keys = {}

    class Track:
        def __init__(self, name, target, duration):
            self.target = target

        def addKeyframe(self, time, transform):
            if time == 0:
                if self.target in keys:
                    raise ValueError(f"Duplicate time-zero transform for {self.target}")
                keys[self.target] = vars(transform).copy()
            elif self.target not in keys:
                raise ValueError(f"No time-zero transform for {self.target}")

    Track.Behavior = SimpleNamespace(Cycle=0)
    builder = SimpleNamespace(addAnimation=lambda track: None,
                              createAnimation=lambda light, name, duration: Track(name, light, duration))
    namespace = dict(Animation=Track, sceneBuilder=builder, Transform=SimpleNamespace,
                     float3=lambda *xyz: xyz)
    namespace.update({target: target for target in nodes.keys() | lights.keys()})
    exec(compile(ast.Module(body=block, type_ignores=[]), "<scene motion>", "exec"), namespace)
    return keys


def generate(source):
    lines = source.splitlines()
    statements = ast.parse(source).body
    motion = statements[-1]
    if not isinstance(motion, ast.If) or ast.unparse(motion.test) != "AnimatedVersion":
        raise ValueError("Expected a final AnimatedVersion block")
    cut = next(i for i, stmt in enumerate(motion.body) if isinstance(stmt, ast.Import))
    path = motion.body[-1].value
    if ast.unparse(path.func) != "addCameraPath":
        raise ValueError("Missing camera path")
    poses, duration = path.args[2:]
    nodes, lights = {}, {}
    for stmt in ast.walk(ast.Module(body=statements[:-1], type_ignores=[])):
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
            func = ast.unparse(stmt.value.func)
            if func == "sceneBuilder.addNode":
                nodes[ast.unparse(stmt.targets[0])] = stmt
            elif func == "PointLight":
                lights[ast.unparse(stmt.targets[0])] = stmt

    keys = first_keys(motion.body[:cut], nodes, lights)
    for name, values in keys.items():
        if name in lights:
            if set(values) != {"translation"}:
                raise ValueError(f"Unsupported light keys for {name}")
            position = next(s for s in statements if isinstance(s, ast.Assign)
                            and ast.unparse(s.targets[0]) == name + ".position")
            # PointLight::updateFromAnimation takes forward from the negative Z column.
            lines[position.lineno - 1] = (f"{name}.position = float3{values['translation']}\n"
                                          f"{name}.direction = float3(0, 0, -1)")
        else:
            # A keyframe replaces the whole local transform, including the original translation.
            stmt = nodes[name]
            transform = [f"{name}_start = Transform()"]
            transform += [f"{name}_start.{key} = float3{value}" for key, value in values.items()]
            stmt.value.args[1] = ast.Name(id=name + "_start", ctx=ast.Load())
            lines[stmt.lineno - 1] = indent("\n".join(transform + [ast.unparse(stmt)]), " " * stmt.col_offset)

    # Retain the translated door meshes of the animated asset. Their rotation
    # and translation are already supplied by the door and handle tracks.
    for stmt in statements[:-1]:
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "AnimatedVersion":
            if not {"DoorNodeId", "DoorHandleNodeId"} <= keys.keys():
                raise ValueError("Unexpected conditional geometry")
            for i in range(stmt.lineno - 1, stmt.end_lineno):
                lines[i] = ""
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "DoorTransform":
            lines[stmt.lineno - 1] = ""
        for expr in ast.walk(stmt):
            if isinstance(expr, ast.IfExp) and ast.unparse(expr.test) == "AnimatedVersion":
                lines[expr.lineno - 1] = lines[expr.lineno - 1].replace(
                    ast.get_source_segment(source, expr), ast.unparse(expr.body))

    camera_end = next(s.end_lineno for s in statements if isinstance(s, ast.Expr)
                      and isinstance(s.value, ast.Call) and ast.unparse(s.value.func) == "sceneBuilder.addCamera")
    body = "\n".join(lines[camera_end:motion.lineno - 1]).strip()
    body = body.replace("# use this for animated version\n", "")
    body = "\n".join(line.rstrip() for line in body.splitlines()
                     if not line.lstrip().startswith(("# Pot1.", "#DoorTransform.")))
    while "\n\n\n" in body:
        body = body.replace("\n\n\n", "\n\n")
    result = f"""# Generated by scripts/sync_static_scenes.py from scene-animation.pyscene at t=0.
# Edit the animation source and regenerate this file and its .dgi and .gsp.
import os

poses = {ast.get_source_segment(source, poses)}
camera = Camera()
for field, value in poses[0].items():
    setattr(camera, field, value)
sceneBuilder.addCamera(camera)

{body}

if os.environ.get('NCR_STATIC_CAMERA_PATH') == '1':
    import sys
    sys.path.append('scripts/python')
    from camera_path import addCameraPath
    addCameraPath(sceneBuilder, camera, poses, {ast.unparse(duration)})
"""
    compile(result, "scene-v4.pyscene", "exec")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    parser.add_argument("scenes", nargs="*")
    args = parser.parse_args()
    stale = []
    for name in args.scenes or PAIRS:
        if name not in PAIRS:
            parser.error(f"Unknown paired scene {name}")
        source = ROOT / name / "scene-animation.pyscene"
        target = source.with_name("scene-v4.pyscene")
        text = generate(source.read_text(encoding="utf-8-sig"))
        if target.exists() and target.read_text(encoding="utf-8-sig") == text:
            print(f"OK {name}")
        elif args.write:
            target.write_text(text, encoding="utf-8")
            print(f"Generated {target}")
        else:
            stale.append(name)
    if stale:
        raise SystemExit("Out of sync: " + ", ".join(stale))


if __name__ == "__main__":
    main()
