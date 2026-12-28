# Coplanar Finder

A Blender add-on that finds faces lying in the same place, the ones that flicker in games and renders (z-fighting), and moves them apart.

[日本語](README.ja.md)

![Before and after](docs/before_after.png)

## Why

Kit-built levels are full of small overlaps: a sign flush with its wall, a floor tile level with the slab under it. In the viewport they are easy to miss, in the game they flicker. Looking for them by eye takes hours.

Coplanar Finder checks the whole visible scene and lists every place, largest first.

## What it does

- Compares all visible objects, with modifiers and collection instances, as they are drawn
- Works for faces in any direction, not only along the axes
- Calculates the real overlap area, so neighbours that only touch are not reported
- Click a line in the list to select both objects and look at the place
- Moves the larger face back by a small step and leaves the smaller one where it is. Stacks of several faces are spread out in order
- Runs without a window and returns exit code 1 when it finds something, for use in build scripts

Only numpy is used, which comes with Blender.

## Install

Blender 4.2 or later. Tested with 5.0 on Windows.

1. Download the zip from the Releases page
2. In Blender: *Edit > Preferences > Get Extensions > Install from Disk*

The panel is in the sidebar of the 3D View (`N`), tab *Coplanar*.

![Panel](docs/panel.png)

## Settings

| Setting | Meaning | Default |
|---|---|---|
| Largest Gap | Faces closer than this are reported | 0.5 mm |
| Largest Angle | How much they may be tilted against each other | 0.5° |
| Smallest Overlap | Smaller places are ignored | 1 cm² |
| Selected Only | Look at the selected objects only | off |
| Inside One Object | Also compare parts of the same object | on |
| Opposite Faces | Also report faces that look opposite ways | off |
| Step | How far the larger face is moved | 1 mm |

Keep *Step* larger than *Largest Gap*, or the same place is found again.

## Command line

```
blender -b level.blend --command coplanar_finder --json overlaps.json
```

Options: `--tolerance` (mm), `--angle` (degrees), `--min-area` (cm²), `--opposite`, `--between-objects`.

## What it cannot do

- It does not move faces of instances, linked files, meshes shared by several objects, or objects with modifiers or shape keys. If the other face can be moved, that one moves instead, otherwise the object is named in a message
- Moving a face also moves its corners, so the faces beside it become shorter by the same step
- It reports overlaps even where another object hides them
- Curved surfaces are compared triangle by triangle, which can give many small places

## Speed

160,000 triangles lying in one single plane take about 10 seconds, 300,000 scattered ones about 3 seconds (Python 3.14, one processor core).

## Development

```
python -m pytest tests/test_core.py
blender -b --factory-startup --python-exit-code 1 --python tests/test_blender.py
```

`core.py` is plain numpy and knows nothing about Blender, `scan.py` reads and changes scenes, `__init__.py` holds the panel. See [CONTRIBUTING.md](CONTRIBUTING.md).

The tool grew out of the work on the horror game *17:17*. It was written with the help of AI (Claude).

## License

[GPL-3.0-or-later](LICENSE)
