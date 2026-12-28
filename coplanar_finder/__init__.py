# SPDX-License-Identifier: GPL-3.0-or-later
"""Coplanar Finder: finds faces that lie in the same place and flicker (z-fighting), and moves them apart."""

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)
from bpy.types import Operator, Panel, PropertyGroup, UIList

from . import cli, scan

JA = {
    ("*", "Find Overlaps"): "重なりを探す",
    ("*", "Move Apart"): "ずらして直す",
    ("*", "Largest Gap"): "すき間の上限",
    ("*", "Largest Angle"): "角度の上限",
    ("*", "Smallest Overlap"): "重なりの下限",
    ("*", "Selected Only"): "選択した物だけ",
    ("*", "Inside One Object"): "1つの物の中も調べる",
    ("*", "Opposite Faces"): "裏表の重なりも調べる",
    ("*", "Step"): "ずらす量",
    ("*", "Chosen"): "選んだ1か所",
    ("*", "All"): "すべて",
    ("*", "No overlaps found"): "重なりはありません",
}


class CoplanarHit(PropertyGroup):
    a: StringProperty()
    b: StringProperty()
    area: FloatProperty()
    centre: FloatVectorProperty(size=3)
    normal: FloatVectorProperty(size=3)


def _show(self, context):
    """Clicking a line selects both objects and looks at the place."""
    if not 0 <= self.active < len(self.hits) or context.mode != 'OBJECT':
        return
    hit = self.hits[self.active]
    for ob in context.selected_objects:
        ob.select_set(False)
    for name in (hit.a, hit.b):
        ob = context.view_layer.objects.get(name.split(" [")[0])
        if ob and ob.visible_get():
            ob.select_set(True)
            context.view_layer.objects.active = ob
    size = max(hit.area ** 0.5 * 4, 0.05)
    for area in context.screen.areas if context.screen else ():
        if area.type == 'VIEW_3D':
            r3d = area.spaces.active.region_3d
            r3d.view_location = hit.centre
            r3d.view_distance = size


class CoplanarSettings(PropertyGroup):
    tolerance: FloatProperty(name="Largest Gap", description="Faces closer to each other than this are reported",
                             default=0.0005, min=0.0, soft_max=0.01, precision=5, subtype='DISTANCE')
    angle: FloatProperty(name="Largest Angle", description="Faces may be tilted against each other by this much",
                         default=0.00873, min=0.0, max=0.0873, precision=3, subtype='ANGLE')
    min_area: FloatProperty(name="Smallest Overlap", description="Smaller overlaps are ignored",
                            default=0.0001, min=0.0, soft_max=1.0, precision=5, unit='AREA')
    selected: BoolProperty(name="Selected Only", description="Look at the selected objects only")
    inside_one: BoolProperty(name="Inside One Object", default=True,
                             description="Also look for overlaps between parts of the same object")
    opposite: BoolProperty(name="Opposite Faces", description="Also report faces that look opposite ways. "
                           "They flicker only where back faces are drawn. They are never moved")
    step: FloatProperty(name="Step", description="How far the larger face is moved back",
                        default=0.001, min=0.00001, soft_max=0.01, precision=5, subtype='DISTANCE')
    hits: CollectionProperty(type=CoplanarHit)
    active: IntProperty(update=_show)
    searched: BoolProperty()

    def values(self, context):
        from math import degrees
        return dict(tolerance=self.tolerance, angle=degrees(self.angle), min_area=self.min_area,
                    inside_one=self.inside_one,
                    names={o.name for o in context.selected_objects} if self.selected else None)


def _store(settings, hits):
    settings.hits.clear()
    for h in hits:
        item = settings.hits.add()
        item.a, item.b, item.area, item.centre, item.normal = h.a, h.b, h.area, h.centre, h.normal
    settings["active"] = 0
    settings.searched = True


class COPLANAR_OT_find(Operator):
    bl_idname = "coplanar.find"
    bl_label = "Find Overlaps"
    bl_description = "List all faces that lie in the same plane and cover each other"

    def execute(self, context):
        s = context.scene.coplanar_finder
        hits = scan.scan(context, opposite=s.opposite, **s.values(context))
        _store(s, hits)
        self.report({'INFO'}, f"{len(hits)} overlapping places")
        return {'FINISHED'}


class COPLANAR_OT_fix(Operator):
    bl_idname = "coplanar.fix"
    bl_label = "Move Apart"
    bl_description = "Move the larger face of an overlap back, against its normal. The smaller one stays"
    bl_options = {'REGISTER', 'UNDO'}

    which: EnumProperty(items=(('ALL', "All", ""), ('ACTIVE', "Chosen", "")), default='ALL', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def execute(self, context):
        s = context.scene.coplanar_finder
        values, only = s.values(context), None
        if self.which == 'ACTIVE':
            if not 0 <= s.active < len(s.hits):
                return {'CANCELLED'}
            # the list may be older than the scene, or hold opposite faces: look the place up again
            chosen, only = s.hits[s.active], set()
            for i, h in enumerate(scan.scan(context, **values)):
                if {h.a, h.b} == {chosen.a, chosen.b} and max(abs(x - y) for x, y in zip(h.centre, chosen.centre)) < 1e-4:
                    only.add(i)
            if not only:
                self.report({'WARNING'}, "This place has changed or cannot be moved. Search again")
                return {'CANCELLED'}
        if only is None:
            moved, skipped = scan.fix_all(context, step=s.step, **values)
        else:
            moved, skipped = scan.fix(context, step=s.step, only=only, **values)
        _store(s, scan.scan(context, opposite=s.opposite, **values))
        for name, why in list(skipped.items())[:5]:
            self.report({'WARNING'}, f"{name}: {why}")
        self.report({'INFO'}, f"{moved} faces moved, {len(s.hits)} overlapping places left")
        return {'FINISHED'}


class COPLANAR_UL_hits(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0, flt_flag=0):
        row = layout.split(factor=0.75)
        row.label(text=f"{item.a}  |  {item.b}" if item.a != item.b else item.a, translate=False)
        unit = f"{item.area:.2f} m²" if item.area >= 0.1 else f"{item.area * 1e4:.1f} cm²"
        row.label(text=unit, translate=False)


class COPLANAR_PT_panel(Panel):
    bl_idname = "COPLANAR_PT_panel"
    bl_label = "Coplanar Finder"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Coplanar"

    def draw(self, context):
        s, layout = context.scene.coplanar_finder, self.layout
        col = layout.column()
        for name in ("tolerance", "angle", "min_area", "selected", "inside_one", "opposite"):
            col.prop(s, name)
        layout.operator("coplanar.find", icon='VIEWZOOM')
        if s.hits:
            layout.template_list("COPLANAR_UL_hits", "", s, "hits", s, "active", rows=6)
            layout.prop(s, "step")
            row = layout.row(align=True)
            row.operator("coplanar.fix", text="Chosen").which = 'ACTIVE'
            row.operator("coplanar.fix", text="All").which = 'ALL'
        elif s.searched:
            layout.label(text="No overlaps found", icon='CHECKMARK')


classes = (CoplanarHit, CoplanarSettings, COPLANAR_OT_find, COPLANAR_OT_fix, COPLANAR_UL_hits, COPLANAR_PT_panel)
_commands = []


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.coplanar_finder = PointerProperty(type=CoplanarSettings)
    bpy.app.translations.register(__name__, {"ja_JP": JA})
    _commands.append(bpy.utils.register_cli_command("coplanar_finder", cli.run))


def unregister():
    while _commands:
        bpy.utils.unregister_cli_command(_commands.pop())
    bpy.app.translations.unregister(__name__)
    del bpy.types.Scene.coplanar_finder
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
