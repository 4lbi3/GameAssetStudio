# Godot 4 `.gdshader` & Game Feel Reference (`gl_compatibility` Safe)

All shaders below work cleanly in Godot `4.6.3` under both `forward_plus` and `gl_compatibility` (OpenGL 3.3).

---

## 1. Hit Flash + Pixel Dissolve (`res://shaders/hit_flash.gdshader`)

```glsl
shader_type canvas_item;

uniform float flash_amount : hint_range(0.0, 1.0) = 0.0;
uniform vec4 flash_color : source_color = vec4(1.0, 0.96, 0.85, 1.0);
uniform float dissolve_amount : hint_range(0.0, 1.0) = 0.0;

void fragment() {
    vec4 tex = texture(TEXTURE, UV);
    if (dissolve_amount > 0.001) {
        // Stepped 8x8 Bayer-like deterministic pixel dither dissolve (no external noise texture needed)
        vec2 px = floor(FRAGCOORD.xy * 0.5);
        float thresh = fract(sin(dot(px, vec2(12.9898, 78.233))) * 43758.5453);
        if (thresh < dissolve_amount) {
            discard;
        }
    }
    vec3 final_rgb = mix(tex.rgb, flash_color.rgb, flash_amount);
    COLOR = vec4(final_rgb, tex.a) * COLOR;
}
```

---

## 2. Root-Pinned Foliage Wind Sway (`res://shaders/foliage_sway.gdshader`)

Keeps `UV.y` bottom roots anchored cleanly to the tile/shadow while gently swaying upper grass blades and tree leaves:

```glsl
shader_type canvas_item;

uniform float sway_speed : hint_range(0.2, 6.0) = 1.8;
uniform float sway_strength : hint_range(0.0, 6.0) = 2.0;
uniform float phase_offset = 0.0;

void vertex() {
    float weight = clamp(1.0 - UV.y, 0.0, 1.0);
    weight = weight * weight; // Roots stay 100% locked
    VERTEX.x += sin(TIME * sway_speed + phase_offset + VERTEX.y * 0.08) * sway_strength * weight;
}
```

---

## 3. Stepped Pixel Contact Shadow (`res://shaders/contact_shadow.gdshader`)

Attach to a centered `ColorRect` or blank `Sprite2D` (`size = Vector2(36, 12)`) directly beneath character/monster feet (`z_index = -1`):

```glsl
shader_type canvas_item;

uniform vec4 shadow_tint : source_color = vec4(0.08, 0.11, 0.22, 0.38);

void fragment() {
    vec2 p = (UV - vec2(0.5)) * vec2(2.0, 2.0);
    // Snap to 16x6 coarse ellipse texels for zero anti-aliased "soft sticker" halo
    vec2 q = (floor(UV * vec2(24.0, 10.0)) + 0.5) / vec2(24.0, 10.0);
    vec2 qp = (q - vec2(0.5)) * vec2(2.0, 2.0);
    float d = dot(qp, qp);
    COLOR = (d <= 0.92) ? shadow_tint : vec4(0.0);
}
```

---

## 4. Gentle Pixel Water Shimmer (`res://shaders/water_shimmer.gdshader`)

```glsl
shader_type canvas_item;

uniform float speed : hint_range(0.1, 4.0) = 1.1;
uniform float wave_amp : hint_range(0.0, 0.03) = 0.004;

void fragment() {
    vec2 uv = UV;
    uv.x += sin(TIME * speed + uv.y * 28.0) * wave_amp;
    vec4 c = texture(TEXTURE, uv);
    float sparkle = step(0.96, sin(TIME * 2.2 + uv.x * 40.0 + uv.y * 24.0) * 0.5 + 0.5);
    c.rgb += vec3(0.08, 0.10, 0.12) * sparkle * c.a;
    COLOR = c;
}
```

---

## 5. Warm Sunbeam / Atmosphere Screen Tint (`res://shaders/atmosphere_tint.gdshader`)

Apply sparingly (`alpha ~0.08–0.15`) on a top `ColorRect` (`mouse_filter = IGNORE`) inside `CanvasLayer` or `AtmosphereCanvas` to tie foreground & background together thermally:

```glsl
shader_type canvas_item;

uniform vec4 warm_top_left : source_color = vec4(1.0, 0.92, 0.72, 0.10);
uniform vec4 cool_vignette : source_color = vec4(0.08, 0.12, 0.24, 0.14);

void fragment() {
    float sun = clamp(1.0 - length(UV - vec2(0.08, 0.06)) * 1.15, 0.0, 1.0);
    float edge = smoothstep(0.45, 0.95, length(UV - vec2(0.5)) * 1.25);
    vec4 col = mix(vec4(0.0), warm_top_left, sun);
    col = mix(col, cool_vignette, edge * 0.75);
    COLOR = col;
}
```

---

## 6. Compact `GameFeel.gd` Helper (Hitstop, Trauma Shake, Squash & Flash)

```gdscript
class_name GameFeel
extends RefCounted

static func hit_flash(node: CanvasItem, duration: float = 0.09) -> void:
    if node == null:
        return
    var mat := node.material
    if mat is ShaderMaterial:
        mat.set_shader_parameter("flash_amount", 1.0)
        var tw := node.create_tween()
        tw.tween_method(
            func(v: float) -> void: mat.set_shader_parameter("flash_amount", v),
            1.0, 0.0, duration
        )

static func squash_stretch(node: Node2D, scale_peak: Vector2 = Vector2(1.18, 0.84), duration: float = 0.16) -> void:
    if node == null:
        return
    var base := node.scale
    var tw := node.create_tween()
    tw.tween_property(node, "scale", Vector2(base.x * scale_peak.x, base.y * scale_peak.y), duration * 0.35).set_trans(Tween.TRANS_QUAD).set_ease(Tween.EASE_OUT)
    tw.tween_property(node, "scale", base, duration * 0.65).set_trans(Tween.TRANS_ELASTIC).set_ease(Tween.EASE_OUT)

static func camera_shake(cam: Camera2D, tree: SceneTree, strength: float = 4.0, steps: int = 5, step_s: float = 0.03) -> void:
    if cam == null or tree == null:
        return
    for i in range(steps):
        var decay := 1.0 - float(i) / float(max(1, steps))
        cam.offset = Vector2(randf_range(-1.0, 1.0), randf_range(-1.0, 1.0)) * strength * decay
        await tree.create_timer(step_s).timeout
    cam.offset = Vector2.ZERO

static func spawn_ambient_motes(parent: Node2D, area: Vector2 = Vector2(480, 270), tint: Color = Color(1.0, 0.96, 0.72, 0.55)) -> CPUParticles2D:
    var p := CPUParticles2D.new()
    p.amount = 18
    p.lifetime = 5.5
    p.preprocess = 3.0
    p.emission_shape = CPUParticles2D.EMISSION_SHAPE_RECTANGLE
    p.emission_rect_extents = area * 0.5
    p.position = area * 0.5
    p.direction = Vector2(0.4, -0.2)
    p.spread = 35.0
    p.initial_velocity_min = 4.0
    p.initial_velocity_max = 10.0
    p.gravity = Vector2.ZERO
    p.scale_amount_min = 1.0
    p.scale_amount_max = 2.0
    p.color = tint
    parent.add_child(p)
    return p
```

---

## 7. Unpack Trimmed `AtlasTexture` Before Custom Shaders (`gl_compatibility` Fix)

In Godot 4 OpenGL 3 (`gl_compatibility`), wrapping a trimmed `AtlasTexture` inside `CanvasTexture` with a custom `canvas_item` `.gdshader` binds the full underlying atlas to `TEXTURE` (`UV` `0..1`), bleeding neighboring cells on screen. Unpack frames into standalone cell `ImageTexture`s at load time:

```gdscript
static func unpack_atlas_frame(tex: Texture2D) -> ImageTexture:
    if not (tex is AtlasTexture):
        if tex is ImageTexture:
            return tex
        return ImageTexture.create_from_image(tex.get_image()) if tex != null else null
    var at := tex as AtlasTexture
    var atlas_img: Image = at.atlas.get_image()
    var cell_size := Vector2i(int(at.get_size().x), int(at.get_size().y))
    var out := Image.create(cell_size.x, cell_size.y, false, Image.FORMAT_RGBA8)
    var src_rect := Rect2i(Vector2i(at.region.position), Vector2i(at.region.size))
    var dst_pos := Vector2i(at.margin.position)
    out.blit_rect(atlas_img, src_rect, dst_pos)
    return ImageTexture.create_from_image(out)
```
