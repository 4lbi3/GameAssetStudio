"""Regression tests for Slice 20 art quality root-cause fixes."""
from __future__ import annotations

from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request

from PIL import Image, ImageDraw
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from scripts import generate_directional_character, generate_world_kit  # noqa: E402
from studio_runtime import modular_character, style_guide  # noqa: E402

STUDIO_URL = os.environ.get("GAME_ASSET_STUDIO_URL", "http://127.0.0.1:8190").rstrip("/")


def _studio_reachable() -> bool:
    try:
        with urllib.request.urlopen(f"{STUDIO_URL}/api/state", timeout=2.5) as resp:
            return resp.status == 200
    except Exception:
        return False


class _FormInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_anim_sel = False
        self.anim_options: list[tuple[str, bool]] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = {k: v for k, v in attrs}
        if amap.get("id"):
            self.ids.add(str(amap["id"]))
        if tag == "select" and amap.get("id") == "dirCharAnimModeSel":
            self.in_anim_sel = True
        elif self.in_anim_sel and tag == "option":
            self.anim_options.append((str(amap.get("value") or ""), "selected" in amap))

    def handle_endtag(self, tag: str) -> None:
        if tag == "select" and self.in_anim_sel:
            self.in_anim_sel = False


def test_cutout_scenery_sanitization_and_anti_diorama_directives() -> None:
    art_dir = (
        "hand-painted 2D action-RPG game art, sunlit desert oasis ruins, "
        "crisp inked silhouettes, warm sandstone and burnished brass with turquoise crystal accents"
    )
    sanitized = style_guide._sanitize_art_direction_for_cutout(art_dir)
    assert "oasis" not in sanitized.lower()
    assert "ruins" not in sanitized.lower()
    assert "desert" not in sanitized.lower()
    assert "hand-painted 2D action-RPG game art" in sanitized
    assert "burnished brass" in sanitized

    proj = {
        "id": "amber_test",
        "name": "Amber Test",
        "perspective": "top_down",
        "palette": ["#1E263D", "#D9A441", "#35C2B4", "#8E4A2F"],
        "style_guide": {
            "enabled": True,
            "art_direction": art_dir,
            "shading_style": "cel_shaded",
            "line_style": "crisp_dark_ink",
            "negative_guardrails": "",
        },
    }

    for cat in ("still", "item", "world_prop"):
        d = style_guide.compile_style_directives(proj, asset_category=cat)
        assert "oasis" not in d["positive_prefix"].lower()
        assert "ruins" not in d["positive_prefix"].lower()
        assert "floating cleanly in empty open air" in d["positive_suffix"].lower()
        assert "diorama" in d["negative_append"].lower()
        assert "stone base" in d["negative_append"].lower()

    # World backdrop keeps full location/scenery art_direction untouched!
    d_bg = style_guide.compile_style_directives(proj, asset_category="world_backdrop")
    assert "sunlit desert oasis ruins" in d_bg["positive_prefix"].lower()

    # World tile enforces strict orthographic flat ground texture & anti-stairs/walls negatives
    d_tile = style_guide.compile_style_directives(proj, asset_category="world_tile")
    assert "90-degree orthographic top-down" in d_tile["positive_suffix"].lower()
    assert "stairs" in d_tile["negative_append"].lower()
    assert "walls" in d_tile["negative_append"].lower()
    assert "buildings" in d_tile["negative_append"].lower()


def test_directional_ui_default_wan_and_no_walk_pingpong() -> None:
    html = (STUDIO_ROOT / "studio_ui" / "index.html").read_text(encoding="utf-8")
    inspector = _FormInspector()
    inspector.feed(html)

    assert "modHeroSpriteSel" in inspector.ids
    assert "modSrcPreview" in inspector.ids
    selected_vals = [val for val, sel in inspector.anim_options if sel]
    assert selected_vals == ["gpu_wan"], f"Expected gpu_wan default selected, got {inspector.anim_options}"

    # Verify pingpong only applies to idle (walk/run play cleanly forward)
    gen_src = (STUDIO_ROOT / "scripts" / "generate_directional_character.py").read_text(encoding="utf-8")
    assert 'pingpong_flag = act == "idle"' in gen_src
    assert '"pingpong": pingpong_flag' in gen_src

    # Verify world kit tiles explicitly ban stairs/walls/ruins in negatives & enforce flat top-down
    wk_src = (STUDIO_ROOT / "scripts" / "generate_world_kit.py").read_text(encoding="utf-8")
    assert "strictly flat 90-degree orthographic top-down" in wk_src
    assert "walls, stairs, steps, pillars" in wk_src


def test_create_modular_character_with_source_sprite_slices_real_art(tmp_path: Path) -> None:
    mod_root = tmp_path / "modular_chars"
    rigs_root = tmp_path / "rigs"
    mod_root.mkdir(parents=True, exist_ok=True)
    rigs_root.mkdir(parents=True, exist_ok=True)

    # Create a distinctive painted hero silhouette (amber/turquoise robes, zero PIL starter palette greens)
    hero_path = tmp_path / "dune_hero.png"
    hero = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(hero)
    d.ellipse((98, 22, 158, 78), fill=(216, 164, 68, 255))       # hooded head
    d.rectangle((88, 76, 168, 166), fill=(182, 122, 46, 255))    # torso tunic
    d.rectangle((54, 72, 92, 168), fill=(48, 188, 178, 255))     # back arm lantern
    d.rectangle((164, 68, 204, 172), fill=(54, 198, 186, 255))   # front arm staff
    d.rectangle((92, 160, 124, 236), fill=(112, 72, 38, 255))    # back leg
    d.rectangle((132, 160, 164, 236), fill=(128, 84, 44, 255))   # front leg
    hero.save(hero_path, "PNG")

    ch = modular_character.create_modular_character(
        mod_root,
        rigs_root,
        name="Real Hero Rig",
        char_id="real_hero_rig",
        rig_id="humanoid_standard",
        cell_size=128,
        source_sprite_path=hero_path,
        render_default_clips=True,
    )
    assert ch["art_source"] == "hero_sprite"
    assert ch["active_loadout"] == "hero_sprite"
    assert ch["source_sprite_file"] == "dune_hero.png"
    assert ch["qa_summary"]["uses_placeholder_geometry"] is False
    assert "placeholder_starter_geometry" not in ch["qa_summary"]["flags"]
    assert ch["qa_summary"]["avg_score"] >= 90

    # Ensure non-sliced decorative starter slots (helmet, armor, weapon, shield) are disabled
    smap = {s["slot"]: s for s in ch["slots"]}
    for off_slot in ("helmet", "armor", "weapon", "shield"):
        assert smap[off_slot]["equipped"] == "none"
    for active_slot in ("head", "torso", "front_leg", "back_leg"):
        assert smap[active_slot]["equipped"] == "hero_sprite"

    # Switching back to placeholder starter loadout should trigger placeholder QA warning & cap score
    modular_character.update_modular_character(mod_root, char_id="real_hero_rig", loadout="paladin")
    ch_pl = modular_character.render_modular_clips(
        mod_root, rigs_root, "real_hero_rig", actions=["idle", "walk"], transitions=[], directions=["e"]
    )
    assert ch_pl["qa_summary"]["uses_placeholder_geometry"] is True
    assert "placeholder_starter_geometry" in ch_pl["qa_summary"]["flags"]
    assert ch_pl["qa_summary"]["avg_score"] <= 65


@pytest.mark.skipif(not _studio_reachable(), reason=f"Dashboard not reachable at {STUDIO_URL}")
def test_slice20_live_api_modular_from_source_sprite_and_html_defaults() -> None:
    with urllib.request.urlopen(f"{STUDIO_URL}/", timeout=4) as resp:
        html = resp.read().decode("utf-8")
    assert "modHeroSpriteSel" in html
    assert '<option value="gpu_wan" selected>' in html

    # Create a tiny temporary still job on disk and create a modular character from it via HTTP
    jobs_root = STUDIO_ROOT / "output" / "studio_jobs"
    mod_root = STUDIO_ROOT / "output" / "modular_characters"
    temp_jid = "20990101_000999_slice20_tmp_hero"
    temp_cid = "slice20_tmp_api_rig"
    jdir = jobs_root / temp_jid
    cdir = mod_root / temp_cid
    if cdir.exists():
        shutil.rmtree(cdir, ignore_errors=True)
    if jdir.exists():
        shutil.rmtree(jdir, ignore_errors=True)
    try:
        jdir.mkdir(parents=True, exist_ok=True)
        hero = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        ImageDraw.Draw(hero).rounded_rectangle((36, 16, 92, 118), radius=12, fill=(214, 152, 54, 255))
        hero.save(jdir / "tmp_hero_rgba.png", "PNG")

        req = urllib.request.Request(
            f"{STUDIO_URL}/api/modular_characters",
            data=json.dumps({
                "name": "Slice20 API Test",
                "charId": temp_cid,
                "rigId": "humanoid_standard",
                "cellSize": 128,
                "sourceJobId": temp_jid,
                "sourceFile": "tmp_hero_rgba.png",
                "renderDefaultClips": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
        mc = payload["modular_character"]
        assert mc["art_source"] == "hero_sprite"
        assert mc["qa_summary"]["uses_placeholder_geometry"] is False
        assert mc["qa_summary"]["avg_score"] >= 90
    finally:
        if cdir.exists():
            shutil.rmtree(cdir, ignore_errors=True)
        if jdir.exists():
            shutil.rmtree(jdir, ignore_errors=True)
