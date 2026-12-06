"""Unit tests for studio_runtime.projects persistent workspace storage."""
from __future__ import annotations

from pathlib import Path
import pytest

from studio_runtime import projects


def test_create_get_list_update_delete_project(tmp_path: Path) -> None:
    root = tmp_path / "projects"

    p1 = projects.create_project(
        root,
        name="Creature Fusion RPG",
        description="Dark fantasy creature sprites",
        default_profile="hd2d_monster_sprite.json",
        target_engine="godot4",
        perspective="2d_side",
        default_resolution=384,
        palette=["#2e4057", "#e07a5f", "#2e4057"],
        tags=["rpg", "creatures", "rpg"],
    )
    assert p1["id"] == "creature_fusion_rpg"
    assert p1["palette"] == ["#2E4057", "#E07A5F"]
    assert p1["tags"] == ["rpg", "creatures"]
    assert p1["default_resolution"] == 384
    assert (root / "creature_fusion_rpg" / "project.json").is_file()

    # Auto-slug collision creates _2 without overwriting
    p2 = projects.create_project(root, name="Creature Fusion RPG")
    assert p2["id"] == "creature_fusion_rpg_2"

    # Explicit duplicate ID fails
    with pytest.raises(FileExistsError):
        projects.create_project(root, name="Dup", project_id="creature_fusion_rpg")

    loaded = projects.get_project(root, "creature_fusion_rpg")
    assert loaded is not None and loaded["name"] == "Creature Fusion RPG"

    listed = projects.list_projects(root)
    assert len(listed) == 2

    updated = projects.update_project(
        root,
        "creature_fusion_rpg",
        target_engine="unity",
        perspective="isometric",
        default_resolution=512,
        palette="#112233, #AABBCC",
        notes="Prefer high-contrast silhouettes.",
    )
    assert updated["target_engine"] == "unity"
    assert updated["perspective"] == "isometric"
    assert updated["default_resolution"] == 512
    assert updated["palette"] == ["#112233", "#AABBCC"]
    assert updated["notes"] == "Prefer high-contrast silhouettes."

    # Non-destructive delete removes project directory only
    fake_job_file = tmp_path / "studio_jobs" / "j1" / "sprite.png"
    fake_job_file.parent.mkdir(parents=True, exist_ok=True)
    fake_job_file.write_bytes(b"png")
    projects.attach_job_to_project(root, "creature_fusion_rpg", "j1")

    assert projects.delete_project(root, "creature_fusion_rpg") is True
    assert projects.get_project(root, "creature_fusion_rpg") is None
    assert projects.delete_project(root, "creature_fusion_rpg") is False
    assert fake_job_file.is_file()


def test_project_links_and_references_idempotency(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    projects.create_project(root, name="Link Test", project_id="link_test")

    p = projects.attach_job_to_project(root, "link_test", "job_alpha")
    p = projects.attach_job_to_project(root, "link_test", "job_alpha")
    p = projects.attach_job_to_project(root, "link_test", "job_beta")
    assert p["linked_jobs"] == ["job_alpha", "job_beta"]
    assert p["job_count"] == 2

    p = projects.detach_job_from_project(root, "link_test", "job_alpha")
    assert p["linked_jobs"] == ["job_beta"]

    p = projects.attach_character_to_project(root, "link_test", "iron_boar_v2")
    p = projects.attach_character_to_project(root, "link_test", "iron_boar_v2")
    assert p["linked_characters"] == ["iron_boar_v2"]

    p = projects.add_project_reference(
        root, "link_test", job_id="job_beta", filename="hero.png", label="Hero Pose"
    )
    p = projects.add_project_reference(
        root, "link_test", job_id="job_beta", filename="hero.png", label="Hero Updated"
    )
    assert len(p["references"]) == 1
    assert p["references"][0]["label"] == "Hero Updated"

    p = projects.remove_project_reference(
        root, "link_test", job_id="job_beta", filename="hero.png"
    )
    assert p["references"] == []


def test_project_validation_and_traversal_guards(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    projects.create_project(root, name="Safe", project_id="safe_proj")

    for bad_id in ("", ".", "..", "../escape", "a/b", "a\\b", "bad id"):
        with pytest.raises(ValueError):
            projects.create_project(root, name="X", project_id=bad_id)
        with pytest.raises(ValueError):
            projects.get_project(root, bad_id)
        with pytest.raises(ValueError):
            projects.delete_project(root, bad_id)

    with pytest.raises(ValueError):
        projects.create_project(root, name="   ")
    with pytest.raises(ValueError):
        projects.create_project(root, name="Bad Eng", target_engine="unreal5")
    with pytest.raises(ValueError):
        projects.create_project(root, name="Bad Persp", perspective="first_person")
    with pytest.raises(ValueError):
        projects.create_project(root, name="Bad Res Low", default_resolution=32)
    with pytest.raises(ValueError):
        projects.create_project(root, name="Bad Res High", default_resolution=2048)
    with pytest.raises(ValueError):
        projects.create_project(root, name="Bad Res Bool", default_resolution=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        projects.create_project(root, name="Bad Palette", palette=["not-hex"])
