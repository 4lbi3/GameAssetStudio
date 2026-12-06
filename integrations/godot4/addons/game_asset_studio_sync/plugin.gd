@tool
extends EditorPlugin

const SYNC_DOCK_SCRIPT := preload("res://addons/game_asset_studio_sync/studio_sync_dock.gd")

var _dock: Control = null


func _enter_tree() -> void:
	_dock = SYNC_DOCK_SCRIPT.new()
	_dock.name = "AssetStudio"
	if _dock.has_method("setup"):
		_dock.call("setup", get_editor_interface())
	add_control_to_dock(DOCK_SLOT_RIGHT_UL, _dock)


func _exit_tree() -> void:
	if _dock != null:
		remove_control_from_docks(_dock)
		_dock.queue_free()
		_dock = null
