import time

import flet as ft
import flet_camera as fc


BG = "#090D16"
PANEL = "#121A29"
MUTED = "#8793A8"
ACCENT = "#8B5CF6"
GREEN = "#35D39A"


async def main(page: ft.Page):
    page.title = "YOLO • Action Stream"
    page.theme_mode = ft.ThemeMode.DARK
    page.bgcolor = BG
    page.padding = 12
    page.spacing = 10
    page.horizontal_alignment = ft.CrossAxisAlignment.STRETCH

    state = {
        "camera_ready": False,
        "streaming": False,
        "raw_frames": 0,
        "selected_frames": 0,
        "last_ui_update": time.perf_counter(),
        "last_fps_frames": 0,
    }

    preview = fc.Camera(
        expand=True,
        preview_enabled=True,
        content=ft.Container(
            alignment=ft.Alignment.CENTER,
            content=ft.Column(
                [
                    ft.Icon(ft.Icons.CENTER_FOCUS_STRONG, size=38, color="#FFFFFF66"),
                    ft.Text("Camera preview", color="#FFFFFF99", size=12),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                alignment=ft.MainAxisAlignment.CENTER,
                spacing=6,
            ),
        ),
    )

    status = ft.Text("Finding camera…", color=MUTED, size=12)
    camera_fps = ft.Text("--", size=19, weight=ft.FontWeight.BOLD)
    yolo_fps = ft.Text("--", size=19, weight=ft.FontWeight.BOLD)
    yolo_ms = ft.Text("--", size=19, weight=ft.FontWeight.BOLD)
    gcn_fps = ft.Text("--", size=19, weight=ft.FontWeight.BOLD)
    gcn_ms = ft.Text("--", size=19, weight=ft.FontWeight.BOLD)
    total_fps = ft.Text("--", size=19, weight=ft.FontWeight.BOLD)
    frames_text = ft.Text("0 selected / 0 camera frames", size=12, color=MUTED)
    engine_text = ft.Text("NCNN Vulkan / NEON: native engine pending", size=12, color="#F5C56B")

    frame_skip = ft.Dropdown(
        label="Process one frame every",
        value="2",
        options=[
            ft.DropdownOption(key="1", text="1 frame • no skipping"),
            ft.DropdownOption(key="2", text="2 frames"),
            ft.DropdownOption(key="3", text="3 frames"),
            ft.DropdownOption(key="5", text="5 frames"),
            ft.DropdownOption(key="10", text="10 frames"),
        ],
        dense=True,
        text_size=13,
        expand=True,
    )
    confidence = ft.Slider(min=0.10, max=0.90, divisions=16, value=0.35, label="{value}")
    show_boxes = ft.Switch(label="YOLO boxes", value=True)
    show_confidence = ft.Switch(label="Confidence", value=True)
    show_pose = ft.Switch(label="Pose", value=True)

    def metric(label, value):
        return ft.Container(
            expand=True,
            padding=10,
            bgcolor=PANEL,
            border_radius=10,
            content=ft.Column(
                [ft.Text(label, size=11, color=MUTED), value],
                spacing=3,
            ),
        )

    metrics = ft.Column(
        [
            ft.Row(
                [
                    metric("CAMERA FPS", camera_fps),
                    metric("YOLO FPS", yolo_fps),
                    metric("YOLO ms", yolo_ms),
                ],
                spacing=8,
            ),
            ft.Row(
                [
                    metric("ST-GCN FPS", gcn_fps),
                    metric("ST-GCN ms", gcn_ms),
                    metric("END-TO-END FPS", total_fps),
                ],
                spacing=8,
            ),
        ],
        spacing=8,
    )

    async def start_stream(_=None):
        if not state["camera_ready"] or state["streaming"]:
            return
        await preview.start_image_stream()
        state["streaming"] = True
        state["last_ui_update"] = time.perf_counter()
        state["last_fps_frames"] = state["raw_frames"]
        status.value = "Live camera stream running"
        stream_button.text = "Stop stream"
        stream_button.icon = ft.Icons.STOP
        page.update()

    async def stop_stream(_=None):
        if state["camera_ready"] and state["streaming"]:
            await preview.stop_image_stream()
        state["streaming"] = False
        status.value = "Stream stopped"
        stream_button.text = "Start stream"
        stream_button.icon = ft.Icons.PLAY_ARROW
        page.update()

    async def toggle_stream(_):
        if state["streaming"]:
            await stop_stream()
        else:
            await start_stream()

    def on_stream_image(event: fc.CameraImageEvent):
        state["raw_frames"] += 1
        skip = max(1, int(frame_skip.value or "1"))
        if (state["raw_frames"] - 1) % skip == 0:
            state["selected_frames"] += 1

        now = time.perf_counter()
        elapsed = now - state["last_ui_update"]
        if elapsed >= 1.0:
            delta = state["raw_frames"] - state["last_fps_frames"]
            camera_fps.value = f"{delta / elapsed:.1f}"
            frames_text.value = (
                f"{state['selected_frames']} selected / {state['raw_frames']} camera frames"
            )
            state["last_fps_frames"] = state["raw_frames"]
            state["last_ui_update"] = now
            page.update()

    preview.on_stream_image = on_stream_image

    stream_button = ft.FilledButton(
        "Start stream",
        icon=ft.Icons.PLAY_ARROW,
        on_click=toggle_stream,
        style=ft.ButtonStyle(
            bgcolor=ACCENT,
            color=ft.Colors.WHITE,
            shape=ft.RoundedRectangleBorder(radius=10),
        ),
    )

    async def initialize_camera():
        try:
            cameras = await preview.get_available_cameras()
            if not cameras:
                status.value = "No camera found"
                page.update()
                return

            selected = next(
                (
                    camera for camera in cameras
                    if getattr(camera.lens_direction, "value", "") == "back"
                ),
                cameras[0],
            )
            await preview.initialize(
                description=selected,
                resolution_preset=fc.ResolutionPreset.MEDIUM,
                enable_audio=False,
                fps=30,
                image_format_group=fc.ImageFormatGroup.JPEG,
            )
            state["camera_ready"] = True
            status.value = f"Ready • {selected.name}"
            await start_stream()
        except Exception as exc:
            status.value = f"Camera error: {exc}"
            page.update()

    page.add(
        ft.Row(
            [
                ft.Text("YOLO / ST-GCN", size=20, weight=ft.FontWeight.BOLD),
                ft.Container(expand=True),
                ft.Container(
                    padding=ft.padding.symmetric(horizontal=9, vertical=5),
                    bgcolor="#1C2B25",
                    border_radius=20,
                    content=ft.Text("ANDROID", size=10, color=GREEN, weight=ft.FontWeight.BOLD),
                ),
            ],
        ),
        ft.Container(
            height=300,
            bgcolor="#05070B",
            border=ft.border.all(1, "#283247"),
            border_radius=12,
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
            content=preview,
        ),
        ft.Row(
            [stream_button, status],
            alignment=ft.MainAxisAlignment.START,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        metrics,
        ft.Container(
            padding=12,
            bgcolor=PANEL,
            border_radius=10,
            content=ft.Column(
                [
                    ft.Text("Frame reduction", weight=ft.FontWeight.BOLD, size=14),
                    frame_skip,
                    frames_text,
                    ft.Divider(color="#283247", height=8),
                    ft.Text("YOLO26n-Pose • Nano", weight=ft.FontWeight.BOLD, size=14),
                    ft.Text("Confidence threshold", size=12, color=MUTED),
                    confidence,
                    ft.Row([show_boxes, show_confidence], wrap=True, spacing=16),
                    show_pose,
                    ft.Divider(color="#283247", height=8),
                    engine_text,
                    ft.Text(
                        "Overlay target: detection boxes • confidence • 17 COCO keypoints",
                        size=11,
                        color=MUTED,
                    ),
                ],
                spacing=7,
            ),
        ),
    )

    await initialize_camera()


ft.run(main)
