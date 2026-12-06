import time

import flet as ft
import flet_camera as fc


BG = "#090D16"
PANEL = "#121A29"
MUTED = "#8793A8"
ACCENT = "#8B5CF6"
GREEN = "#35D39A"


async def main(page: ft.Page):
    page.title = "YOLO • NCNN Benchmark"
    page.theme_mode = ft.ThemeMode.DARK
    page.bgcolor = BG
    page.padding = 12
    page.spacing = 9
    page.horizontal_alignment = ft.CrossAxisAlignment.STRETCH
    page.scroll = ft.ScrollMode.AUTO

    state = {
        "camera_ready": False,
        "streaming": False,
        "camera_frames": 0,
        "selected_frames": 0,
        "last_ui_update": time.perf_counter(),
        "last_camera_count": 0,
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

    status = ft.Text("Finding camera…", color=MUTED, size=11)
    native_status = ft.Text(
        "NCNN native bridge: not connected yet",
        color="#F5C56B",
        size=11,
    )

    def metric(label):
        value = ft.Text("--", size=18, weight=ft.FontWeight.BOLD)
        card = ft.Container(
            expand=True,
            padding=9,
            bgcolor=PANEL,
            border_radius=9,
            content=ft.Column(
                [ft.Text(label, size=10, color=MUTED), value],
                spacing=3,
            ),
        )
        return card, value

    camera_card, camera_fps = metric("CAMERA FPS")
    camera_ms_card, camera_ms = metric("CAMERA FRAME ms")
    selected_card, selected_fps = metric("SELECTED FPS")
    preprocess_card, preprocess_ms = metric("YOLO PREPROCESS ms")
    yolo_card, yolo_ms = metric("YOLO INFERENCE ms")
    yolo_fps_card, yolo_fps = metric("YOLO INFERENCE FPS")
    postprocess_card, postprocess_ms = metric("YOLO POSTPROCESS ms")
    render_card, render_ms = metric("OVERLAY RENDER ms")
    e2e_ms_card, yolo_e2e_ms = metric("YOLO END-TO-END ms")
    e2e_fps_card, yolo_e2e_fps = metric("YOLO END-TO-END FPS")
    stgcn_ms_card, stgcn_ms = metric("ST-GCN INFERENCE ms")
    stgcn_fps_card, stgcn_fps = metric("ST-GCN INFERENCE FPS")

    backend = ft.Dropdown(
        label="Inference device",
        value="vulkan",
        options=[
            ft.DropdownOption(key="vulkan", text="GPU • Vulkan"),
            ft.DropdownOption(key="cpu", text="CPU • NEON"),
        ],
        dense=True,
        text_size=13,
        expand=True,
    )
    cpu_threads = ft.Dropdown(
        label="CPU threads",
        value="max",
        options=[
            ft.DropdownOption(key="max", text="Maximum available cores"),
            ft.DropdownOption(key="1", text="1 thread"),
            ft.DropdownOption(key="2", text="2 threads"),
            ft.DropdownOption(key="3", text="3 threads"),
            ft.DropdownOption(key="4", text="4 threads"),
        ],
        dense=True,
        text_size=13,
        expand=True,
    )
    precision = ft.Text("FP16 weights / FP16 storage and arithmetic where supported", size=11, color=MUTED)
    frame_skip = ft.Dropdown(
        label="Run inference once every",
        value="1",
        options=[
            ft.DropdownOption(key="1", text="1 frame • no skipping"),
            ft.DropdownOption(key="2", text="2 frames"),
            ft.DropdownOption(key="3", text="3 frames"),
            ft.DropdownOption(key="5", text="5 frames"),
            ft.DropdownOption(key="10", text="10 frames"),
            ft.DropdownOption(key="15", text="15 frames"),
        ],
        dense=True,
        text_size=13,
        expand=True,
    )
    confidence = ft.Slider(min=0.10, max=0.90, divisions=16, value=0.35, label="{value}")
    show_boxes = ft.Switch(label="Boxes", value=True)
    show_confidence = ft.Switch(label="Confidence", value=True)
    show_pose = ft.Switch(label="17-point pose", value=True)
    frames_text = ft.Text("0 selected / 0 camera frames", size=11, color=MUTED)

    async def start_stream(_=None):
        if not state["camera_ready"] or state["streaming"]:
            return
        await preview.start_image_stream()
        state["streaming"] = True
        state["last_ui_update"] = time.perf_counter()
        state["stream_start"] = state["last_ui_update"]
        state["last_camera_count"] = state["camera_frames"]
        status.value = "Camera stream running"
        stream_button.text = "Stop camera"
        stream_button.icon = ft.Icons.STOP
        page.update()

    async def stop_stream(_=None):
        if state["camera_ready"] and state["streaming"]:
            await preview.stop_image_stream()
        state["streaming"] = False
        status.value = "Camera stopped"
        stream_button.text = "Start camera"
        stream_button.icon = ft.Icons.PLAY_ARROW
        page.update()

    async def toggle_stream(_):
        if state["streaming"]:
            await stop_stream()
        else:
            await start_stream()

    def on_stream_image(event: fc.CameraImageEvent):
        state["camera_frames"] += 1
        skip = max(1, int(frame_skip.value or "1"))
        if (state["camera_frames"] - 1) % skip == 0:
            state["selected_frames"] += 1

        now = time.perf_counter()
        elapsed = now - state["last_ui_update"]
        if elapsed >= 1.0:
            count = state["camera_frames"] - state["last_camera_count"]
            camera_fps.value = f"{count / elapsed:.1f}"
            camera_ms.value = f"{1000.0 / (count / elapsed):.2f}" if count else "--"
            selected_fps.value = f"{state['selected_frames'] / max(now - state['stream_start'], 0.001):.1f}" if state.get("stream_start") else "--"
            frames_text.value = (
                f"{state['selected_frames']} selected / {state['camera_frames']} camera frames"
            )
            state["last_camera_count"] = state["camera_frames"]
            state["last_ui_update"] = now
            page.update()

    preview.on_stream_image = on_stream_image

    stream_button = ft.FilledButton(
        "Start camera",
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

    def section(title, controls):
        return ft.Container(
            padding=11,
            bgcolor=PANEL,
            border_radius=10,
            content=ft.Column(
                [ft.Text(title, weight=ft.FontWeight.BOLD, size=13), *controls],
                spacing=7,
            ),
        )

    page.add(
        ft.Row(
            [
                ft.Text("YOLO / ST-GCN", size=19, weight=ft.FontWeight.BOLD),
                ft.Container(expand=True),
                ft.Text("ANDROID", size=10, color=GREEN, weight=ft.FontWeight.BOLD),
            ],
        ),
        ft.Container(
            height=270,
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
        section("Camera performance", [
            ft.Row([camera_card, camera_ms_card, selected_card], spacing=7),
            frames_text,
        ]),
        section("NCNN execution", [
            ft.Row([backend, cpu_threads], spacing=8),
            precision,
            native_status,
        ]),
        section("YOLO26n-Pose • 512 × 512 • FP16", [
            ft.Row([preprocess_card, yolo_card, yolo_fps_card], spacing=7),
            ft.Row([postprocess_card, render_card], spacing=7),
            ft.Row([e2e_ms_card, e2e_fps_card], spacing=7),
            ft.Text("Confidence threshold", size=11, color=MUTED),
            confidence,
            ft.Row([show_boxes, show_confidence, show_pose], wrap=True, spacing=8),
        ]),
        section("ST-GCN++ • inference only", [
            ft.Row([stgcn_ms_card, stgcn_fps_card], spacing=7),
            ft.Text(
                "ST-GCN timing starts only when a complete pose sequence is ready. "
                "Frame collection and sequence assembly are excluded from inference time.",
                size=10,
                color=MUTED,
            ),
        ]),
        section("Frame reduction", [
            frame_skip,
            ft.Text(
                "The selected interval is applied before model inference. Camera preview continues at its own rate.",
                size=10,
                color=MUTED,
            ),
        ]),
    )

    await initialize_camera()


ft.run(main)
