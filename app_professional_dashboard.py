from pathlib import Path
import tempfile
import shutil
import csv
from collections import deque

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI Traffic Monitoring System",
    page_icon="🚦",
    layout="wide"
)

# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "outputs/videos/traffic_density.mp4"
REPORT_PATH = BASE_DIR / "outputs/videos/traffic_density_report.csv"

STATS_DIR = BASE_DIR / "outputs/statistics"

SUMMARY_PATH = STATS_DIR / "traffic_summary.csv"

DENSITY_CHART = STATS_DIR / "traffic_density_distribution.png"
COUNT_CHART = STATS_DIR / "vehicle_count_over_time.png"
PERCENTAGE_CHART = STATS_DIR / "traffic_density_percentage.png"


# --------------------------------------------------
# Page heading
# --------------------------------------------------

st.title("🚦 AI-Based Intelligent Traffic Monitoring System")

st.markdown(
    """
    This dashboard presents traffic analysis results generated
    using YOLO-based vehicle detection and computer vision.
    """
)

st.divider()

# --------------------------------------------------
# Upload and analyze a new traffic video
# --------------------------------------------------

st.subheader("Upload a Traffic Video")
st.info(
    "Upload a traffic video and click 'Analyze Uploaded Video'. "
    "Your analysis results will appear here after processing."
)

uploaded_video = st.file_uploader(
    "Choose a traffic video",
    type=["mp4", "avi", "mov"]
)

# Detect when a new video is uploaded
if uploaded_video is not None:

    current_video_name = uploaded_video.name
    current_video_bytes = uploaded_video.getvalue()

    import hashlib

    current_video_hash = hashlib.md5(
        current_video_bytes
    ).hexdigest()

    previous_video_hash = st.session_state.get(
        "current_video_hash"
    )

    if previous_video_hash != current_video_hash:

        # Clear results belonging to the previous video
        keys_to_clear = [
            "uploaded_analysis_video",
            "uploaded_analysis_report",
            "uploaded_analysis_frames",
            "uploaded_analysis_detections",
            "uploaded_analysis_unique_vehicles",
            "uploaded_analysis_line_crossings",
            "uploaded_analysis_crossings_by_class",
            "uploaded_analysis_crossings_by_direction",
            "uploaded_analysis_crossing_events_report",
            "uploaded_analysis_line_orientation",
            "uploaded_analysis_line_position_percent",
            "uploaded_analysis_low",
            "uploaded_analysis_medium",
            "uploaded_analysis_high",
            "uploaded_analysis_speed_report",
            "uploaded_analysis_speed_line_1_percent",
            "uploaded_analysis_speed_line_2_percent",
            "uploaded_analysis_speed_distance_m",
            "uploaded_analysis_plate_report",
            "uploaded_analysis_plate_count",
            "uploaded_analysis_red_light_enabled",
            "uploaded_analysis_red_light_report",
            "uploaded_analysis_red_light_count",
            "uploaded_analysis_red_light_frames",
        ]

        for key in keys_to_clear:
            st.session_state.pop(key, None)

        st.session_state["current_video_hash"] = (
            current_video_hash
        )

        st.session_state["current_video_name"] = (
            current_video_name
        )

if uploaded_video is not None:

    st.video(uploaded_video.getvalue())

    st.subheader("Adjustable Vehicle Counting Line")
    line_orientation = st.radio(
        "Counting line orientation",
        ["Horizontal", "Vertical"],
        horizontal=True,
        help="Choose a horizontal line across the road or a vertical line."
    )
    line_position_percent = st.slider(
        "Counting line position (%)",
        min_value=10,
        max_value=90,
        value=50,
        step=5,
        help="Move the line across the frame. The line will be drawn on the analyzed video."
    )
    st.caption(
        "A vehicle is counted once when its tracked center crosses the selected line. "
        "Choose a line position where vehicles can cross clearly."
    )

    st.subheader("Traffic Congestion Settings")
    congestion_col1, congestion_col2 = st.columns(2)
    with congestion_col1:
        low_traffic_max = st.slider(
            "Maximum vehicles for LOW traffic",
            min_value=1, max_value=20, value=5, step=1,
            help="Frames with this many visible vehicles or fewer are classified as LOW."
        )
    with congestion_col2:
        medium_traffic_max = st.slider(
            "Maximum vehicles for MEDIUM traffic",
            min_value=low_traffic_max + 1, max_value=max(21, low_traffic_max + 1),
            value=max(15, low_traffic_max + 1), step=1,
            help="Frames above the LOW threshold and up to this value are MEDIUM; higher counts are HIGH."
        )

    st.subheader("Vehicle Speed Estimation Calibration")
    speed_ui_col1, speed_ui_col2, speed_ui_col3 = st.columns(3)
    with speed_ui_col1:
        speed_line_1_percent = st.slider(
            "Speed reference line 1 (%)", min_value=5, max_value=90,
            value=30, step=5,
            help="Position of the first speed reference line along the selected horizontal/vertical axis."
        )
    with speed_ui_col2:
        speed_line_2_percent = st.slider(
            "Speed reference line 2 (%)", min_value=10, max_value=95,
            value=70, step=5,
            help="Position of the second speed reference line. Keep it separate from line 1."
        )
    with speed_ui_col3:
        known_distance_m = st.number_input(
            "Real distance between reference lines (metres)",
            min_value=0.1, max_value=500.0, value=10.0, step=0.5,
            help="Measure this distance in the real scene, along the direction vehicles travel."
        )
    if speed_line_1_percent == speed_line_2_percent:
        st.warning("Choose two different speed reference-line positions before analyzing.")
    st.caption(
        "Speed is estimated from the time a tracked vehicle takes to travel between two reference lines. "
        "Measure the real distance accurately and use a fixed camera for best results."
    )

    st.subheader("Vehicle Number Plate Recognition")
    plate_model_path = BASE_DIR / "license_plate_detector.pt"
    enable_plate_recognition = st.checkbox(
        "Enable number plate detection and OCR",
        value=plate_model_path.exists(),
        help="Requires license_plate_detector.pt in the project folder and EasyOCR installed."
    )
    if enable_plate_recognition and not plate_model_path.exists():
        st.warning(
            "The license-plate detection model is missing. Place a compatible trained plate detector named "
            "license_plate_detector.pt in the project folder, or uncheck this option to run the other features."
        )
    elif enable_plate_recognition:
        st.caption(
            "Plate detection and OCR can take extra time. Results depend on plate size, sharpness, lighting, "
            "camera angle, and the model's training data."
        )

    st.subheader("Red-Light Violation Detection")
    enable_red_light = st.checkbox(
        "Enable automatic red-light violation detection",
        value=False,
        help="Automatically detects traffic lights using YOLO and estimates the active color from each detected signal."
    )
    if enable_red_light:
        st.caption(
            "Traffic lights are located automatically. The red-light stop line is separate from counting and speed lines. "
            "Signal state is smoothed over several frames and matched to the nearest signal by image-space position. "
            "Because this is an approximation, review all potential violations manually."
        )
        stop_line_orientation = st.radio(
            "Red-light stop-line orientation", ["Horizontal", "Vertical"],
            horizontal=True, key="red_stop_line_orientation",
            help="Set this line at the actual road stop line. It does not change counting or speed lines."
        )
        stop_line_position_percent = st.slider(
            "Red-light stop-line position (%)", min_value=10, max_value=90,
            value=75, step=1, key="red_stop_line_position",
            help="Place the line where vehicles cross the intersection stop line."
        )

    if st.button(
        "Analyze Uploaded Video",
        disabled=(speed_line_1_percent == speed_line_2_percent or (enable_plate_recognition and not plate_model_path.exists()))
    ):

        progress = st.progress(0)
        status = st.empty()

        temp_input = None
        temp_output = None
        cap = None
        writer = None

        try:
            # Save uploaded video temporarily
            with tempfile.NamedTemporaryFile(
                suffix=Path(uploaded_video.name).suffix,
                delete=False
            ) as temp_file:
                temp_file.write(uploaded_video.getvalue())
                temp_input = Path(temp_file.name)

            status.text("Loading YOLO model...")

            model = YOLO("yolo26n.pt")

            cap = cv2.VideoCapture(str(temp_input))

            if not cap.isOpened():
                raise RuntimeError("Could not open the uploaded video.")

            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if fps <= 0 or width <= 0 or height <= 0:
                raise RuntimeError("The uploaded video has invalid properties.")

            if total_frames <= 0:
                raise RuntimeError("Could not determine the video length.")

            output_dir = Path("outputs/uploads")
            output_dir.mkdir(parents=True, exist_ok=True)

            temp_output = output_dir / "uploaded_video_analyzed.mp4"

            writer = cv2.VideoWriter(
                str(temp_output),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError("Could not create the analyzed video.")

            vehicle_classes = [2, 3, 5, 7]

            frame_number = 0
            total_detections = 0
            high_density_frames = 0
            medium_density_frames = 0
            low_density_frames = 0
            report_rows = []
            unique_track_ids = set()
            track_class_names = {}

            # State used for virtual-line crossing detection.
            previous_centers = {}
            counted_track_ids = set()
            total_line_crossings = 0
            crossing_counts_by_class = {}
            crossing_counts_by_direction = {}
            crossing_event_rows = []
            line_x = int(width * line_position_percent / 100) if line_orientation == "Vertical" else None
            line_y = int(height * line_position_percent / 100) if line_orientation == "Horizontal" else None

            # Speed calibration: estimate speed between two user-positioned reference lines.
            speed_line_1 = int((height if line_orientation == "Horizontal" else width) * speed_line_1_percent / 100)
            speed_line_2 = int((height if line_orientation == "Horizontal" else width) * speed_line_2_percent / 100)
            speed_line_times_by_id = {}
            speed_completed_ids = set()
            latest_speed_by_id = {}
            speed_event_rows = []

            # Automatic red-light detection: COCO class 9 is traffic light.
            red_light_violation_ids = set()
            red_light_event_rows = []
            red_light_frames = 0
            red_light_last_state = "UNKNOWN"
            signal_detections_this_frame = []
            # Each approximate signal location has a short history to suppress one-frame flicker.
            signal_state_history = {}
            signal_state_last = {}
            signal_red_onset_time = {}
            stop_line_x = int(width * stop_line_position_percent / 100) if enable_red_light and stop_line_orientation == "Vertical" else None
            stop_line_y = int(height * stop_line_position_percent / 100) if enable_red_light and stop_line_orientation == "Horizontal" else None

            # Optional license-plate detector + OCR engine.
            plate_model = None
            plate_reader = None
            plate_rows = []
            seen_plate_records = set()
            if enable_plate_recognition:
                status.text("Loading number-plate detection and OCR models...")
                import easyocr
                plate_model = YOLO(str(plate_model_path))
                plate_reader = easyocr.Reader(["en"], gpu=False, verbose=False)

            status.text("Analyzing video...")

            while True:
                success, frame = cap.read()

                if not success:
                    break

                frame_number += 1

                # Track vehicles across frames with ByteTrack.
                # persist=True keeps tracker state between frame calls.
                result = model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=vehicle_classes,
                    conf=0.35,
                    verbose=False
                )[0]

                vehicle_count = (
                    len(result.boxes)
                    if result.boxes is not None
                    else 0
                )

                total_detections += vehicle_count

                if vehicle_count <= low_traffic_max:
                    density = "LOW"
                    low_density_frames += 1
                elif vehicle_count <= medium_traffic_max:
                    density = "MEDIUM"
                    medium_density_frames += 1
                else:
                    density = "HIGH"
                    high_density_frames += 1

                annotated = result.plot()

                # Detect traffic lights, smooth state over multiple frames, and keep per-signal red-onset times.
                signal_is_red = False
                signal_detections_this_frame = []
                current_time_seconds = frame_number / fps
                if enable_red_light:
                    try:
                        signal_result = model.predict(
                            source=frame, classes=[9], conf=0.15, imgsz=960, verbose=False
                        )[0]
                        if signal_result.boxes is not None:
                            for signal_box in signal_result.boxes:
                                sx1, sy1, sx2, sy2 = [int(v) for v in signal_box.xyxy[0].tolist()]
                                sx1, sy1 = max(0, sx1), max(0, sy1)
                                sx2, sy2 = min(width, sx2), min(height, sy2)
                                signal_roi = frame[sy1:sy2, sx1:sx2]
                                if signal_roi.size == 0:
                                    continue
                                signal_hsv = cv2.cvtColor(signal_roi, cv2.COLOR_BGR2HSV)
                                # Reject traffic-sign false positives by requiring a compact, bright,
                                # saturated signal-lamp colour inside the detected box. COCO YOLO
                                # sometimes labels arrow/road signs as class 9 (traffic light).
                                red_low = cv2.inRange(signal_hsv, (0, 100, 100), (12, 255, 255))
                                red_high = cv2.inRange(signal_hsv, (165, 100, 100), (180, 255, 255))
                                red_mask = cv2.bitwise_or(red_low, red_high)
                                yellow_mask = cv2.inRange(signal_hsv, (15, 90, 110), (40, 255, 255))
                                green_mask = cv2.inRange(signal_hsv, (35, 80, 90), (105, 255, 255))
                                lamp_mask = cv2.bitwise_or(red_mask, yellow_mask)
                                lamp_mask = cv2.bitwise_or(lamp_mask, green_mask)
                                # A real signal normally has at least one small, compact, bright
                                # coloured lamp. Plain directional signs generally do not.
                                lamp_pixels = cv2.countNonZero(lamp_mask)
                                lamp_area = max(1, lamp_mask.size)
                                n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                                    (lamp_mask > 0).astype('uint8'), connectivity=8
                                )
                                largest_lamp_blob = max(
                                    (int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_labels)),
                                    default=0,
                                )
                                min_lamp_pixels = max(5, int(lamp_area * 0.002))
                                if lamp_pixels < min_lamp_pixels or largest_lamp_blob < 4:
                                    # Do not label non-luminous signs as NOT RED traffic lights.
                                    continue
                                red_ratio = cv2.countNonZero(red_mask) / lamp_area
                                raw_red = red_ratio >= 0.008
                                signal_cx = (sx1 + sx2) / 2.0
                                signal_cy = (sy1 + sy2) / 2.0
                                # Coarse spatial key stabilizes boxes that move a few pixels frame to frame.
                                signal_key = (
                                    int(signal_cx / max(40, width * 0.045)),
                                    int(signal_cy / max(40, height * 0.07)),
                                )
                                history = signal_state_history.setdefault(signal_key, deque(maxlen=5))
                                history.append(bool(raw_red))
                                stable_red = len(history) >= 3 and sum(history) >= 3
                                was_red = signal_state_last.get(signal_key, False)
                                if stable_red and not was_red:
                                    signal_red_onset_time[signal_key] = current_time_seconds
                                signal_state_last[signal_key] = stable_red
                                if stable_red:
                                    signal_is_red = True
                                signal_detections_this_frame.append({
                                    "box": (sx1, sy1, sx2, sy2),
                                    "center_x": signal_cx,
                                    "center_y": signal_cy,
                                    "red": stable_red,
                                    "key": signal_key,
                                    "red_onset": signal_red_onset_time.get(signal_key, current_time_seconds if stable_red else None),
                                })
                                signal_color = (0, 0, 255) if stable_red else (0, 220, 255)
                                cv2.rectangle(annotated, (sx1, sy1), (sx2, sy2), signal_color, 2)
                                cv2.putText(
                                    annotated, f"TRAFFIC LIGHT: {'RED' if stable_red else 'NOT RED'}",
                                    (sx1, max(20, sy1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                                    signal_color, 2, cv2.LINE_AA
                                )
                    except Exception:
                        # Signal inference errors should not stop the other traffic features.
                        signal_detections_this_frame = []
                    red_light_last_state = "RED" if signal_is_red else ("NOT RED" if signal_detections_this_frame else "SIGNAL NOT DETECTED")
                    if signal_is_red:
                        red_light_frames += 1
                    state_color = (0, 0, 255) if signal_is_red else (255, 255, 0)
                    cv2.putText(
                        annotated, f"SIGNAL: {red_light_last_state}",
                        (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        state_color, 2, cv2.LINE_AA
                    )
                    # Draw an independent red-light stop line; counting/speed lines remain separate.
                    stop_line_color = (0, 0, 255)
                    if stop_line_orientation == "Horizontal":
                        cv2.line(annotated, (0, stop_line_y), (width - 1, stop_line_y), stop_line_color, 3)
                        cv2.putText(annotated, "RED-LIGHT STOP LINE", (10, max(25, stop_line_y - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, stop_line_color, 2, cv2.LINE_AA)
                    else:
                        cv2.line(annotated, (stop_line_x, 0), (stop_line_x, height - 1), stop_line_color, 3)
                        cv2.putText(annotated, "RED-LIGHT STOP LINE", (min(width - 250, max(5, stop_line_x + 5)), 105),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, stop_line_color, 2, cv2.LINE_AA)

                # Draw the user-configured virtual counting line.
                if line_orientation == "Horizontal":
                    cv2.line(annotated, (0, line_y), (width - 1, line_y), (0, 165, 255), 3)
                    cv2.putText(
                        annotated, "COUNTING LINE",
                        (10, max(25, line_y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2,
                        cv2.LINE_AA
                    )
                else:
                    cv2.line(annotated, (line_x, 0), (line_x, height - 1), (0, 165, 255), 3)
                    cv2.putText(
                        annotated, "COUNTING LINE",
                        (min(width - 180, max(5, line_x + 8)), 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2,
                        cv2.LINE_AA
                    )

                # Draw the two speed calibration reference lines.
                speed_line_color = (255, 0, 255)
                if line_orientation == "Horizontal":
                    cv2.line(annotated, (0, speed_line_1), (width - 1, speed_line_1), speed_line_color, 2)
                    cv2.line(annotated, (0, speed_line_2), (width - 1, speed_line_2), speed_line_color, 2)
                    cv2.putText(annotated, "SPEED LINE 1", (10, max(20, speed_line_1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, speed_line_color, 2, cv2.LINE_AA)
                    cv2.putText(annotated, "SPEED LINE 2", (10, max(20, speed_line_2 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, speed_line_color, 2, cv2.LINE_AA)
                else:
                    cv2.line(annotated, (speed_line_1, 0), (speed_line_1, height - 1), speed_line_color, 2)
                    cv2.line(annotated, (speed_line_2, 0), (speed_line_2, height - 1), speed_line_color, 2)
                    cv2.putText(annotated, "SPEED LINE 1", (min(width - 170, max(5, speed_line_1 + 5)), 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, speed_line_color, 2, cv2.LINE_AA)
                    cv2.putText(annotated, "SPEED LINE 2", (min(width - 170, max(5, speed_line_2 + 5)), 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, speed_line_color, 2, cv2.LINE_AA)

                # Collect tracking IDs and add an explicit ID label to each box.
                frame_track_ids = []
                crossing_ids_this_frame = []
                boxes = result.boxes
                if boxes is not None and boxes.id is not None:
                    ids = boxes.id.int().cpu().tolist()
                    classes = boxes.cls.int().cpu().tolist()
                    coordinates = boxes.xyxy.int().cpu().tolist()

                    for track_id, class_id, xyxy in zip(ids, classes, coordinates):
                        unique_track_ids.add(track_id)
                        class_name = model.names.get(class_id, str(class_id))
                        track_class_names[track_id] = class_name
                        frame_track_ids.append(track_id)

                        x1, y1, x2, y2 = xyxy
                        if enable_red_light and track_id in red_light_violation_ids:
                            cv2.putText(
                                annotated, "RED-LIGHT VIOLATION", (max(5, x1), max(25, y1 - 30)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA
                            )
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)
                        axis_position = center_y if line_orientation == "Horizontal" else center_x
                        previous_axis_position = None
                        if track_id in previous_centers:
                            previous_axis_position = previous_centers[track_id][1 if line_orientation == "Horizontal" else 0]
                        current_time_seconds = frame_number / fps

                        # Estimate speed from interpolated crossing times for both reference lines.
                        # This handles either travel direction and even a fast vehicle crossing
                        # both lines between two consecutive frames.
                        if (
                            previous_axis_position is not None
                            and track_id not in speed_completed_ids
                            and axis_position != previous_axis_position
                        ):
                            previous_time_seconds = (frame_number - 1) / fps
                            segment_min = min(previous_axis_position, axis_position)
                            segment_max = max(previous_axis_position, axis_position)
                            crossed_lines = []
                            for line_number, reference_position in ((1, speed_line_1), (2, speed_line_2)):
                                if segment_min <= reference_position <= segment_max:
                                    fraction = (reference_position - previous_axis_position) / (axis_position - previous_axis_position)
                                    crossing_time = previous_time_seconds + fraction * (current_time_seconds - previous_time_seconds)
                                    crossed_lines.append((line_number, crossing_time))

                            for line_number, crossing_time in crossed_lines:
                                line_times = speed_line_times_by_id.setdefault(track_id, {})
                                if line_number not in line_times:
                                    line_times[line_number] = crossing_time

                            line_times = speed_line_times_by_id.get(track_id, {})
                            if 1 in line_times and 2 in line_times:
                                first_crossing_time = line_times[1]
                                second_crossing_time = line_times[2]
                                elapsed_seconds = abs(second_crossing_time - first_crossing_time)
                                if elapsed_seconds > 0:
                                    estimated_speed_kmh = (known_distance_m / elapsed_seconds) * 3.6
                                    # Filter physically implausible values that usually indicate tracking/calibration errors.
                                    if 0 < estimated_speed_kmh <= 250:
                                        speed_completed_ids.add(track_id)
                                        latest_speed_by_id[track_id] = estimated_speed_kmh
                                        speed_event_rows.append([
                                            track_id,
                                            class_name,
                                            round(min(first_crossing_time, second_crossing_time), 3),
                                            round(max(first_crossing_time, second_crossing_time), 3),
                                            round(elapsed_seconds, 3),
                                            round(known_distance_m, 2),
                                            round(estimated_speed_kmh, 2),
                                            line_orientation,
                                            speed_line_1_percent,
                                            speed_line_2_percent,
                                        ])

                        # Red-light crossing is evaluated against its own stop line, not the counting or speed lines.
                        if enable_red_light and track_id in previous_centers and track_id not in red_light_violation_ids:
                            previous_x_for_stop, previous_y_for_stop = previous_centers[track_id]
                            if stop_line_orientation == "Horizontal":
                                stop_crossed = ((previous_y_for_stop < stop_line_y <= center_y) or
                                                (previous_y_for_stop > stop_line_y >= center_y))
                                if previous_y_for_stop < stop_line_y <= center_y:
                                    stop_direction = "Downward"
                                elif previous_y_for_stop > stop_line_y >= center_y:
                                    stop_direction = "Upward"
                                else:
                                    stop_direction = None
                                if stop_crossed and center_x >= 0:
                                    crossing_fraction = (stop_line_y - previous_y_for_stop) / (center_y - previous_y_for_stop) if center_y != previous_y_for_stop else 1.0
                                    crossing_time = ((frame_number - 1) + crossing_fraction) / fps
                            else:
                                stop_crossed = ((previous_x_for_stop < stop_line_x <= center_x) or
                                                (previous_x_for_stop > stop_line_x >= center_x))
                                if previous_x_for_stop < stop_line_x <= center_x:
                                    stop_direction = "Rightward"
                                elif previous_x_for_stop > stop_line_x >= center_x:
                                    stop_direction = "Leftward"
                                else:
                                    stop_direction = None
                                if stop_crossed and center_x != previous_x_for_stop:
                                    crossing_fraction = (stop_line_x - previous_x_for_stop) / (center_x - previous_x_for_stop)
                                    crossing_time = ((frame_number - 1) + crossing_fraction) / fps
                            if stop_crossed:
                                # Associate the vehicle with the closest detected signal in image-space.
                                # Reject distant signals rather than treating any red light in frame as governing all lanes.
                                candidate_signals = sorted(
                                    signal_detections_this_frame,
                                    key=lambda signal: abs(signal["center_x"] - center_x)
                                )
                                if candidate_signals:
                                    relevant_signal = candidate_signals[0]
                                    max_signal_x_distance = max(100.0, width * 0.22)
                                    if abs(relevant_signal["center_x"] - center_x) <= max_signal_x_distance:
                                        signal_key = relevant_signal["key"]
                                        onset_time = signal_red_onset_time.get(signal_key)
                                        if (relevant_signal["red"] and onset_time is not None
                                                and onset_time <= crossing_time + (1.0 / fps)):
                                            red_light_violation_ids.add(track_id)
                                            red_light_event_rows.append([
                                                frame_number, round(crossing_time, 3), track_id, class_name,
                                                stop_direction, "RED", stop_line_orientation,
                                                stop_line_position_percent, signal_key[0], signal_key[1],
                                                round(onset_time, 3),
                                            ])

                        # Count each tracked vehicle once when its center crosses the counting line.
                        if track_id not in counted_track_ids and track_id in previous_centers:
                            previous_x, previous_y = previous_centers[track_id]
                            direction = None
                            if line_orientation == "Horizontal":
                                crossed = (
                                    (previous_y < line_y <= center_y)
                                    or (previous_y > line_y >= center_y)
                                )
                                if previous_y < line_y <= center_y:
                                    direction = "Downward"
                                elif previous_y > line_y >= center_y:
                                    direction = "Upward"
                            else:
                                crossed = (
                                    (previous_x < line_x <= center_x)
                                    or (previous_x > line_x >= center_x)
                                )
                                if previous_x < line_x <= center_x:
                                    direction = "Rightward"
                                elif previous_x > line_x >= center_x:
                                    direction = "Leftward"

                            if crossed:
                                counted_track_ids.add(track_id)
                                crossing_ids_this_frame.append(track_id)
                                total_line_crossings += 1
                                crossing_counts_by_class[class_name] = (
                                    crossing_counts_by_class.get(class_name, 0) + 1
                                )
                                crossing_counts_by_direction[direction] = (
                                    crossing_counts_by_direction.get(direction, 0) + 1
                                )
                                crossing_event_rows.append([
                                    frame_number,
                                    round(frame_number / fps, 3),
                                    track_id,
                                    class_name,
                                    direction,
                                    line_orientation,
                                    line_position_percent,
                                ])

                        previous_centers[track_id] = (center_x, center_y)

                        vehicle_label = f"ID {track_id} - {class_name}"
                        if track_id in latest_speed_by_id:
                            vehicle_label += f" | {latest_speed_by_id[track_id]:.1f} km/h"
                        cv2.putText(
                            annotated,
                            vehicle_label,
                            (max(0, x1), max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 255, 0),
                            2,
                            cv2.LINE_AA,
                        )

                cv2.putText(
                    annotated,
                    f"Vehicles: {vehicle_count} | Traffic: {density}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                direction_text = (
                    f"Down: {crossing_counts_by_direction.get('Downward', 0)} | "
                    f"Up: {crossing_counts_by_direction.get('Upward', 0)}"
                    if line_orientation == "Horizontal"
                    else f"Right: {crossing_counts_by_direction.get('Rightward', 0)} | "
                         f"Left: {crossing_counts_by_direction.get('Leftward', 0)}"
                )
                cv2.putText(
                    annotated,
                    f"Line crossings: {total_line_crossings}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 165, 255),
                    2
                )
                cv2.putText(
                    annotated,
                    direction_text,
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 165, 255),
                    2
                )

                # Optional plate detection + OCR overlay. The regular COCO vehicle model does not
                # detect license plates, so a separate plate-specific YOLO model is required.
                if plate_model is not None and plate_reader is not None:
                    try:
                        plate_result = plate_model.predict(
                            source=frame, conf=0.25, imgsz=640, verbose=False
                        )[0]
                        if plate_result.boxes is not None:
                            for plate_box in plate_result.boxes:
                                px1, py1, px2, py2 = [int(v) for v in plate_box.xyxy[0].cpu().tolist()]
                                px1 = max(0, min(px1, width - 1))
                                px2 = max(0, min(px2, width))
                                py1 = max(0, min(py1, height - 1))
                                py2 = max(0, min(py2, height))
                                plate_crop = frame[py1:py2, px1:px2]
                                if plate_crop.size == 0 or plate_crop.shape[1] < 5 or plate_crop.shape[0] < 5:
                                    continue

                                # Upscale small plate crops to help OCR.
                                scale = max(2, min(4, 160 // max(1, plate_crop.shape[1])))
                                enlarged = cv2.resize(
                                    plate_crop, None, fx=scale, fy=scale,
                                    interpolation=cv2.INTER_CUBIC
                                )
                                ocr_results = plate_reader.readtext(
                                    enlarged, detail=1, paragraph=False,
                                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                                )
                                best_text = ""
                                best_confidence = 0.0
                                for _, text_value, confidence_value in ocr_results:
                                    cleaned = "".join(ch for ch in str(text_value).upper() if ch.isalnum())
                                    if len(cleaned) >= 4 and float(confidence_value) > best_confidence:
                                        best_text = cleaned
                                        best_confidence = float(confidence_value)

                                cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 255, 255), 2)
                                plate_label = best_text if best_text else "PLATE DETECTED"
                                label_y = max(20, py1 - 8)
                                cv2.putText(
                                    annotated, plate_label, (px1, label_y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
                                    cv2.LINE_AA
                                )
                                if best_text:
                                    record_key = (frame_number, best_text, px1, py1, px2, py2)
                                    if record_key not in seen_plate_records:
                                        seen_plate_records.add(record_key)
                                        plate_rows.append([
                                            frame_number, round(frame_number / fps, 3),
                                            best_text, round(best_confidence, 3),
                                            px1, py1, px2, py2
                                        ])
                    except Exception as plate_error:
                        # Keep the main traffic analysis running if an individual OCR frame fails.
                        if frame_number == 1:
                            st.warning(f"Number-plate processing warning: {plate_error}")

                writer.write(annotated)

                report_rows.append([
                    frame_number,
                    round(frame_number / fps, 3),
                    vehicle_count,
                    density,
                    ";".join(str(track_id) for track_id in frame_track_ids),
                    len(unique_track_ids),
                    len(crossing_ids_this_frame),
                    total_line_crossings,
                    ";".join(str(track_id) for track_id in crossing_ids_this_frame),
                ])

                if frame_number % 10 == 0 or frame_number == total_frames:
                    progress.progress(
                        min(frame_number / total_frames, 1.0)
                    )
                    status.text(
                        f"Processed {frame_number} of {total_frames} frames"
                    )

            cap.release()
            cap = None

            writer.release()
            writer = None

            # Convert analyzed video to browser-compatible H.264
            status.text("Converting analyzed video for browser playback...")

            browser_video_path = output_dir / "uploaded_video_browser.mp4"

            import subprocess

            conversion = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i", str(temp_output),
                    "-c:v", "libopenh264",
                    "-b:v", "4M",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    "-an",
                    str(browser_video_path),
                ],
                capture_output=True,
                text=True,
            )

            if conversion.returncode != 0:
                raise RuntimeError(
                    "Video conversion failed: " + conversion.stderr[-1500:]
                )

            if (
                not browser_video_path.exists()
                or browser_video_path.stat().st_size == 0
            ):
                raise RuntimeError("Converted video is missing or empty.")
            
            report_path = output_dir / "uploaded_video_report.csv"

            with report_path.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as report_file:

                report_writer = csv.writer(report_file)

                report_writer.writerow([
                    "Frame Number",
                    "Timestamp (seconds)",
                    "Vehicle Count",
                    "Traffic Density",
                    "Tracked Vehicle IDs",
                    "Unique Vehicles Tracked So Far",
                    "Vehicles Crossing This Frame",
                    "Total Line Crossings",
                    "Crossing Vehicle IDs",
                ])

                report_writer.writerows(report_rows)

            # Write a separate event-level report with one row per crossing.
            crossing_events_path = output_dir / "uploaded_video_crossing_events.csv"
            with crossing_events_path.open("w", newline="", encoding="utf-8") as events_file:
                events_writer = csv.writer(events_file)
                events_writer.writerow([
                    "Frame Number", "Timestamp (seconds)", "Track ID",
                    "Vehicle Class", "Direction", "Line Orientation",
                    "Line Position (%)",
                ])
                events_writer.writerows(crossing_event_rows)

            # Save one speed estimate per vehicle that successfully passed both reference lines.
            speed_events_path = output_dir / "uploaded_video_speed_estimates.csv"
            with speed_events_path.open("w", newline="", encoding="utf-8") as speed_file:
                speed_writer = csv.writer(speed_file)
                speed_writer.writerow([
                    "Track ID", "Vehicle Class", "First Reference Line Timestamp (s)",
                    "Second Reference Line Timestamp (s)", "Elapsed Time (s)",
                    "Calibrated Distance (m)", "Estimated Speed (km/h)",
                    "Line Orientation", "Reference Line 1 Position (%)", "Reference Line 2 Position (%)",
                ])
                speed_writer.writerows(speed_event_rows)

            red_light_report_path = output_dir / "uploaded_video_red_light_violations.csv"
            with red_light_report_path.open("w", newline="", encoding="utf-8-sig") as violation_file:
                violation_writer = csv.writer(violation_file)
                violation_writer.writerow([
                    "Frame Number", "Timestamp (seconds)", "Track ID", "Vehicle Class",
                    "Direction", "Signal State", "Stop Line Orientation", "Stop Line Position (%)",
                    "Associated Signal X Bin", "Associated Signal Y Bin", "Signal Red Onset (seconds)"
                ])
                violation_writer.writerows(red_light_event_rows)

            plate_report_path = output_dir / "uploaded_video_number_plates.csv"
            with plate_report_path.open("w", newline="", encoding="utf-8-sig") as plate_file:
                plate_writer = csv.writer(plate_file)
                plate_writer.writerow([
                    "Frame Number", "Timestamp (seconds)", "Recognized Plate Text",
                    "OCR Confidence", "Plate X1", "Plate Y1", "Plate X2", "Plate Y2"
                ])
                plate_writer.writerows(plate_rows)

            # Save results in the current Streamlit session
            st.session_state["uploaded_analysis_video"] = str(temp_output)
            st.session_state["uploaded_analysis_report"] = str(report_path)
            st.session_state["uploaded_analysis_frames"] = frame_number
            st.session_state["uploaded_analysis_detections"] = total_detections
            st.session_state["uploaded_analysis_unique_vehicles"] = len(unique_track_ids)
            st.session_state["uploaded_analysis_line_crossings"] = total_line_crossings
            st.session_state["uploaded_analysis_crossings_by_class"] = crossing_counts_by_class
            st.session_state["uploaded_analysis_crossings_by_direction"] = crossing_counts_by_direction
            st.session_state["uploaded_analysis_crossing_events_report"] = str(crossing_events_path)
            st.session_state["uploaded_analysis_line_orientation"] = line_orientation
            st.session_state["uploaded_analysis_line_position_percent"] = line_position_percent
            st.session_state["uploaded_analysis_low"] = low_density_frames
            st.session_state["uploaded_analysis_medium"] = medium_density_frames
            st.session_state["uploaded_analysis_high"] = high_density_frames
            st.session_state["uploaded_analysis_low_threshold"] = low_traffic_max
            st.session_state["uploaded_analysis_medium_threshold"] = medium_traffic_max
            st.session_state["uploaded_analysis_speed_report"] = str(speed_events_path)
            st.session_state["uploaded_analysis_speed_line_1_percent"] = speed_line_1_percent
            st.session_state["uploaded_analysis_speed_line_2_percent"] = speed_line_2_percent
            st.session_state["uploaded_analysis_speed_distance_m"] = known_distance_m
            st.session_state["uploaded_analysis_plate_report"] = str(plate_report_path)
            st.session_state["uploaded_analysis_plate_count"] = len(plate_rows)
            st.session_state["uploaded_analysis_red_light_enabled"] = enable_red_light
            st.session_state["uploaded_analysis_red_light_report"] = str(red_light_report_path)
            st.session_state["uploaded_analysis_red_light_count"] = len(red_light_event_rows)
            st.session_state["uploaded_analysis_red_light_frames"] = red_light_frames
            st.session_state["uploaded_analysis_red_stop_line_orientation"] = stop_line_orientation if enable_red_light else None
            st.session_state["uploaded_analysis_red_stop_line_position_percent"] = stop_line_position_percent if enable_red_light else None

            progress.progress(1.0)
            status.success("Video analysis completed successfully!")

        except Exception as error:
            st.error(f"Video analysis failed: {error}")

        finally:
            if cap is not None:
                cap.release()

            if writer is not None:
                writer.release()

            if temp_input is not None:
                temp_input.unlink(missing_ok=True)

    # Display analysis results if available
    if "uploaded_analysis_video" in st.session_state:

        analyzed_path = Path(
            st.session_state["uploaded_analysis_video"]
        )

        report_path = Path(
            st.session_state["uploaded_analysis_report"]
        )

        if analyzed_path.exists() and report_path.exists():

            st.subheader("Uploaded Video Analysis Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Frames Analyzed",
                st.session_state["uploaded_analysis_frames"]
            )

            col2.metric(
                "Total Vehicle Detections Across Frames",
                st.session_state["uploaded_analysis_detections"]
            )

            col3, col4 = st.columns(2)
            col3.metric(
                "Unique Vehicles Tracked",
                st.session_state.get("uploaded_analysis_unique_vehicles", 0)
            )
            col4.metric(
                "Tracking Method",
                "ByteTrack"
            )

            st.subheader("Virtual-Line Vehicle Counts")
            direction_counts = st.session_state.get(
                "uploaded_analysis_crossings_by_direction", {}
            )
            total_crossings = st.session_state.get("uploaded_analysis_line_crossings", 0)
            if st.session_state.get("uploaded_analysis_line_orientation", "Horizontal") == "Horizontal":
                first_direction, second_direction = "Downward", "Upward"
            else:
                first_direction, second_direction = "Rightward", "Leftward"
            metric_cols = st.columns(3)
            metric_cols[0].metric("Total Vehicles Crossing the Line", total_crossings)
            metric_cols[1].metric(first_direction + " crossings", direction_counts.get(first_direction, 0))
            metric_cols[2].metric(second_direction + " crossings", direction_counts.get(second_direction, 0))
            if direction_counts:
                st.bar_chart(pd.Series(direction_counts, name="Crossings"))

            crossing_counts = st.session_state.get(
                "uploaded_analysis_crossings_by_class", {}
            )
            if crossing_counts:
                count_cols = st.columns(min(len(crossing_counts), 4))
                for col, (class_name, count) in zip(count_cols, sorted(crossing_counts.items())):
                    col.metric(class_name.title(), count)
            else:
                st.info(
                    "No line crossings were recorded. Try another line position or video "
                    "where vehicles clearly cross the line."
                )
            st.caption(
                "Counting line: "
                f"{st.session_state.get('uploaded_analysis_line_orientation', 'Horizontal')} "
                f"at {st.session_state.get('uploaded_analysis_line_position_percent', 50)}% "
                "of the frame. Direction is inferred from image movement: downward/upward "
                "for horizontal lines and rightward/leftward for vertical lines."
            )
            crossing_events_path = Path(
                st.session_state.get(
                    "uploaded_analysis_crossing_events_report",
                    "outputs/uploads/uploaded_video_crossing_events.csv",
                )
            )
            if crossing_events_path.exists():
                st.download_button(
                    "Download Crossing Events CSV",
                    data=crossing_events_path.read_bytes(),
                    file_name="uploaded_video_crossing_events.csv",
                    mime="text/csv",
                )

            total_frames = st.session_state["uploaded_analysis_frames"]

            if total_frames > 0:

                low = st.session_state["uploaded_analysis_low"]
                medium = st.session_state["uploaded_analysis_medium"]
                high = st.session_state["uploaded_analysis_high"]

                col1, col2, col3 = st.columns(3)

                col1.metric("Low Traffic", f"{low / total_frames * 100:.1f}%")
                col2.metric("Medium Traffic", f"{medium / total_frames * 100:.1f}%")
                col3.metric("High Traffic", f"{high / total_frames * 100:.1f}%")

            # Display red-light violation results, when enabled.
            st.divider()
            st.subheader("Red-Light Violation Detection")
            if st.session_state.get("uploaded_analysis_red_light_enabled", False):
                violation_count = int(st.session_state.get("uploaded_analysis_red_light_count", 0))
                red_frames = int(st.session_state.get("uploaded_analysis_red_light_frames", 0))
                red_col1, red_col2 = st.columns(2)
                red_col1.metric("Potential Red-Light Violations", violation_count)
                red_col2.metric("Frames Classified as Red", red_frames)
                st.caption(
                    "Traffic-light locations are detected automatically with YOLO. Candidate boxes without a compact, bright red/yellow/green lamp are filtered to reduce traffic-sign false positives. "
                    "Signal color is still estimated from image pixels and must be validated on your video; this is not a certified traffic-signal classifier."
                )
                red_report_path = Path(st.session_state.get("uploaded_analysis_red_light_report", "outputs/uploads/uploaded_video_red_light_violations.csv"))
                if red_report_path.exists():
                    red_df = pd.read_csv(red_report_path)
                    if not red_df.empty:
                        st.dataframe(red_df, use_container_width=True)
                    else:
                        st.info("No potential violations were detected. Confirm traffic-light boxes appear in the annotated video and that the counting line matches the road stop line.")
                    st.download_button(
                        "Download Red-Light Violations CSV",
                        data=red_report_path.read_bytes(),
                        file_name="red_light_violations.csv",
                        mime="text/csv"
                    )
                st.warning(
                    "Treat these as potential violations only. Reflections, red signs, brake lights, signal transitions, "
                    "occlusion, and tracking errors can cause false results. Verify each event manually."
                )
            else:
                st.info("Enable red-light violation detection and analyze a video to generate a violation report.")

            # Display number-plate recognition results, when enabled.
            st.divider()
            st.subheader("Vehicle Number Plate Recognition")
            plate_report_path = Path(
                st.session_state.get(
                    "uploaded_analysis_plate_report",
                    "outputs/uploads/uploaded_video_number_plates.csv"
                )
            )
            if plate_report_path.exists():
                plate_df = pd.read_csv(plate_report_path)
                if not plate_df.empty:
                    distinct_plates = plate_df["Recognized Plate Text"].nunique()
                    plate_metric_cols = st.columns(2)
                    plate_metric_cols[0].metric("Plate OCR Records", len(plate_df))
                    plate_metric_cols[1].metric("Distinct Plate Strings", int(distinct_plates))
                    st.dataframe(plate_df, use_container_width=True)
                    st.download_button(
                        "Download Number Plate Recognition CSV",
                        data=plate_report_path.read_bytes(),
                        file_name="vehicle_number_plates.csv",
                        mime="text/csv"
                    )
                    st.caption(
                        "OCR can produce incorrect characters, especially on small, blurred, angled, or poorly lit plates. "
                        "Verify recognized strings manually before using them as official records."
                    )
                elif st.session_state.get("uploaded_analysis_plate_count", 0) == 0:
                    st.info(
                        "No plate text was recognized. Check that number-plate recognition was enabled, "
                        "the plate detector model is installed, and plates are large and clear enough in the video."
                    )
            else:
                st.info("Enable number-plate recognition and analyze a video to create a plate report.")

            # Display both videos side by side
            st.subheader("Video Comparison")
            # Load the report generated by the uploaded video
            report_df = pd.read_csv(report_path)

            # Dashboard statistics
            st.divider()
            st.subheader("Traffic Overview")

            total_frames = len(report_df)

            if total_frames > 0:

                average_vehicles = report_df["Vehicle Count"].mean()
                maximum_vehicles = int(report_df["Vehicle Count"].max())
                peak_rows = report_df[report_df["Vehicle Count"] == maximum_vehicles]
                peak_timestamp = float(peak_rows.iloc[0]["Timestamp (seconds)"])
                high_frames = int((report_df["Traffic Density"] == "HIGH").sum())
                high_congestion_percentage = high_frames / total_frames * 100
                col1, col2, col3 = st.columns(3)
                col1.metric("Frames Analyzed", total_frames)
                col2.metric("Average Visible Vehicles", f"{average_vehicles:.2f}")
                col3.metric("Peak Visible Vehicles", maximum_vehicles)

                congestion_col1, congestion_col2, congestion_col3 = st.columns(3)
                congestion_col1.metric("Peak Traffic Time", f"{peak_timestamp:.1f} sec")
                congestion_col2.metric("Time in HIGH Traffic", f"{high_congestion_percentage:.1f}%")
                congestion_col3.metric(
                    "Congestion Thresholds",
                    f"LOW ≤ {st.session_state.get('uploaded_analysis_low_threshold', 5)}; "
                    f"MEDIUM ≤ {st.session_state.get('uploaded_analysis_medium_threshold', 15)}"
                )

                # Traffic density distribution
                st.subheader("Traffic Density Distribution")

                density_counts = (
                    report_df["Traffic Density"]
                    .value_counts()
                    .reindex(
                        ["LOW", "MEDIUM", "HIGH"],
                        fill_value=0
                    )
                )

                density_percentages = (
                    density_counts / total_frames * 100
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "🟢 Low Traffic",
                    f"{density_percentages['LOW']:.2f}%"
                )
                col2.metric(
                    "🟡 Medium Traffic",
                    f"{density_percentages['MEDIUM']:.2f}%"
                )
                col3.metric(
                    "🔴 High Traffic",
                    f"{density_percentages['HIGH']:.2f}%"
                )

                # Charts
                st.divider()
                st.subheader("Traffic Analysis Charts")

                chart_col1, chart_col2 = st.columns(2)

                with chart_col1:
                    st.markdown("**Vehicle Count Over Time**")

                    st.line_chart(
                        report_df.set_index("Frame Number")[
                            ["Vehicle Count"]
                        ]
                    )

                with chart_col2:
                    st.markdown("**Traffic Density Distribution**")

                    readable_density = density_counts.rename(
                        index={
                            "LOW": "Low Traffic",
                            "MEDIUM": "Medium Traffic",
                            "HIGH": "High Traffic"
                        }
                    )

                    st.bar_chart(readable_density)

                st.divider()
                st.subheader("Congestion Timeline")
                st.caption(
                    "Traffic level is estimated from the number of vehicles visible in each frame. "
                    "This is a configurable video-based indicator, not a direct measurement of road capacity."
                )
                timeline_df = report_df[["Timestamp (seconds)", "Vehicle Count"]].copy()
                timeline_df = timeline_df.set_index("Timestamp (seconds)")
                st.line_chart(timeline_df, y="Vehicle Count")
                density_numeric = report_df["Traffic Density"].map(
                    {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
                )
                density_timeline = pd.DataFrame({
                    "Traffic level (1=LOW, 2=MEDIUM, 3=HIGH)": density_numeric.to_numpy()
                }, index=report_df["Timestamp (seconds)"])
                st.line_chart(density_timeline)

                st.download_button(
                    "Download Traffic Congestion Report CSV",
                    data=report_df.to_csv(index=False).encode("utf-8"),
                    file_name="traffic_congestion_report.csv",
                    mime="text/csv"
                )

                # Speed results are based on calibrated travel time between two reference lines.
                st.divider()
                st.subheader("Vehicle Speed Estimation")
                st.caption(
                    "Estimated speed = calibrated distance ÷ elapsed time between the two reference lines. "
                    "Accuracy depends on camera stability, correct distance measurement, and continuous tracking. "
                    "Vehicles without both valid crossings are not included."
                )
                speed_report_path = Path(
                    st.session_state.get(
                        "uploaded_analysis_speed_report",
                        "outputs/uploads/uploaded_video_speed_estimates.csv"
                    )
                )
                if speed_report_path.exists():
                    speed_df = pd.read_csv(speed_report_path)
                    if not speed_df.empty and "Estimated Speed (km/h)" in speed_df.columns:
                        average_speed = float(speed_df["Estimated Speed (km/h)"].mean())
                        maximum_speed = float(speed_df["Estimated Speed (km/h)"].max())
                        speed_metric_cols = st.columns(3)
                        speed_metric_cols[0].metric("Vehicles with Speed Estimates", len(speed_df))
                        speed_metric_cols[1].metric("Average Estimated Speed", f"{average_speed:.1f} km/h")
                        speed_metric_cols[2].metric("Maximum Estimated Speed", f"{maximum_speed:.1f} km/h")
                        st.line_chart(
                            speed_df.set_index("Second Reference Line Timestamp (s)")[["Estimated Speed (km/h)"]]
                        )
                        st.dataframe(speed_df, use_container_width=True)
                    else:
                        st.warning(
                            "No valid speed estimates were recorded. Place both purple lines across the same vehicle path, "
                            "make sure vehicles cross both lines in the analysed clip, and enter the measured real-world "
                            "distance between those lines. Speed is calculated only when the same ByteTrack ID is seen "
                            "crossing both lines. Try a longer clip with clearly visible vehicles if this message remains."
                        )
                    st.download_button(
                        "Download Vehicle Speed Estimates CSV",
                        data=speed_report_path.read_bytes(),
                        file_name="vehicle_speed_estimates.csv",
                        mime="text/csv"
                    )

            else:
                st.warning("No frame data is available.")

            video_col1, video_col2 = st.columns(2)

            # Original uploaded video
            with video_col1:
                st.markdown("### Original Uploaded Video")

                if uploaded_video is not None:
                    st.video(uploaded_video.getvalue())
                else:
                    st.warning("Please upload the original video again.")

            # Analyzed video converted to H.264
            with video_col2:
                st.markdown("### Analyzed Traffic Video")

                browser_video_path = (
                    BASE_DIR
                    / "outputs"
                    / "uploads"
                    / "uploaded_video_browser.mp4"
                )

                if (
                    browser_video_path.exists()
                    and browser_video_path.stat().st_size > 0
                ):
                   st.video(
                        browser_video_path.read_bytes(),
                        format="video/mp4"
                    )
                else:
                    st.error(
                        "Converted video is unavailable. "
                        "Please analyze the uploaded video again."
                    )
# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Academic Project | Python | YOLO | OpenCV | Pandas | Streamlit"
)
