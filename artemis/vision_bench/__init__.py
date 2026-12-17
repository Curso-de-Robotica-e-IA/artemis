# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multi-DUT Vision Bench subsystem: fixed-camera capture, homography ROI, profiles, and visual observation."""

from artemis.vision_bench.calibration import (
    BenchCalibration,
    BenchROIExtractor,
    CameraBackend,
    DEFAULT_BENCH_CALIBRATION_PATH,
    DeviceType,
    RotationDeg,
    compute_rect_output_size,
    normalize_rotation_deg,
    quad_from_cardinal_points,
    rotate_frame,
    rotate_quad_and_size,
    save_bench_optics,
)
from artemis.vision_bench.observer import (
    CSV_COLUMNS,
    DEFAULT_OBSERVE_PROMPT,
    HumanAuditStatus,
    ObservationRecord,
    encode_vlm_jpeg,
    find_observation_record,
    list_observation_records,
    run_bench_observation,
    update_observation_audit,
)
from artemis.vision_bench.profiles import (
    ACTIVE_PROFILE_FILENAME,
    BenchProfileManager,
    BenchProfileSummary,
    DEFAULT_BENCH_PROFILES_DIR,
    DEFAULT_PROFILE_ID,
    build_bench_vision_notice,
    describe_dut_context,
    resolve_bench_profiles_dir,
    sanitize_profile_id,
)
from artemis.vision_bench.camera import (
    CameraOpticsSettings,
    CameraOpticsStatus,
    FrameSource,
    OpenCVCameraSource,
    StaticImageSource,
    create_frame_source,
    optics_from_calibration,
    parse_camera_source,
)
from artemis.vision_bench.sharpness import (
    SharpnessSnapshot,
    SharpnessTracker,
    compute_laplacian_variance,
)
from artemis.vision_bench.intents import (
    ActionIntentType,
    NormalizedPoint,
    PhysicalActionIntent,
    artemis_to_unit_coord,
    format_human_instruction_pt,
    unit_to_artemis_coord,
)
from artemis.vision_bench.overlay import (
    ascii_safe,
    draw_intent_on_image,
    render_bench_preview,
    save_annotated_preview,
)
from artemis.vision_bench.transports import (
    DispatchResult,
    HumanBenchTransport,
    HttpRobotTransport,
    PhysicalActionTransport,
    SerialRobotTransport,
    SimulatedOverlayTransport,
)
from artemis.vision_bench.web_hitl import (
    BenchRunStore,
    DEFAULT_BENCH_RUNS_DIR,
    HumanDecision,
    WebHumanBenchTransport,
    publish_bench_hitl_event,
    resolve_bench_runs_dir,
    sanitize_bench_session_id,
)

__all__ = [
    "ACTIVE_PROFILE_FILENAME",
    "ActionIntentType",
    "BenchCalibration",
    "BenchProfileManager",
    "BenchProfileSummary",
    "BenchROIExtractor",
    "BenchRunStore",
    "CSV_COLUMNS",
    "CameraBackend",
    "CameraOpticsSettings",
    "CameraOpticsStatus",
    "DEFAULT_BENCH_CALIBRATION_PATH",
    "DEFAULT_BENCH_PROFILES_DIR",
    "DEFAULT_BENCH_RUNS_DIR",
    "DEFAULT_OBSERVE_PROMPT",
    "DEFAULT_PROFILE_ID",
    "DeviceType",
    "DispatchResult",
    "FrameSource",
    "HttpRobotTransport",
    "HumanAuditStatus",
    "HumanBenchTransport",
    "HumanDecision",
    "NormalizedPoint",
    "ObservationRecord",
    "OpenCVCameraSource",
    "PhysicalActionIntent",
    "PhysicalActionTransport",
    "RotationDeg",
    "SerialRobotTransport",
    "SharpnessSnapshot",
    "SharpnessTracker",
    "SimulatedOverlayTransport",
    "StaticImageSource",
    "WebHumanBenchTransport",
    "artemis_to_unit_coord",
    "ascii_safe",
    "build_bench_vision_notice",
    "compute_laplacian_variance",
    "compute_rect_output_size",
    "create_frame_source",
    "describe_dut_context",
    "draw_intent_on_image",
    "encode_vlm_jpeg",
    "find_observation_record",
    "format_human_instruction_pt",
    "list_observation_records",
    "normalize_rotation_deg",
    "optics_from_calibration",
    "parse_camera_source",
    "publish_bench_hitl_event",
    "quad_from_cardinal_points",
    "render_bench_preview",
    "resolve_bench_profiles_dir",
    "resolve_bench_runs_dir",
    "rotate_frame",
    "rotate_quad_and_size",
    "run_bench_observation",
    "sanitize_bench_session_id",
    "sanitize_profile_id",
    "save_annotated_preview",
    "save_bench_optics",
    "unit_to_artemis_coord",
    "update_observation_audit",
]
