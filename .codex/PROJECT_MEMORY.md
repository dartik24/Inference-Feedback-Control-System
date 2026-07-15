# Project Memory

**Last verified:** 2026-07-15  
**Verified against commit:** `ef2aa60`

## Purpose and Status

This repository is a ROS 2 research prototype for a Hello Robot Stretch. It combines autonomous exploration, RGB-D scene understanding, voice-driven task planning, Nav2 navigation, and a small companion HTTP API.

The code demonstrates the major workflows but is not yet a reproducible ROS package: there is no committed `package.xml`, Python packaging metadata, launch file, dependency manifest, automated test suite, or CI configuration. Hardware behavior has not been revalidated as part of this memory update; facts below come from source, configuration, and Git history.

## Architecture

### 2D exploration

`explore_node.py` implements conservative frontier exploration over a SLAM occupancy grid and Nav2 global costmap. It detects and clusters frontiers, filters candidates for reachability and obstacle/unknown clearance, ranks short local goals, optionally validates paths through `ComputePathToPose`, sends `NavigateToPose` goals, and blacklists failures or timeouts.

Key defaults include a 97% known-cell completion threshold, a 0.30–1.40 m goal window with 0.80 m preferred distance, planner validation enabled, and a 90-second goal timeout.

### 3D Funmap exploration

`explore_node_3d.py` implements a separate Stretch Funmap-backed workflow. It consumes `/funmap/point_cloud2`, transforms samples into `map`, accumulates a bounded 5 cm voxel map, publishes `/explore_3d/map_cloud`, selects goals from 3D coverage and obstacle geometry, navigates through `/move_base`, requests `/funmap/trigger_head_scan`, performs optional base scans, and blacklists failures. By default it periodically saves an ASCII PLY map under `/tmp/stretch3_explore_3d` and reloads that map on startup.

This is an alternative exploration path, not an extension imported by `explore_node.py`.

### RGB-D scene graph

`scene_graph_node.py` runs YOLOv8 Nano on RGB images, samples aligned depth, projects detections into 3D, transforms them into the `map` frame, derives per-frame spatial relations, publishes JSON on `scene_graph`, and saves the latest graph to `world_scene_graph.json` in the process working directory.

The current simplified graph contains a timestamp, robot location, detected objects, and relations. It reloads the latest saved graph for startup visibility and accepts the older dict/`edges` schema, but each successful camera update replaces it with the current observation. It does not maintain the older persistent object-merging and inferred-room clustering model.

### Voice tasks and companion API

`voice_control_node.py` listens through a ReSpeaker-compatible microphone, uses Google speech recognition, requires a trigger word, and asks the configured OpenAI model to produce a strict task plan. A second model call classifies the user's response as confirmation, clarification, or rejection. Confirmed `go`, `wait`, and `grab` actions enter a shared queue; navigation uses `NavigateToPose`.

The same process exposes `GET /actions` and `POST /update_queue` through FastAPI/Uvicorn on `0.0.0.0:8000`. The API is intended for a companion interface and currently allows all CORS origins.

`Config/config.json` selects `gpt-4o-mini`, stores fixed kitchen/living-room/bedroom coordinates, and points to the inference and confirmation prompt JSON files.

## File Roles

- `explore_node.py`: active 2D Nav2 frontier explorer.
- `explore_node_3d.py`: active Funmap/point-cloud voxel explorer.
- `scene_graph_node.py`: simplified current-frame RGB-D scene graph publisher.
- `voice_control_node.py`: current configurable voice, task-queue, navigation, and HTTP node.
- `feed1_val1.py`, `feed1_val2.py`, `feed2_val1.py`, `feed2_val2.py`: duplicated experimental snapshots. `feed1` provides more spoken execution feedback than `feed2`; `val2` retains explicit confirmation while `val1` largely executes immediately.
- `Config/Prompts/Infer.json`: allowed commands, static world state, planning rules, and output contract.
- `Config/Prompts/Confirm.json`: confirmation/clarification/rejection classifier contract.
- `Obselete/explore_node(OBSELETE).py`: superseded camera/YOLO exploration prototype; the directory name is intentionally preserved as currently stored.
- `__init__.py`: empty placeholder.

## ROS and Runtime Contracts

### Important interfaces

- 2D exploration subscribes to `/map` and `/global_costmap/costmap`, uses `map` and `base_link` TF frames, publishes `/cmd_vel`, and calls `compute_path_to_pose` and `navigate_to_pose`.
- 3D exploration subscribes to `/funmap/point_cloud2`, publishes `/explore_3d/map_cloud`, uses `/move_base`, calls `/funmap/trigger_head_scan`, and may publish both `/cmd_vel` and `/stretch/cmd_vel` while scanning.
- Scene graph subscribes to `/camera/color/image_raw`, `/camera/depth/image_rect_raw`, and `/camera/color/camera_info`; it uses `camera_color_optical_frame`, `base_link`, and `map`.
- Voice control subscribes to `/camera/color/image_raw` and `/amcl_pose`, publishes `/stretch/cmd_vel` and `/map_server/map`, and calls `navigate_to_pose`.

### Environment and hardware

- `OPENAI_API_KEY` must be present for voice task interpretation.
- `HELLO_FLEET_PATH` is used to locate `maps/Study2_Map.yaml`.
- Voice configuration is loaded with the ROS package-share name `turtlebot4_voice_control`, despite the Stretch-specific implementation.
- Expected runtime capabilities include ROS 2, Nav2, TF, Stretch/Funmap where applicable, RGB-D camera topics, ReSpeaker/PyAudio, audio output, OpenCV/CvBridge, Ultralytics YOLO, FastAPI/Uvicorn, and network access for speech/OpenAI services.
- `yolov8n.pt` may be fetched by Ultralytics when it is not already cached.

## Known Launch Commands

Git history records the 2D explorer being used with:

```bash
ros2 launch stretch_nav2 navigation.launch.py slam:=True mode:=navigation autostart:=true use_rviz:=true map:=/home/hello-robot/stretch_user/maps/Classroom.yaml
```

The latest commit records the Funmap workflow requiring:

```bash
ros2 launch stretch_funmap mapping.launch.py
```

The latest commit message repeats that same Funmap command twice and does not record a separate node invocation. Verify the exact full startup sequence on the robot before treating it as complete operational documentation.

## Known Limitations and Risks

- `grab` is a timed placeholder; no manipulation action is implemented.
- A `follow` execution branch remains, but its implementation is commented out.
- Voice planning uses the static prompt world state and does not consume `scene_graph`.
- Model output is parsed with strict string splitting rather than a validated structured schema; malformed output can trigger broad exception handling and recursive retries.
- Voice, audio, ROS, queue, and HTTP responsibilities share one large process with partial locking.
- The companion API has no authentication and permits all CORS origins.
- Scene-graph persistence uses a relative path, so its location depends on the launch working directory.
- The four experiment scripts duplicate substantial code and have diverged; at least one contains a corrupted navigation-state assignment and several use `is not 0`.
- Runtime maps, scene graphs, model weights, audio files, PLY maps, and Python caches can appear locally and should not be assumed to be source artifacts.
- Repository packaging, dependency installation, tests, and CI remain absent.

## Verification Status

- Source structure, configuration, key ROS interfaces, and recent Git history were re-inspected on 2026-07-15 at `ef2aa60`.
- Every current Python source, including `explore_node_3d.py` and the obsolete prototype, passed a read-only `ast.parse` syntax check on 2026-07-15. This checks Python grammar without importing ROS or exercising runtime behavior.
- No ROS graph, Nav2 server, robot motion, camera stream, microphone, audio device, OpenAI request, Funmap service, or companion client was exercised during this verification.

## Maintenance Policy

Keep this file as a concise current-state reference, not a dated activity journal.

Update facts in place after material, verified changes to architecture, interfaces, configuration, launch procedure, persisted data, dependencies, operational status, or important limitations. Remove stale statements when replacing them. Record whether evidence came from source inspection, Git history, simulation, or physical-robot testing. Never store credentials, transient task notes, speculative roadmaps, or generated-file inventories.

After an update, set `Last verified` to the review date and `Verified against commit` to the inspected commit (or explicitly state `working tree` when verification includes uncommitted changes).
