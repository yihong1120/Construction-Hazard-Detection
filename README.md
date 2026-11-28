🇬🇧 [English (UK)](./README.md) | 🇹🇼 [繁體中文（台灣）](./README-zh-tw.md)

<img width="100%" src="./assets/images/project_graphics/banner.gif" alt="Construction Hazard Detection">

<div align="center">
   <a href="examples/YOLO_server_api">Server API</a> |
   <a href="examples/local_notification_server">FCM Notification Server</a> |
   <a href="examples/violation_records">Violation Records Server</a> |
   <a href="examples/bff">Web BFF</a> |
   <a href="https://github.com/yihong1120/visionnaire-flutter">Flutter App</a> |
   <a href="examples/db_management">Data Management Server</a> |
   <a href="examples/streaming_web">Streaming Web</a> |
   <a href="examples/mcp_server">MCP Server</a> |
   <a href="examples/YOLO_data_augmentation">Data Augmentation</a> |
   <a href="examples/YOLO_evaluation">Evaluation</a> |
   <a href="examples/YOLO_train">Train</a>
</div>

<div align="center">
   <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.15-blue?logo=python" alt="Python 3.15"></a>
   <a href="https://github.com/ultralytics/ultralytics"><img src="https://img.shields.io/badge/ultralytics-8.4.183-blue?logo=yolo" alt="Ultralytics 8.4.183"></a>
   <a href="https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html"><img src="https://img.shields.io/badge/HDBSCAN-sklearn-orange?logo=scikit-learn" alt="HDBSCAN sklearn"></a>
   <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-0.156.0-blue?logo=fastapi" alt="FastAPI 0.156.0"></a>
   <a href="https://redis.io/"><img src="https://img.shields.io/badge/redis--py-8.1.0-red?logo=redis" alt="redis-py 8.1.0"></a>
   <a href="https://www.docker.com/"><img src="https://img.shields.io/badge/Docker-Container-blue?logo=docker" alt="Docker"></a>
   <a href="https://codecov.io/github/yihong1120/Construction-Hazard-Detection"><img src="https://codecov.io/github/yihong1120/Construction-Hazard-Detection/graph/badge.svg?token=E0M66BUS8D" alt="Codecov"></a>
   <a href="https://universe.roboflow.com/object-detection-qn97p/construction-hazard-detection"><img src="https://app.roboflow.com/images/download-dataset-badge.svg" alt="Download Dataset from Roboflow"></a>
   <a href="https://huggingface.co/yihong1120/Construction-Hazard-Detection"><img src="https://img.shields.io/badge/HuggingFace-Model%20Repo-yellow?logo=huggingface" alt="Hugging Face Model Repo"></a>
</div>

From a live camera feed, the system flags missing protective equipment, workers entering restricted areas, and workers getting too close to machinery or vehicles. Site teams can watch the annotated video, review saved images and receive alerts.

## What It Detects

| Missing safety vest | Worker near machinery | Worker inside a restricted area |
|:---:|:---:|:---:|
| ![A worker marked No-Safety Vest](assets/images/demo/person_did_not_wear_safety_vest.png) | ![A proximity warning beside a boom lift](assets/images/demo/person_near_machinery.jpg) | ![A worker inside the pink zone outlined by traffic cones](assets/images/demo/persons_in_restricted_zones.jpg) |

The rules also check for missing hard hats, workers near vehicles, and machinery or vehicles near utility poles. On-screen labels and notifications support Traditional Chinese, Simplified Chinese, English, French, Thai, Vietnamese, Indonesian and Japanese.

## main.py Processing Workflow

![From video sources to live viewing and notifications](./assets/images/hazard-detection.png)

`main.py` loads PostgreSQL or JSON configuration, supervises camera processes
and shared YOLO workers, and starts the outbox dispatcher. The workflow below
shows how those processes turn live video into detections, safety warnings,
recorded evidence, and notifications, from left to right.

```mermaid
flowchart LR
    MAIN["main.py<br/>Configuration and process management"]
    CAPTURE["Video capture<br/>RTSP / HTTP / local video"]
    MAIN -. Start and supervise .-> CAPTURE

    subgraph DETECTION["Detection and hazard analysis"]
        YOLO["YOLO workers<br/>GPU object detection"]
        RULES["Hazard analysis<br/>PPE, proximity and restricted areas"]
        YOLO -->|Detection results| RULES
    end
    CAPTURE -->|Latest frames| YOLO

    subgraph LIVE["Live video and warnings"]
        MEDIA["Video publishing / MediaMTX<br/>Clean and annotated video"]
        REDIS[("Redis<br/>Warning metadata")]
        VIEW["Web / Flutter App<br/>Live video and warnings"]
        MEDIA -->|HLS / WebRTC| VIEW
        REDIS -->|Streaming Web API<br/>SSE / WebSocket| VIEW
    end
    CAPTURE -->|Clean video| MEDIA
    RULES -->|Annotated video| MEDIA
    RULES -->|Warning state| REDIS

    subgraph EVIDENCE["Evidence storage and notifications"]
        OUTBOX[("SQLite outbox<br/>Queued evidence and delivery retries")]
        STORE["Violation Records API<br/>PostgreSQL records + image files"]
        NOTIFY["FCM notifications<br/>Push to site members' devices"]
        OUTBOX -->|Outbox dispatcher| STORE
        STORE -->|Upload succeeds| NOTIFY
    end
    RULES -->|Eligible violation event| OUTBOX

    classDef control fill:#eef2ff,stroke:#6366f1,color:#182b45
    classDef video fill:#eaf1ff,stroke:#2563eb,color:#182b45
    classDef detection fill:#e4f4f3,stroke:#087f8c,color:#182b45
    classDef storage fill:#fff2df,stroke:#b45309,color:#182b45
    class MAIN control
    class CAPTURE,MEDIA,VIEW video
    class YOLO,RULES,REDIS detection
    class OUTBOX,STORE,NOTIFY storage
```

## Quick Start

| Task | Guide |
| --- | --- |
| Connect live cameras using Python | [Prepare Python, download weights and start the camera services](docs/en/deployment.md#quick-start) |
| Run cameras with the standalone Rust pipeline | [Capture and TensorRT inference](native/pipeline/README.md) · [Rust API and pipeline release preview](deploy/rust-runtime/README.md) |
| Watch a stream or review an incident | [Live viewing](docs/en/deployment.md#live-viewing) · [Violation records](examples/violation_records/README.md) · [Flutter frontend](frontend/README.md) |
| Understand how a frame becomes an alert | [Python processing diagram](#mainpy-processing-workflow) · [Evidence delivery and retries](docs/en/deployment.md#durable-evidence-delivery) |

<a name="1-prepare-python"></a>

For the Python services, run `uv sync --locked` from the repository root on Linux x86_64 with CPython 3.15. Training, ONNX Runtime and TensorRT require additional dependencies. [Python setup and native wheels](docs/en/deployment.md#1-prepare-python)

## Try a safety rule on the CPU

This example passes one tracked detection to the Rust pipeline. It runs locally without a camera, model weights or a GPU. From the repository root on Linux, use Rust 1.93.1 and the FFmpeg development libraries listed in the [build guide](native/pipeline/README.md#build-from-source).

```bash
work_dir="$(mktemp -d)"
printf '%s\n' '{"tracked":[[0,0,10,20,0.9,2,0,0]],"reset":true,"rules":{"detect_no_safety_vest_or_helmet":true}}' > "$work_dir/input.jsonl"
cargo run --locked --manifest-path native/pipeline/Cargo.toml -- \
  analyze --input "$work_dir/input.jsonl" --output "$work_dir/result.jsonl"
cat "$work_dir/result.jsonl"
```

The output records one missing hard hat under `warning_no_hardhat`. To run detection on actual footage, follow the [TensorRT example using the included video](native/pipeline/README.md#enable-tensorrt-inference).

## Dataset and Models

Download annotated images from [Roboflow](https://universe.roboflow.com/side-projects/construction-hazard-detection) and trained weights from [Hugging Face](https://huggingface.co/yihong1120/Construction-Hazard-Detection). To train on your own footage, follow [data augmentation](examples/YOLO_data_augmentation/README.md), [training](examples/YOLO_train/README.md) and [evaluation](examples/YOLO_evaluation/README.md). Camera workers load weights through the [published model catalogue](examples/YOLO_server_api/MODEL_CATALOG.md).

<details>
<summary>Model class IDs and labels</summary>

```text
0 Hardhat
1 Mask
2 NO-Hardhat
3 NO-Mask
4 NO-Safety Vest
5 Person
6 Safety Cone
7 Safety Vest
8 Machinery
9 Utility Pole
10 Vehicle
```

</details>

## Development and operations

- [Source modules](src/README.md) and [repository map](docs/en/deployment.md#repository-map)
- [Development checks](docs/en/deployment.md#development-checks) and [contribution guide](.github/CONTRIBUTING.md)
- [Deployment and operations guide](docs/en/deployment.md) and [configuration reference](src/settings/README.md)

## Licence

This project is licensed under the [AGPL-3.0 Licence](LICENSE).
