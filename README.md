🇬🇧 [English (UK)](./README.md) | 🇹🇼 [繁體中文（台灣）](./README-zh-tw.md)

<img width="100%" src="./assets/images/project_graphics/banner.gif" alt="Construction Hazard Detection">

**Construction Hazard Detection** analyses live construction-site video with YOLO. Site teams can watch annotated feeds, review incident images and receive alerts when a camera detects a configured hazard.

[Quick start](#quick-start) · [Camera deployment](#camera-deployment) · [Processing workflow](#mainpy-processing-workflow) · [Dataset and models](#dataset-and-models) · [Integration guides](#integration-guides)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25186297.svg)](https://doi.org/10.5281/zenodo.25186297) [![Python checks](https://github.com/yihong1120/Construction-Hazard-Detection/actions/workflows/python-app.yml/badge.svg?branch=main)](https://github.com/yihong1120/Construction-Hazard-Detection/actions/workflows/python-app.yml) [![Rust pipeline checks](https://github.com/yihong1120/Construction-Hazard-Detection/actions/workflows/rust-pipeline.yml/badge.svg?branch=main)](https://github.com/yihong1120/Construction-Hazard-Detection/actions/workflows/rust-pipeline.yml) [![Roboflow dataset](https://img.shields.io/badge/Roboflow-Dataset-6706CE)](https://universe.roboflow.com/object-detection-qn97p/construction-hazard-detection) [![Hugging Face models](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface)](https://huggingface.co/yihong1120/Construction-Hazard-Detection)

## What It Detects

| Missing safety vest | Worker near machinery | Worker inside a restricted area |
|:---:|:---:|:---:|
| ![A worker marked No-Safety Vest](assets/images/demo/person_did_not_wear_safety_vest.png) | ![A proximity warning beside a boom lift](assets/images/demo/person_near_machinery.jpg) | ![A worker inside the pink zone outlined by traffic cones](assets/images/demo/persons_in_restricted_zones.jpg) |

Rules can flag missing hard hats and safety vests, workers entering restricted areas, workers near machinery or vehicles, and machinery or vehicles near utility poles. Overlays and notifications support Traditional and Simplified Chinese, English, French, Thai, Vietnamese, Indonesian and Japanese.

## Paid single-camera review

How often does a camera miss a worker without a hard hat or flag someone already wearing a vest? Yi-Hung can review a short recording from one fixed camera and provide a timestamped list of missed and false alerts, along with examples where the camera angle makes a decision difficult. To request a quote, describe the camera angle, approximate recording length and rule of interest.

[Sample report (PDF)](docs/en/single-camera-review.pdf) · [Email Yi-Hung](mailto:qazsx748596@gmail.com?subject=Single-camera%20review%20enquiry)

## Quick Start

### Try a safety rule on the CPU

Use the Rust pipeline to check a single tracked detection for a missing hard hat. The input is a local file, so you can try the rule without a camera, model weights, GPU or database.

On Linux, install Rust 1.93.1, a C compiler, `pkg-config` and the FFmpeg development libraries. Then run the following from the repository root. [Build prerequisites](native/pipeline/README.md#build-from-source)

```bash
work_dir="$(mktemp -d)"
printf '%s\n' '{"tracked":[[0,0,10,20,0.9,2,0,0]],"reset":true,"rules":{"detect_no_safety_vest_or_helmet":true}}' > "$work_dir/input.jsonl"
cargo run --locked --manifest-path native/pipeline/Cargo.toml -- \
  analyze --input "$work_dir/input.jsonl" --output "$work_dir/result.jsonl"
cat "$work_dir/result.jsonl"
```

The result contains `"warnings":{"warning_no_hardhat":{"count":1}}`, indicating one missing hard hat. To run the detector on footage, the TensorRT guide uses the [sample video](tests/videos/test.mp4) and produces annotated MP4 files. [Run the video example](native/pipeline/README.md#enable-tensorrt-inference)

## Camera deployment

<a name="1-prepare-python"></a>

| Runtime | Requirements and first steps |
| --- | --- |
| Python camera services | On Linux x86_64 with CPython 3.15 and uv, run `uv sync --locked` to install the base API dependencies. Follow the guide to install inference dependencies, download weights, configure PostgreSQL, Redis and MediaMTX, and start `main.py`. [Deployment guide](docs/en/deployment.md#quick-start) · [Native wheels](docs/en/deployment.md#1-prepare-python) |
| Standalone Rust pipeline | Build `construction-pipeline` with TensorRT, CUDA and OpenCV for GPU inference. Configure a local video or RTSP stream, an engine and the PostgreSQL evidence store. [Pipeline guide](native/pipeline/README.md) · [Rust API and pipeline preview](deploy/rust-runtime/README.md) |

For camera and service environment variables and when changes take effect, see the [settings reference](src/settings/README.md).

## main.py Processing Workflow

The Python runtime shares YOLO workers across cameras. MediaMTX serves live video while Redis carries warning metadata. When an event qualifies for recording, a SQLite outbox queues its evidence for upload. A successful upload triggers the notification step. [Live viewing](docs/en/deployment.md#live-viewing) · [Evidence delivery and retries](docs/en/deployment.md#durable-evidence-delivery)

![Camera inputs, processing, live viewing and notifications](assets/images/hazard-detection.png)

### Process and data flow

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

## Dataset and models

| Task | Resources |
| --- | --- |
| Prepare training data | Download annotated images from the [Roboflow dataset](https://universe.roboflow.com/object-detection-qn97p/construction-hazard-detection). The [training configuration](examples/YOLO_train/cv_dataset/data.yaml) defines the class order. |
| Train and evaluate | [Augment images](examples/YOLO_data_augmentation/README.md) · [Train and export models](examples/YOLO_train/README.md) · [Evaluate detections](examples/YOLO_evaluation/README.md) |
| Use trained weights | Download project weights from [Hugging Face](https://huggingface.co/yihong1120/Construction-Hazard-Detection). Camera workers resolve each stream’s model key to a specific checkpoint and SHA-256 through the [model catalogue](examples/YOLO_server_api/MODEL_CATALOG.md). |

## Integration guides

| Task | Entry points |
| --- | --- |
| Connect a web or mobile client | [Flutter app source](https://github.com/yihong1120/visionnaire-flutter) · [Frontend delivery](frontend/README.md) · [Web session gateway (BFF)](examples/bff/README.md) |
| Configure sites and watch streams | [Site and camera management](examples/db_management/README.md) · [Streaming API](examples/streaming_web/README.md) |
| Review incidents and send alerts | [Violation records and images](examples/violation_records/README.md) · [Firebase Cloud Messaging](examples/local_notification_server/README.md) |
| Call the detector from another tool | [YOLO inference API](examples/YOLO_server_api/README.md) · [Model Context Protocol (MCP) server](examples/mcp_server/README.md) |

## Contributing and support

- Find the component you want to change in the [repository map](docs/en/deployment.md#repository-map) or [source module guide](src/README.md). Before submitting a patch, see the [development checks](docs/en/deployment.md#development-checks) and [contribution guide](.github/CONTRIBUTING.md).
- Report a bug or request a feature through [GitHub Issues](https://github.com/yihong1120/Construction-Hazard-Detection/issues). For vulnerabilities, use the [security reporting channel](.github/SECURITY.md#reporting-a-vulnerability).

## Project credits

- **Software development** — [YI HUNG WONG](https://github.com/yihong1120)
- **Industry partner** — [CHANG-DAR Construction Engineering Co., Ltd.](https://www.changdar.com.tw/) (Taiwan) provides resources for the project.

## Citation

If you use this software in a paper or technical report, cite the release tag or commit you used. [Citation metadata](./CITATION.cff)

```bibtex
@software{wong_construction_hazard_detection,
  author = {Wong, Yi Hung and Chang, Po Kai},
  title  = {{Construction Hazard Detection}},
  url    = {https://github.com/yihong1120/Construction-Hazard-Detection},
  note   = {Project resources provided by {CHANG-DAR Construction Engineering Co., Ltd.}}
}
```

Suggested APA citation for [v6.0.0](https://zenodo.org/records/25186297)

> Wong, Y. H., & Chang, P. K. (2026). *Construction Hazard Detection* (Version v6.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25186297

## Licence

This project is licensed under the [AGPL-3.0 Licence](LICENSE).
