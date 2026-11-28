🇬🇧 [English (UK)](./README.md) | 🇹🇼 [繁體中文（台灣）](./README-zh-tw.md)

<img width="100%" src="./assets/images/project_graphics/banner.gif" alt="工地危害辨識（Construction Hazard Detection）">

<div align="center">
   <a href="examples/YOLO_server_api/README-zh-tw.md">推論 API</a> |
   <a href="examples/local_notification_server/README-zh-tw.md">FCM 通知服務</a> |
   <a href="examples/violation_records/README-zh-tw.md">違規紀錄服務</a> |
   <a href="examples/bff/README-zh-tw.md">網頁 BFF</a> |
   <a href="https://github.com/yihong1120/visionnaire-flutter">Flutter App</a> |
   <a href="examples/db_management/README-zh-tw.md">資料管理服務</a> |
   <a href="examples/streaming_web/README-zh-tw.md">網頁串流服務</a> |
   <a href="examples/mcp_server/README-zh-tw.md">MCP 伺服器</a> |
   <a href="examples/YOLO_data_augmentation/README-zh-tw.md">資料增強</a> |
   <a href="examples/YOLO_evaluation/README-zh-tw.md">模型評估</a> |
   <a href="examples/YOLO_train/README-zh-tw.md">模型訓練</a>
</div>

<div align="center">
   <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.15-blue?logo=python" alt="Python 3.15"></a>
   <a href="https://github.com/ultralytics/ultralytics"><img src="https://img.shields.io/badge/ultralytics-8.4.183-blue?logo=yolo" alt="Ultralytics 8.4.183"></a>
   <a href="https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html"><img src="https://img.shields.io/badge/HDBSCAN-sklearn-orange?logo=scikit-learn" alt="HDBSCAN sklearn"></a>
   <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-0.156.0-blue?logo=fastapi" alt="FastAPI 0.156.0"></a>
   <a href="https://redis.io/"><img src="https://img.shields.io/badge/redis--py-8.1.0-red?logo=redis" alt="redis-py 8.1.0"></a>
   <a href="https://www.docker.com/"><img src="https://img.shields.io/badge/Docker-Container-blue?logo=docker" alt="Docker"></a>
   <a href="https://codecov.io/github/yihong1120/Construction-Hazard-Detection"><img src="https://codecov.io/github/yihong1120/Construction-Hazard-Detection/graph/badge.svg?token=E0M66BUS8D" alt="Codecov"></a>
   <a href="https://universe.roboflow.com/object-detection-qn97p/construction-hazard-detection"><img src="https://app.roboflow.com/images/download-dataset-badge.svg" alt="從 Roboflow 下載資料集"></a>
   <a href="https://huggingface.co/yihong1120/Construction-Hazard-Detection"><img src="https://img.shields.io/badge/HuggingFace-Model%20Repo-yellow?logo=huggingface" alt="Hugging Face 模型儲存庫"></a>
</div>

這套系統從工地攝影機的即時影像辨識未戴安全帽、未穿反光背心、人員闖入管制區或過於靠近機具等危害。現場人員可以觀看標註畫面、查看事件影像，並接收通知。

## 可偵測項目

| 未穿反光背心 | 人員過於靠近機具 | 人員進入管制區 |
|:---:|:---:|:---:|
| ![畫面以紅框標出未穿反光背心的人員](assets/images/demo/person_did_not_wear_safety_vest.png) | ![人員靠近高空作業車時，畫面顯示距離警示](assets/images/demo/person_near_machinery.jpg) | ![人員進入以交通錐標示的粉紅色管制區](assets/images/demo/persons_in_restricted_zones.jpg) |

除了圖中的三種情境，系統也會偵測未戴安全帽、人員過於靠近車輛，以及機具或車輛過於靠近電線桿。畫面標籤與通知支援繁體中文、簡體中文、英文、法文、泰文、越南文、印尼文和日文。

## main.py 影像處理工作流程

![影像來源、直播觀看與通知流程](./assets/images/hazard-detection.png)

`main.py` 讀取 PostgreSQL 或 JSON 設定，管理攝影機程序與共用 YOLO 工作者，
並啟動 outbox 派送器。下圖由左至右呈現這些程序如何將影像串流轉換成
物件辨識結果、安全警示、違規證據與推播通知。

```mermaid
flowchart LR
    MAIN["main.py<br/>載入設定與管理程序"]
    CAPTURE["影像擷取<br/>RTSP／HTTP／本機影片"]
    MAIN -. 啟動與管理 .-> CAPTURE

    subgraph DETECTION["物件辨識與危害判斷"]
        YOLO["YOLO 工作者<br/>GPU 物件辨識"]
        RULES["危害判斷<br/>防護裝備、距離與管制區規則"]
        YOLO -->|偵測結果| RULES
    end
    CAPTURE -->|最新影格| YOLO

    subgraph LIVE["直播與即時警示"]
        MEDIA["影像發布／MediaMTX<br/>原始與標註影像"]
        REDIS[("Redis<br/>警示中繼資料")]
        VIEW["Web／Flutter App<br/>觀看直播與警示"]
        MEDIA -->|HLS／WebRTC| VIEW
        REDIS -->|Streaming Web API<br/>SSE／WebSocket| VIEW
    end
    CAPTURE -->|原始影像| MEDIA
    RULES -->|標註影像| MEDIA
    RULES -->|警示狀態| REDIS

    subgraph EVIDENCE["違規儲存與通知"]
        OUTBOX[("SQLite outbox<br/>證據排隊與投遞重試")]
        STORE["違規紀錄 API<br/>PostgreSQL 紀錄＋圖片檔案"]
        NOTIFY["FCM 通知<br/>推播至工地成員裝置"]
        OUTBOX -->|Outbox 派送器| STORE
        STORE -->|上傳成功後| NOTIFY
    end
    RULES -->|符合條件的違規事件| OUTBOX

    classDef control fill:#eef2ff,stroke:#6366f1,color:#182b45
    classDef video fill:#eaf1ff,stroke:#2563eb,color:#182b45
    classDef detection fill:#e4f4f3,stroke:#087f8c,color:#182b45
    classDef storage fill:#fff2df,stroke:#b45309,color:#182b45
    class MAIN control
    class CAPTURE,MEDIA,VIEW video
    class YOLO,RULES,REDIS detection
    class OUTBOX,STORE,NOTIFY storage
```

## 快速開始

| 我想做什麼 | 從哪裡開始 |
| --- | --- |
| 用 Python 串接現場攝影機 | [準備 Python、下載權重並啟動攝影機服務](docs/zh/deployment.md#快速開始) |
| 用獨立的 Rust 程式處理攝影機影像 | [影像擷取與 TensorRT 推論](native/pipeline/README-zh-tw.md) · [Rust API 與攝影機服務發行預覽](deploy/rust-runtime/README-zh-tw.md) |
| 觀看直播或調閱事件 | [直播觀看](docs/zh/deployment.md#直播觀看) · [違規紀錄](examples/violation_records/README-zh-tw.md) · [Flutter 前端](frontend/README-zh-tw.md) |
| 了解一張影格如何觸發警示 | [Python 影像處理流程圖](#mainpy-影像處理工作流程) · [證據派送與重試](docs/zh/deployment.md#違規證據持久化與派送) |

<a name="1-準備-python"></a>

使用 Python 服務時，請在 Linux x86_64 環境準備 CPython 3.15，從專案根目錄執行 `uv sync --locked`。訓練模型或使用 ONNX Runtime、TensorRT 需要額外套件。[Python 環境與原生套件安裝說明](docs/zh/deployment.md#1-準備-python)

## 用 CPU 試跑危害規則

這個範例將一筆已追蹤的偵測結果交給 Rust 程式判讀，在本機即可執行，不需要攝影機、模型權重或 GPU。請先在 Linux 安裝 Rust 1.93.1 與[建置指南](native/pipeline/README-zh-tw.md#從原始碼建置)列出的 FFmpeg 開發套件，再從專案根目錄執行下列指令。

```bash
work_dir="$(mktemp -d)"
printf '%s\n' '{"tracked":[[0,0,10,20,0.9,2,0,0]],"reset":true,"rules":{"detect_no_safety_vest_or_helmet":true}}' > "$work_dir/input.jsonl"
cargo run --locked --manifest-path native/pipeline/Cargo.toml -- \
  analyze --input "$work_dir/input.jsonl" --output "$work_dir/result.jsonl"
cat "$work_dir/result.jsonl"
```

輸出中的 `warning_no_hardhat` 表示規則偵測到有人未戴安全帽。若要對實際影像執行模型推論，可接著用[專案附的影片試跑 TensorRT 範例](native/pipeline/README-zh-tw.md#啟用-tensorrt-推論)。

## 資料集與模型

標註影像可從 [Roboflow](https://universe.roboflow.com/side-projects/construction-hazard-detection) 取得，訓練好的權重放在 [Hugging Face](https://huggingface.co/yihong1120/Construction-Hazard-Detection)。若要使用自己的工地影像訓練模型，可依序參閱[資料增強](examples/YOLO_data_augmentation/README-zh-tw.md)、[模型訓練](examples/YOLO_train/README-zh-tw.md)與[模型評估](examples/YOLO_evaluation/README-zh-tw.md)。攝影機工作者會依[已發布的模型目錄](examples/YOLO_server_api/MODEL_CATALOG.md)載入權重。

<details>
<summary>模型類別編號與標籤</summary>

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

## 開發與維運

- [原始碼模組](src/README-zh-tw.md)與[儲存庫目錄](docs/zh/deployment.md#目錄說明)
- [開發檢查](docs/zh/deployment.md#開發檢查)與[貢獻指南](.github/CONTRIBUTING.md)
- [部署與維運指南](docs/zh/deployment.md)與[設定參考](src/settings/README-zh-tw.md)

## 授權

本專案採用 [AGPL-3.0 授權條款](LICENSE)。
