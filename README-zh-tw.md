🇬🇧 [English (UK)](./README.md) | 🇹🇼 [繁體中文（台灣）](./README-zh-tw.md)

<img width="100%" src="./assets/images/project_graphics/banner.gif" alt="工地危害辨識（Construction Hazard Detection）">

**工地危害辨識**使用 YOLO 分析工地攝影機的即時影像。現場人員可觀看標註畫面、調閱事件影像，並在系統偵測到符合規則的危害時收到通知。

[快速開始](#快速開始) · [攝影機部署](#攝影機部署) · [影像處理流程](#mainpy-影像處理工作流程) · [資料集與模型](#資料集與模型) · [服務整合指南](#服務整合指南)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25186297.svg)](https://doi.org/10.5281/zenodo.25186297) [![Python 檢查](https://github.com/yihong1120/Construction-Hazard-Detection/actions/workflows/python-app.yml/badge.svg?branch=main)](https://github.com/yihong1120/Construction-Hazard-Detection/actions/workflows/python-app.yml) [![Rust 攝影機程式檢查](https://github.com/yihong1120/Construction-Hazard-Detection/actions/workflows/rust-pipeline.yml/badge.svg?branch=main)](https://github.com/yihong1120/Construction-Hazard-Detection/actions/workflows/rust-pipeline.yml) [![Roboflow 資料集](https://img.shields.io/badge/Roboflow-Dataset-6706CE)](https://universe.roboflow.com/object-detection-qn97p/construction-hazard-detection) [![Hugging Face 模型](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface)](https://huggingface.co/yihong1120/Construction-Hazard-Detection)

## 可偵測項目

| 未穿反光背心 | 人員過於靠近機具 | 人員進入管制區 |
|:---:|:---:|:---:|
| ![畫面以紅框標出未穿反光背心的人員](assets/images/demo/person_did_not_wear_safety_vest.png) | ![人員靠近高空作業車時，畫面顯示距離警示](assets/images/demo/person_near_machinery.jpg) | ![人員進入以交通錐標示的粉紅色管制區](assets/images/demo/persons_in_restricted_zones.jpg) |

可依現場需求啟用規則，偵測未戴安全帽、未穿反光背心、人員闖入管制區、人員過於靠近機具或車輛，以及機具或車輛過於靠近電線桿等情況。影像標註與通知支援繁體中文、簡體中文、英文、法文、泰文、越南文、印尼文和日文。

## 單鏡頭付費評估

現場有人沒戴安全帽，鏡頭漏掉幾次？工人明明穿了反光背心，系統卻在哪些時段發出警示？可委託 Yi-Hung 核對一支固定鏡頭的短片，取得附時間點的漏報與誤報清單，以及受拍攝角度影響、難以判讀的案例。詢價時請說明拍攝角度、約略片長及想評估的項目，收到報價後再安排提供影像。

[範例報告（PDF）](docs/zh/single-camera-review.pdf) · [寄信詢價](mailto:qazsx748596@gmail.com?subject=%E5%96%AE%E9%8F%A1%E9%A0%AD%E8%BE%A8%E8%AD%98%E8%A9%95%E4%BC%B0%E8%A9%A2%E5%83%B9)

## 快速開始

### 用 CPU 試跑危害規則

這個範例將一筆已追蹤的偵測結果交給 Rust 程式，檢查是否觸發「未戴安全帽」警示。輸入來自本機檔案，可在沒有攝影機、模型權重、GPU 或資料庫的環境執行。

請先在 Linux 安裝 Rust 1.93.1、C 編譯器、`pkg-config` 與 FFmpeg 開發函式庫，再從專案根目錄執行下列指令。[建置環境與套件清單](native/pipeline/README-zh-tw.md#從原始碼建置)

```bash
work_dir="$(mktemp -d)"
printf '%s\n' '{"tracked":[[0,0,10,20,0.9,2,0,0]],"reset":true,"rules":{"detect_no_safety_vest_or_helmet":true}}' > "$work_dir/input.jsonl"
cargo run --locked --manifest-path native/pipeline/Cargo.toml -- \
  analyze --input "$work_dir/input.jsonl" --output "$work_dir/result.jsonl"
cat "$work_dir/result.jsonl"
```

結果中的 `"warnings":{"warning_no_hardhat":{"count":1}}` 表示規則偵測到一次未戴安全帽的事件。若要從實際影像開始偵測，可用 TensorRT 處理[專案附的影片](tests/videos/test.mp4)，輸出帶有標註的 MP4 檔。[執行影片推論範例](native/pipeline/README-zh-tw.md#啟用-tensorrt-推論)

## 攝影機部署

<a name="1-準備-python"></a>

| 執行方式 | 環境與操作入口 |
| --- | --- |
| Python 攝影機服務 | 在 Linux x86_64 準備 CPython 3.15 和 uv，以 `uv sync --locked` 安裝 API 基礎套件。接著依指南安裝推論套件、下載權重、設定 PostgreSQL、Redis 和 MediaMTX，再啟動 `main.py`。[部署指南](docs/zh/deployment.md#快速開始) · [原生套件安裝](docs/zh/deployment.md#1-準備-python) |
| 獨立 Rust 攝影機程式 | 搭配 TensorRT、CUDA 和 OpenCV 建置 `construction-pipeline` 以執行 GPU 推論。設定本機影片或 RTSP 串流、推論引擎，以及保存事件證據的 PostgreSQL 資料庫。[攝影機程式指南](native/pipeline/README-zh-tw.md) · [Rust API 與攝影機服務預覽版](deploy/rust-runtime/README-zh-tw.md) |

攝影機與服務可用的環境變數及其生效時機，請參閱[設定參考](src/settings/README-zh-tw.md)。

## main.py 影像處理工作流程

多台攝影機共用 YOLO 推論程序。MediaMTX 提供直播，Redis 傳遞警示資料。事件符合紀錄條件時，系統將證據寫入 SQLite 待送佇列，上傳成功後才進入通知流程。[直播觀看](docs/zh/deployment.md#直播觀看) · [證據派送與重試](docs/zh/deployment.md#違規證據持久化與派送)

![從攝影機影像、危害辨識到直播與通知的系統流程](assets/images/hazard-detection.png)

### 各程序之間的資料流向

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

## 資料集與模型

| 工作 | 資源 |
| --- | --- |
| 準備訓練資料 | 從 [Roboflow 資料集](https://universe.roboflow.com/object-detection-qn97p/construction-hazard-detection)下載標註影像。模型使用的類別順序定義在[訓練設定檔](examples/YOLO_train/cv_dataset/data.yaml)。 |
| 訓練與評估 | [影像資料增強](examples/YOLO_data_augmentation/README-zh-tw.md) · [訓練與匯出模型](examples/YOLO_train/README-zh-tw.md) · [評估偵測結果](examples/YOLO_evaluation/README-zh-tw.md) |
| 使用現有權重 | 從 [Hugging Face](https://huggingface.co/yihong1120/Construction-Hazard-Detection) 下載專案權重。攝影機推論程序透過[模型目錄](examples/YOLO_server_api/MODEL_CATALOG.md)，將串流設定的模型識別碼對應到指定的權重檔與 SHA-256 校驗值。 |

## 服務整合指南

| 工作 | 文件入口 |
| --- | --- |
| 串接網頁或行動應用程式 | [Flutter 應用程式原始碼](https://github.com/yihong1120/visionnaire-flutter) · [前端部署](frontend/README-zh-tw.md) · [網頁工作階段閘道（BFF）](examples/bff/README-zh-tw.md) |
| 設定工地與觀看串流 | [工地與攝影機管理](examples/db_management/README-zh-tw.md) · [串流 API](examples/streaming_web/README-zh-tw.md) |
| 調閱事件與傳送通知 | [違規紀錄與影像](examples/violation_records/README-zh-tw.md) · [Firebase Cloud Messaging 推播](examples/local_notification_server/README-zh-tw.md) |
| 從其他工具呼叫偵測服務 | [YOLO 推論 API](examples/YOLO_server_api/README-zh-tw.md) · [模型上下文協定（MCP）伺服器](examples/mcp_server/README-zh-tw.md) |

## 參與開發與問題回報

- 修改程式前，可從[儲存庫目錄](docs/zh/deployment.md#目錄說明)或[原始碼模組](src/README-zh-tw.md)找到相關元件。送出變更前可查閱[開發檢查](docs/zh/deployment.md#開發檢查)與[貢獻指南](.github/CONTRIBUTING.md)。
- 回報錯誤或提出功能需求，請使用 [GitHub Issues](https://github.com/yihong1120/Construction-Hazard-Detection/issues)。回報安全漏洞，請使用[資安政策中的聯絡管道](.github/SECURITY.md#reporting-a-vulnerability)。

## 開發與合作夥伴

- **軟體開發** — [YI HUNG WONG](https://github.com/yihong1120)
- **產業合作** — 台灣的[長達營造工程有限公司](https://www.changdar.com.tw/)提供專案資源。

## 引用方式（Citation）

若在論文或技術報告中使用本軟體，請在引用時註明實際使用的版本標籤或 Git 提交雜湊值。[引用資料檔](./CITATION.cff)

```bibtex
@software{wong_construction_hazard_detection,
  author = {Wong, Yi Hung and Chang, Po Kai},
  title  = {{Construction Hazard Detection}},
  url    = {https://github.com/yihong1120/Construction-Hazard-Detection},
  note   = {Project resources provided by {CHANG-DAR Construction Engineering Co., Ltd.}}
}
```

[v6.0.0](https://zenodo.org/records/25186297) 的建議引用格式（APA）

> Wong, Y. H., & Chang, P. K. (2026). *Construction Hazard Detection* (Version v6.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25186297

## 授權

本專案採用 [AGPL-3.0 授權條款](LICENSE)。
