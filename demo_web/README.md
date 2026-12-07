# Visionnaire 工地安全監控展示站

[開啟公開展示](https://visionnaire-cda17.web.app/)

以 Flutter Web 製作，提供繁體中文與英文介面。訪客可直接切換示範影格與高雄直播、調整辨識框和信心門檻，也可在案例庫中篩選、放大及查看三種工地警示的依據。

## 展示內容

- **示範影格** 使用專案的 `assets/images/data_aug/origin_image.jpg`。以 `best_yolo26l.pt` 在本機執行 YOLO26-L 推論，輸入尺寸 640、最低信心 0.35。畫面保留六筆機具預測的正規化座標與分數，再依訪客選擇的門檻篩選。
- **高雄直播** 使用高雄市政府交通局九如二路與松江路的公開 MJPEG 鏡頭 C000347。此模式顯示即時路況原始畫面。開啟直播後才連線，離開時停止連線。攝影機清單與來源可在[交通局即時交通資訊](https://traffic.tbkc.gov.tw/)查詢。
- **案例庫** 使用專案 `assets/images/demo/` 已公開的未穿反光背心、人員靠近機具與進入管制區三張紀錄。來源影像中的警示保留在案例照片內。
- **設計參考** 採用攝影機與影像證據並列的監看方式，將事件縮圖連到完整標註影像與判讀規則。[Frigate Live View](https://docs.frigate.video/usage/live/) · [Frigate Review](https://docs.frigate.video/usage/review/) · [viAct 工地監控](https://www.viact.ai/construction/video-surveillance-system-vss-singapore)

## 本機執行

使用 Flutter 3.50.2 與 Dart 3.14.2 驗證。從此目錄執行：

```bash
flutter pub get
flutter run -d chrome
```

## 建構與部署

```bash
flutter analyze
flutter build web --release --no-web-resources-cdn
firebase deploy --only hosting --project visionnaire-cda17
```

Firebase Hosting 的發布目錄是 `build/web`。部署者需具有此 Firebase 專案的 Hosting 發布權限。示範頁與案例庫不需要後端 API 或訪客帳號。

字型授權隨附在 `assets/fonts/`。介面使用專案 Noto Sans TC 的字元子集。擴充文案時可從專案根目錄重新產生：

```bash
find demo_web/lib -name '*.dart' -exec cat {} + | pyftsubset assets/fonts/NotoSansTC-VariableFont_wght.ttf --text-file=/dev/stdin --layout-features='*' --output-file=demo_web/assets/fonts/NotoSansTC.ttf
```
