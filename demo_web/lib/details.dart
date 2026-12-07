import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import 'design.dart'
    show
        amber,
        caseFiles,
        caseTitleEn,
        caseTitleZh,
        ink,
        line,
        muted,
        openUrl,
        paper,
        repoUrl;

typedef _CaseCopy = ({String evidence, String rule, String review});

const _zh = <_CaseCopy>[
  (
    evidence: '畫面右側的紅框標出系統判定未穿反光背心的人員。',
    rule: '系統辨識人員與防護裝備，並以紅框及文字提示缺少反光背心的人員。',
    review: '放大人員所在位置，確認背心是否被身體姿勢、其他人員或物件遮擋。',
  ),
  (
    evidence: '高空作業車與鄰近人員的辨識框顯示在同一張影像上。',
    rule: '系統依人員與機具在影像中的相對位置，判斷是否觸發距離警示。',
    review: '比對作業車、人員與通道的位置，並由現場人員確認實際間距。',
  ),
  (
    evidence: '粉紅色區域顯示交通錐圈出的範圍，區內的人員觸發警示。',
    rule: '系統使用 HDBSCAN 將交通錐座標分群並建立區域，再判斷人員辨識框中心是否落在區內。',
    review: '檢查標示範圍是否符合現場管制區，並確認區內人員的作業許可。',
  ),
];

const _en = <_CaseCopy>[
  (
    evidence: 'The red box at the right marks a worker flagged for a missing safety vest.',
    rule: 'The system detects people and protective equipment, then marks a missing vest with a red box and a warning.',
    review: 'Inspect the worker to see whether their posture, another worker or nearby equipment obscures the vest.',
  ),
  (
    evidence:
        'The image shows the detected boom lift and the worker next to it.',
    rule: 'The system compares the positions of a worker and a machine in the image to check the proximity rule.',
    review: 'Locate the worker, lift and access route in the image. A site supervisor can confirm the actual clearance.',
  ),
  (
    evidence: 'The pink overlay follows the traffic-cone boundary. A worker inside the area triggered the warning.',
    rule: 'HDBSCAN groups traffic-cone coordinates into zones. The rule checks whether the centre of a worker’s bounding box falls inside one.',
    review: 'Check the highlighted boundary against the site plan and confirm whether the worker has permission to enter.',
  ),
];

Future<void> showCaseDetail(BuildContext context, int index, bool en) {
  final copy = (en ? _en : _zh)[index];
  final title = (en ? caseTitleEn : caseTitleZh)[index];
  final asset = 'assets/cases/${caseFiles[index]}.webp';
  return showDialog<void>(
    context: context,
    builder: (context) => _DetailDialog(
      title: title,
      en: en,
      body: [
        InkWell(
          onTap: () => _openImage(context, asset, title, copy.evidence, en),
          borderRadius: BorderRadius.circular(8),
          child: Semantics(
            button: true,
            label: en
                ? 'Enlarge case image. ${copy.evidence}'
                : '放大案例影像。${copy.evidence}',
            excludeSemantics: true,
            child: Stack(
              children: [
                Container(
                  width: double.infinity,
                  height: math.min(
                    300.0,
                    MediaQuery.sizeOf(context).height * .38,
                  ),
                  decoration: BoxDecoration(
                    color: ink,
                    borderRadius: BorderRadius.circular(8),
                  ),
                  clipBehavior: Clip.antiAlias,
                  child: Image.asset(asset, fit: BoxFit.contain),
                ),
                Positioned(
                  right: 10,
                  bottom: 10,
                  child: DecoratedBox(
                    decoration: BoxDecoration(
                      color: Colors.black87,
                      borderRadius: BorderRadius.circular(6),
                    ),
                    child: const Padding(
                      padding: EdgeInsets.all(6),
                      child: Icon(
                        Icons.zoom_in_rounded,
                        color: Colors.white,
                        size: 20,
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 10),
        Text(
          copy.evidence,
          style: const TextStyle(fontSize: 14, height: 1.6, color: muted),
        ),
        const SizedBox(height: 24),
        _TextSection(title: en ? 'Detection rule' : '偵測規則', text: copy.rule),
        const SizedBox(height: 16),
        _TextSection(title: en ? 'What to check' : '判讀重點', text: copy.review),
      ],
    ),
  );
}

Future<void> _openImage(
  BuildContext context,
  String asset,
  String title,
  String evidence,
  bool en,
) {
  return showDialog<void>(
    context: context,
    builder: (context) => Dialog.fullscreen(
      backgroundColor: ink,
      child: SafeArea(
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(20, 8, 12, 8),
              child: Row(
                children: [
                  Expanded(
                    child: Text(
                      title,
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 17,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  IconButton(
                    onPressed: () => Navigator.of(context).pop(),
                    tooltip: en ? 'Close image' : '關閉影像',
                    icon: const Icon(Icons.close, color: Colors.white),
                  ),
                ],
              ),
            ),
            Expanded(
              child: InteractiveViewer(
                maxScale: 5,
                child: SizedBox.expand(
                  child: Image.asset(
                    asset,
                    fit: BoxFit.contain,
                    semanticLabel: evidence,
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    ),
  );
}

Future<void> showProjectDetail(BuildContext context, bool en) {
  return showDialog<void>(
    context: context,
    builder: (context) => _DetailDialog(
      title: en ? 'About the project' : '關於專案',
      en: en,
      body: [
        _TextSection(
          title: 'Construction Hazard Detection',
          text: en
              ? 'This open-source project uses YOLO to detect people, protective equipment and machinery in site-camera footage. Its rules check for missing equipment, close approaches and entry into restricted areas.'
              : '這個開源專案以 YOLO 辨識工地影像中的人員、防護裝備與機具，並依規則標記裝備缺漏、人機過近及闖入管制區等情況。',
        ),
        const SizedBox(height: 12),
        _SourceLink(
          label: en ? 'Source code and documentation' : '原始碼與專案文件',
          detail: 'GitHub · AGPL-3.0',
          url: repoUrl,
        ),
        const SizedBox(height: 24),
        _TextSection(
          title: en ? 'Design references' : '設計參考',
          text: en
              ? 'The camera view follows Frigate’s live-monitoring workflow. The case library follows viAct’s practice of pairing a safety event with its supporting image.'
              : '攝影機檢視參考 Frigate 的直播監看流程。案例瀏覽借鏡 viAct 工地安全平台，讓每項警示都可對照現場影像。',
        ),
        const SizedBox(height: 12),
        const _SourceLink(
          label: 'Frigate',
          detail: 'Live View',
          url: 'https://docs.frigate.video/usage/live/',
        ),
        const SizedBox(height: 8),
        const _SourceLink(
          label: 'viAct',
          detail: 'Construction Video Surveillance System',
          url: 'https://www.viact.ai/construction/video-surveillance-system-vss-singapore',
        ),
      ],
    ),
  );
}

class _SourceLink extends StatelessWidget {
  const _SourceLink({
    required this.label,
    required this.detail,
    required this.url,
  });

  final String label;
  final String detail;
  final String url;

  @override
  Widget build(BuildContext context) {
    return Material(
      color: paper,
      shape: RoundedRectangleBorder(
        side: const BorderSide(color: line),
        borderRadius: BorderRadius.circular(8),
      ),
      clipBehavior: Clip.antiAlias,
      child: ListTile(
        title: Text(
          label,
          style: const TextStyle(
            color: ink,
            fontSize: 15,
            fontWeight: FontWeight.w700,
          ),
        ),
        subtitle: Text(
          detail,
          style: const TextStyle(color: muted, fontSize: 13),
        ),
        trailing: const Icon(Icons.open_in_new_rounded, size: 18, color: muted),
        onTap: () => openUrl(url),
      ),
    );
  }
}

class _TextSection extends StatelessWidget {
  const _TextSection({required this.title, required this.text});

  final String title;
  final String text;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Semantics(
          header: true,
          child: Text(
            title,
            style: const TextStyle(
              fontSize: 17,
              fontWeight: FontWeight.w700,
              color: ink,
            ),
          ),
        ),
        const SizedBox(height: 6),
        Text(
          text,
          style: const TextStyle(fontSize: 15, height: 1.65, color: muted),
        ),
      ],
    );
  }
}

class _DetailDialog extends StatelessWidget {
  const _DetailDialog({
    required this.title,
    required this.en,
    required this.body,
  });

  final String title;
  final bool en;
  final List<Widget> body;

  @override
  Widget build(BuildContext context) {
    final narrow = MediaQuery.sizeOf(context).width < 560;
    final padding = narrow ? 16.0 : 24.0;
    return Dialog(
      backgroundColor: Colors.white,
      insetPadding: EdgeInsets.symmetric(
        horizontal: narrow ? 12 : 32,
        vertical: narrow ? 16 : 24,
      ),
      constraints: const BoxConstraints(maxWidth: 690),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      clipBehavior: Clip.antiAlias,
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            padding: EdgeInsets.fromLTRB(padding, 12, 8, 12),
            color: paper,
            child: Row(
              children: [
                Container(width: 4, height: 24, color: amber),
                const SizedBox(width: 12),
                Expanded(
                  child: Semantics(
                    header: true,
                    namesRoute: true,
                    child: Text(
                      title,
                      style: const TextStyle(
                        fontSize: 20,
                        fontWeight: FontWeight.w800,
                        color: ink,
                      ),
                    ),
                  ),
                ),
                IconButton(
                  tooltip: en ? 'Close' : '關閉',
                  onPressed: () => Navigator.of(context).pop(),
                  icon: const Icon(Icons.close_rounded, color: ink),
                ),
              ],
            ),
          ),
          const Divider(height: 1, thickness: 1, color: line),
          Flexible(
            child: SingleChildScrollView(
              padding: EdgeInsets.all(padding),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: body,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
