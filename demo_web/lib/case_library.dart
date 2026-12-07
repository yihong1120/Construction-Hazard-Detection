import 'package:material_ui/material_ui.dart';

import 'design.dart';
import 'details.dart';

const _summariesZh = [
  '透過人員與裝備標註，檢視反光背心缺漏的警示。',
  '從作業車與人員的位置，檢視人機距離警示。',
  '以交通錐定義管制區，檢視進入範圍的人員。',
];
const _summariesEn = [
  'Inspect the worker and equipment labels behind a missing-vest warning.',
  'Compare the lift and worker positions that triggered a proximity warning.',
  'Review the cone boundary and the person detected inside it.',
];

class CasePreview extends StatelessWidget {
  const CasePreview({
    super.key,
    required this.en,
    required this.openLibrary,
    this.height,
  });
  final bool en;
  final VoidCallback openLibrary;
  final double? height;
  @override
  Widget build(BuildContext context) {
    final rows = List.generate(
      3,
      (i) => _PreviewRow(index: i, en: en, spacious: (height ?? 0) >= 465),
    );
    return Container(
      height: height,
      decoration: surface(),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(19, 18, 19, 16),
            child: Row(
              children: [
                Container(
                  width: 36,
                  height: 36,
                  alignment: Alignment.center,
                  decoration: BoxDecoration(
                    color: const Color(0xfff6efd9),
                    borderRadius: BorderRadius.circular(8),
                  ),
                  child: const Icon(
                    Icons.inventory_2_outlined,
                    size: 19,
                    color: Color(0xff775820),
                  ),
                ),
                const SizedBox(width: 11),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        en ? 'Case review' : '案例速覽',
                        style: type(20, weight: FontWeight.w800),
                      ),
                      Text(
                        'EVIDENCE LIBRARY',
                        style: technical(11.5, spacing: 1.25),
                      ),
                    ],
                  ),
                ),
                Text('03', style: technical(16, color: muted)),
              ],
            ),
          ),
          const Divider(height: 1, color: line),
          for (final (i, row) in rows.indexed) ...[
            if (height != null) Expanded(child: row) else row,
            if (i < 2)
              const Padding(
                padding: EdgeInsets.symmetric(horizontal: 18),
                child: Divider(height: 1, color: line),
              ),
          ],
          const Divider(height: 1, color: line),
          Padding(
            padding: const EdgeInsets.all(12),
            child: ActionArea(
              onTap: openLibrary,
              background: const Color(0xffedf0e9),
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  vertical: 10,
                  horizontal: 12,
                ),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    const Icon(Icons.grid_view_rounded, size: 16, color: ink),
                    const SizedBox(width: 8),
                    Text(
                      en ? 'Browse case library' : '瀏覽案例庫',
                      style: type(14, weight: FontWeight.w700),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _PreviewRow extends StatelessWidget {
  const _PreviewRow({
    required this.index,
    required this.en,
    required this.spacious,
  });
  final bool spacious;
  final int index;
  final bool en;
  @override
  Widget build(BuildContext context) {
    final title = (en ? caseTitleEn : caseTitleZh)[index];
    return ActionArea(
      radius: 0,
      onTap: () => showCaseDetail(context, index, en),
      label: title,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 9),
        child: Row(
          children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(5),
              child: Image.asset(
                'assets/cases/${caseFiles[index]}.webp',
                width: spacious ? 100 : 81,
                height: spacious ? 78 : 61,
                fit: BoxFit.cover,
                excludeFromSemantics: true,
              ),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  CaseTag(index, en),
                  const SizedBox(height: 5),
                  Text(
                    title,
                    style: type(16, weight: FontWeight.w700, height: 1.2),
                  ),
                  if (spacious) ...[
                    const SizedBox(height: 5),
                    Text(
                      (en
                          ? const [
                              'Worker and vest labels',
                              'Worker and lift positions',
                              'Traffic-cone boundary',
                            ]
                          : const ['人員與裝備標註', '作業車與人員位置', '交通錐與區域邊界'])[index],
                      style: type(13, color: muted, height: 1.3),
                    ),
                  ],
                ],
              ),
            ),
            const SizedBox(width: 3),
            const Icon(Icons.chevron_right_rounded, size: 18, color: muted),
          ],
        ),
      ),
    );
  }
}

class CaseLibrary extends StatefulWidget {
  const CaseLibrary({super.key, required this.en});
  final bool en;
  @override
  State<CaseLibrary> createState() => _CaseLibraryState();
}

class _CaseLibraryState extends State<CaseLibrary> {
  int? filter;
  @override
  Widget build(BuildContext context) {
    final en = widget.en;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Wrap(
          spacing: 6,
          runSpacing: 6,
          children: [
            for (final i in <int?>[null, 0, 1, 2])
              ActionArea(
                selected: filter == i,
                onTap: () => setState(() => filter = i),
                background: filter == i ? ink : white,
                child: Container(
                  decoration: surface(
                    color: Colors.transparent,
                    borderColor: filter == i ? ink : line,
                    radius: 6,
                  ),
                  padding: const EdgeInsets.symmetric(
                    horizontal: 14,
                    vertical: 10,
                  ),
                  child: Text(
                    i == null
                        ? (en ? 'All cases' : '全部案例')
                        : (en ? caseGroupEn : caseGroupZh)[i],
                    style: type(
                      14,
                      color: filter == i ? white : ink,
                      weight: FontWeight.w600,
                    ),
                  ),
                ),
              ),
          ],
        ),
        const SizedBox(height: 20),
        LayoutBuilder(
          builder: (context, bounds) {
            final cols = bounds.maxWidth >= 900
                ? 3
                : bounds.maxWidth >= 600
                ? 2
                : 1;
            final width = (bounds.maxWidth - 18 * (cols - 1)) / cols;
            return Wrap(
              spacing: 18,
              runSpacing: 16,
              children: [
                for (var i = 0; i < 3; i++)
                  if (filter == null || filter == i)
                    SizedBox(
                      width: width,
                      child: Container(
                        decoration: surface(),
                        clipBehavior: Clip.antiAlias,
                        child: ActionArea(
                          onTap: () => showCaseDetail(context, i, en),
                          label: (en ? caseTitleEn : caseTitleZh)[i],
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              AspectRatio(
                                aspectRatio: 1.8,
                                child: Image.asset(
                                  'assets/cases/${caseFiles[i]}.webp',
                                  fit: BoxFit.cover,
                                ),
                              ),
                              Padding(
                                padding: const EdgeInsets.all(18),
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    CaseTag(i, en),
                                    const SizedBox(height: 9),
                                    Text(
                                      (en ? caseTitleEn : caseTitleZh)[i],
                                      style: type(20, weight: FontWeight.w800),
                                    ),
                                    const SizedBox(height: 6),
                                    Text(
                                      (en ? _summariesEn : _summariesZh)[i],
                                      style: type(
                                        15,
                                        color: muted,
                                        height: 1.55,
                                      ),
                                    ),
                                    const SizedBox(height: 14),
                                    Row(
                                      children: [
                                        const Icon(
                                          Icons.zoom_in,
                                          size: 17,
                                          color: muted,
                                        ),
                                        const SizedBox(width: 7),
                                        Text(
                                          en ? 'Inspect evidence' : '檢視影像證據',
                                          style: type(
                                            13.5,
                                            weight: FontWeight.w700,
                                          ),
                                        ),
                                      ],
                                    ),
                                  ],
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
              ],
            );
          },
        ),
      ],
    );
  }
}
