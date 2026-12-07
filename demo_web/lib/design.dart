import 'package:material_ui/material_ui.dart';
import 'package:web/web.dart' as web;

const ink = Color(0xff192422);
const charcoal = Color(0xff202b29);
const muted = Color(0xff596760);
const line = Color(0xffd8ded7);
const paper = Color(0xfff7f8f4);
const amber = Color(0xfff5ad28);
const amberInk = Color(0xff956000);
const white = Colors.white;
const repoUrl = 'https://github.com/yihong1120/Construction-Hazard-Detection';

void openUrl(String url) =>
    web.window.open(url, '_blank', 'noopener,noreferrer');

TextStyle type(
  double size, {
  FontWeight weight = FontWeight.w500,
  Color color = ink,
  double spacing = 0,
  double height = 1.35,
}) => TextStyle(
  fontFamily: 'DM Sans',
  fontFamilyFallback: const ['Noto TC'],
  fontSize: size,
  fontWeight: weight,
  color: color,
  letterSpacing: spacing,
  height: height,
);

TextStyle technical(double size, {Color color = muted, double spacing = 1.3}) =>
    TextStyle(
      fontFamily: 'Barlow Semi Condensed',
      fontFamilyFallback: const ['Noto TC'],
      fontSize: size,
      fontWeight: FontWeight.w600,
      color: color,
      letterSpacing: spacing,
      height: 1.18,
    );

BoxDecoration surface({
  Color color = white,
  Color borderColor = line,
  double radius = 12,
}) => BoxDecoration(
  color: color,
  borderRadius: BorderRadius.circular(radius),
  border: Border.all(color: borderColor),
);

class ActionArea extends StatelessWidget {
  const ActionArea({
    super.key,
    required this.child,
    required this.onTap,
    this.label,
    this.radius = 6,
    this.background,
    this.selected,
  });
  final Widget child;
  final VoidCallback onTap;
  final String? label;
  final double radius;
  final Color? background;
  final bool? selected;
  @override
  Widget build(BuildContext context) => Semantics(
    button: true,
    selected: selected,
    label: label,
    excludeSemantics: label != null,
    onTap: label != null ? onTap : null,
    child: Material(
      type: background == null
          ? MaterialType.transparency
          : MaterialType.canvas,
      color: background,
      borderRadius: BorderRadius.circular(radius),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(radius),
        hoverColor: amber.withValues(alpha: .13),
        focusColor: amber.withValues(alpha: .24),
        child: child,
      ),
    ),
  );
}

class BrandMark extends StatelessWidget {
  const BrandMark({super.key, this.size = 40});
  final double size;
  @override
  Widget build(BuildContext context) => Container(
    width: size,
    height: size,
    decoration: BoxDecoration(
      color: amber,
      borderRadius: BorderRadius.circular(size * .225),
    ),
    child: CustomPaint(painter: _MarkPainter()),
  );
}

class _MarkPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    canvas.scale(size.width / 40);
    final p = Paint()
      ..color = ink
      ..style = PaintingStyle.stroke
      ..strokeJoin = StrokeJoin.round
      ..strokeWidth = 3;
    canvas.drawPath(
      Path()
        ..moveTo(8, 16)
        ..lineTo(8, 11)
        ..lineTo(14, 11)
        ..moveTo(26, 11)
        ..lineTo(32, 11)
        ..lineTo(32, 16)
        ..moveTo(32, 24)
        ..lineTo(32, 29)
        ..lineTo(26, 29)
        ..moveTo(14, 29)
        ..lineTo(8, 29)
        ..lineTo(8, 24)
        ..moveTo(12, 16)
        ..lineTo(20, 26)
        ..lineTo(28, 14),
      p,
    );
  }

  @override
  bool shouldRepaint(_MarkPainter oldDelegate) => false;
}

class Kicker extends StatelessWidget {
  const Kicker(this.text, {super.key});
  final String text;
  @override
  Widget build(BuildContext context) => Row(
    mainAxisSize: MainAxisSize.min,
    children: [
      Container(width: 18, height: 3, color: amber),
      const SizedBox(width: 8),
      Text(text, style: technical(12.5, color: muted, spacing: 1.6)),
    ],
  );
}

const caseFiles = ['vest', 'proximity', 'zone'];
const caseTitleZh = ['未穿反光背心', '人員靠近機具', '人員進入管制區'];
const caseTitleEn = [
  'Missing safety vest',
  'Worker near machinery',
  'Restricted zone entry',
];
const caseGroupZh = ['個人防護', '人機距離', '管制區域'];
const caseGroupEn = ['PPE', 'Proximity', 'Zone entry'];
const caseColors = [Color(0xff895c02), Color(0xff8f5137), Color(0xff3a6863)];
const caseTints = [Color(0xfffaf0cc), Color(0xfffbebe1), Color(0xffe2eeea)];

class CaseTag extends StatelessWidget {
  const CaseTag(this.index, this.en, {super.key});
  final int index;
  final bool en;
  @override
  Widget build(BuildContext context) => Container(
    padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 3),
    decoration: BoxDecoration(
      color: caseTints[index],
      borderRadius: BorderRadius.circular(4),
    ),
    child: Text(
      (en ? caseGroupEn : caseGroupZh)[index],
      style: type(
        12,
        color: caseColors[index],
        weight: FontWeight.w700,
        height: 1.2,
      ),
    ),
  );
}

class ClockReadout extends StatelessWidget {
  const ClockReadout({super.key, required this.now, required this.en});
  final DateTime now;
  final bool en;
  static String pair(int n) => n.toString().padLeft(2, '0');
  @override
  Widget build(BuildContext context) {
    final t = now.toUtc().add(const Duration(hours: 8));
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          width: 37,
          height: 37,
          alignment: Alignment.center,
          decoration: surface(color: const Color(0xfff0f2eb), radius: 8),
          child: const Icon(Icons.schedule_outlined, size: 19, color: muted),
        ),
        const SizedBox(width: 10),
        Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              en ? 'TAIWAN TIME  /  UTC+8' : '台灣時間  /  UTC+8',
              style: type(12, weight: FontWeight.w600, color: muted),
            ),
            Text(
              '${t.year}.${pair(t.month)}.${pair(t.day)}   ${pair(t.hour)}:${pair(t.minute)}',
              style: technical(16, color: ink, spacing: .7),
            ),
          ],
        ),
      ],
    );
  }
}
