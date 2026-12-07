import 'package:material_ui/material_ui.dart';

import 'design.dart';

class Pipeline extends StatelessWidget {
  const Pipeline({super.key, required this.en});
  final bool en;
  @override
  Widget build(BuildContext context) {
    final cards = List.generate(3, (i) => _Stage(i, en));
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Row(
          children: [
            Text(
              en ? 'Detection pipeline' : '辨識處理流程',
              style: type(23, weight: FontWeight.w800),
            ),
            const SizedBox(width: 12),
            if (!en) Text('PIPELINE', style: technical(12)),
            const SizedBox(width: 16),
            const Expanded(child: Divider(color: line)),
          ],
        ),
        const SizedBox(height: 15),
        LayoutBuilder(
          builder: (context, bounds) => bounds.maxWidth >= 850
              ? Row(
                  children: [
                    for (var i = 0; i < 3; i++) ...[
                      if (i > 0) const SizedBox(width: 14),
                      Expanded(child: cards[i]),
                    ],
                  ],
                )
              : Column(
                  children: [
                    for (final card in cards)
                      Padding(
                        padding: const EdgeInsets.only(bottom: 10),
                        child: card,
                      ),
                  ],
                ),
        ),
      ],
    );
  }
}

class _Stage extends StatelessWidget {
  const _Stage(this.i, this.en);
  final int i;
  final bool en;
  @override
  Widget build(BuildContext context) {
    final titles = en
        ? ['Capture', 'Detect', 'Assess risk']
        : ['影像擷取', '物件辨識', '風險判讀'];
    final subs = en
        ? [
            'Camera feeds and video files',
            'YOLO identifies site objects',
            'PPE, proximity and zone rules',
          ]
        : ['接收攝影機串流與影片影格', 'YOLO 辨識人員、機具與裝備', '評估防護裝備、距離與區域'];
    return Container(
      clipBehavior: Clip.antiAlias,
      decoration: surface(),
      child: Stack(
        children: [
          Positioned(
            right: -2,
            top: 0,
            bottom: 0,
            width: 102,
            child: CustomPaint(painter: _Schematic(i)),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(18, 17, 85, 19),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  ['01  /  CAPTURE', '02  /  INFERENCE', '03  /  ANALYSIS'][i],
                  style: technical(12, color: amberInk, spacing: 1.05),
                ),
                const SizedBox(height: 9),
                Text(titles[i], style: type(19, weight: FontWeight.w800)),
                const SizedBox(height: 4),
                Text(subs[i], style: type(13, color: muted)),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

// Technical sketches of the three stages, in a common 100 × 100 view box.
class _Schematic extends CustomPainter {
  const _Schematic(this.stage);
  final int stage;
  @override
  void paint(Canvas c, Size size) {
    final p = Paint()
      ..color = const Color(0xffdae1d7)
      ..strokeWidth = 1;
    for (double x = 5; x < size.width; x += 10) {
      for (double y = 5; y < size.height; y += 10) {
        c.drawCircle(Offset(x, y), .8, p);
      }
    }
    c.translate(0, (size.height - 100) / 2);
    final stroke = Paint()
      ..color = const Color(0xff6d7c72)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.7
      ..strokeJoin = StrokeJoin.round;
    final accent = Paint()
      ..color = const Color(0xfff3d793)
      ..style = PaintingStyle.fill;
    Path poly(List<Offset> points) => Path()..addPolygon(points, true);
    if (stage == 0) {
      final cam = poly(const [
        Offset(17, 37),
        Offset(65, 29),
        Offset(82, 42),
        Offset(35, 54),
      ]);
      c.drawPath(cam, accent);
      c.drawPath(cam, stroke);
      c.drawPath(
        Path()
          ..moveTo(21, 40)
          ..lineTo(26, 56)
          ..lineTo(38, 63)
          ..lineTo(78, 52)
          ..lineTo(80, 44)
          ..moveTo(34, 55)
          ..lineTo(38, 63)
          ..moveTo(55, 59)
          ..lineTo(57, 69)
          ..lineTo(76, 72)
          ..lineTo(77, 59)
          ..lineTo(83, 58)
          ..lineTo(83, 78)
          ..lineTo(54, 75)
          ..lineTo(49, 61),
        stroke,
      );
      c.drawLine(const Offset(42, 50), const Offset(60, 45), stroke);
    } else if (stage == 1) {
      c.drawCircle(const Offset(48, 40), 8, accent);
      c.drawCircle(const Offset(48, 40), 8, stroke);
      c.drawPath(
        Path()
          ..moveTo(32, 68)
          ..quadraticBezierTo(33, 49, 47, 51)
          ..quadraticBezierTo(63, 48, 65, 68)
          ..close(),
        stroke,
      );
      for (final (x, y, dx, dy) in [
        (21.0, 21.0, 1.0, 1.0),
        (77.0, 21.0, -1.0, 1.0),
        (21.0, 79.0, 1.0, -1.0),
        (77.0, 79.0, -1.0, -1.0),
      ]) {
        c.drawPath(
          Path()
            ..moveTo(x + 12 * dx, y)
            ..lineTo(x, y)
            ..lineTo(x, y + 12 * dy),
          stroke,
        );
      }
      c.drawLine(
        const Offset(12, 56),
        const Offset(82, 56),
        Paint()
          ..color = amber
          ..strokeWidth = 2,
      );
    } else {
      final shape = poly(const [
        Offset(12, 68),
        Offset(33, 43),
        Offset(77, 43),
        Offset(65, 69),
      ]);
      c.drawPath(shape, accent);
      c.drawPath(shape, stroke);
      for (final xy in const [
        Offset(16, 67),
        Offset(34, 44),
        Offset(75, 44),
        Offset(64, 68),
      ]) {
        c.drawPath(
          Path()
            ..moveTo(xy.dx - 4, xy.dy)
            ..lineTo(xy.dx, xy.dy - 11)
            ..lineTo(xy.dx + 4, xy.dy)
            ..close(),
          Paint()..color = paper,
        );
        c.drawPath(
          Path()
            ..moveTo(xy.dx - 4, xy.dy)
            ..lineTo(xy.dx, xy.dy - 11)
            ..lineTo(xy.dx + 4, xy.dy)
            ..close(),
          stroke,
        );
      }
    }
  }

  @override
  bool shouldRepaint(_Schematic oldDelegate) => oldDelegate.stage != stage;
}
