import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import 'design.dart';
import 'kaohsiung_camera.dart';

const _panel = Color(0xff202a29);
const _light = Color(0xffd2dbd6);

// YOLO26-L results on the bundled 1280 × 720 reference frame.
// Coordinates are normalized xyxy, in descending order of confidence.
const _detections = <({double score, Rect box})>[
  (score: .961023, box: Rect.fromLTRB(.024747, .535558, .396695, .921492)),
  (score: .950070, box: Rect.fromLTRB(.365961, .280094, .666779, .870371)),
  (score: .946150, box: Rect.fromLTRB(.641242, .210106, .844429, .404654)),
  (score: .945340, box: Rect.fromLTRB(.474907, .040024, .628308, .393875)),
  (score: .911007, box: Rect.fromLTRB(.429897, .282985, .505494, .390703)),
  (score: .853615, box: Rect.fromLTRB(.823063, .267057, .897218, .396275)),
];

class Monitor extends StatefulWidget {
  const Monitor({super.key, required this.en});
  final bool en;

  @override
  State<Monitor> createState() => _MonitorState();
}

class _MonitorState extends State<Monitor> {
  final _portal = OverlayPortalController();
  final _theaterFocus = FocusNode();
  final _expandFocus = FocusNode();
  // A single camera moves between the inline panel and theater.
  GlobalKey _camera = GlobalKey();
  bool _theater = false;
  bool _live = false;
  bool _boxes = true;
  int _threshold = 95;
  CameraConnection _connection = CameraConnection.connecting;

  String tr(String zh, String en) => widget.en ? en : zh;

  void _setMode(bool live) {
    if (_live == live) return;
    setState(() {
      _live = live;
      _connection = CameraConnection.connecting;
    });
  }

  void _toggleTheater() {
    setState(() => _theater = !_theater);
    if (_theater) {
      _portal.show();
    } else {
      _portal.hide();
    }
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) (_theater ? _theaterFocus : _expandFocus).requestFocus();
    });
  }

  void _retry() {
    setState(() {
      _connection = CameraConnection.connecting;
      _camera = GlobalKey();
    });
  }

  @override
  void dispose() {
    _theaterFocus.dispose();
    _expandFocus.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return OverlayPortal(
      controller: _portal,
      overlayChildBuilder: (_) => CallbackShortcuts(
        bindings: {
          const SingleActivator(LogicalKeyboardKey.escape): _toggleTheater,
        },
        child: FocusScope(
          child: Focus(
            focusNode: _theaterFocus,
            child: Semantics(
              scopesRoute: true,
              namesRoute: true,
              label: tr('放大影像', 'Expanded camera view'),
              child: Material(
                color: const Color(0xf2141b1a),
                child: SafeArea(
                  child: LayoutBuilder(
                    builder: (_, bounds) {
                      final width = math.min(
                        bounds.maxWidth - 24,
                        math.max(250.0, (bounds.maxHeight - 130) * 16 / 9),
                      );
                      return Center(
                        child: SingleChildScrollView(
                          child: SizedBox(width: width, child: _buildPanel()),
                        ),
                      );
                    },
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
      child: LayoutBuilder(
        builder: (_, bounds) => _theater
            ? SizedBox(height: bounds.maxWidth * 9 / 16 + 108)
            : _buildPanel(),
      ),
    );
  }

  Widget _buildPanel() => ClipRRect(
    borderRadius: BorderRadius.circular(12),
    child: ColoredBox(
      color: _panel,
      child: LayoutBuilder(
        builder: (_, bounds) {
          final width = bounds.maxWidth;
          return Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              _header(width),
              AspectRatio(aspectRatio: 16 / 9, child: _frame(width)),
              _toolbar(width),
            ],
          );
        },
      ),
    ),
  );

  Widget _header(double width) {
    final narrow = width < (widget.en ? 400 : 350);
    final title = Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        const Icon(Icons.videocam_outlined, color: amber, size: 21),
        if (width >= (widget.en ? 320 : 280)) ...[
          const SizedBox(width: 8),
          Flexible(
            child: Text(
              tr('現場影像', narrow ? 'Camera' : 'Camera monitor'),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: type(
                narrow ? 14 : 16,
                color: white,
                weight: FontWeight.w700,
              ),
            ),
          ),
        ],
      ],
    );
    final switcher = Container(
      padding: const EdgeInsets.all(3),
      decoration: BoxDecoration(
        color: const Color(0xff131d1b),
        borderRadius: BorderRadius.circular(7),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          _mode(false, tr('示範影格', narrow ? 'Sample' : 'Sample frame'), narrow),
          _mode(true, tr('高雄直播', 'Kaohsiung live'), narrow),
        ],
      ),
    );
    return Padding(
      padding: EdgeInsets.symmetric(horizontal: narrow ? 10 : 15),
      child: SizedBox(
        height: 54,
        child: Row(
          children: [
            Expanded(child: title),
            switcher,
          ],
        ),
      ),
    );
  }

  Widget _mode(bool live, String text, bool narrow) {
    final selected = live == _live;
    return ActionArea(
      label: text,
      selected: selected,
      onTap: () => _setMode(live),
      radius: 5,
      background: selected ? amber : null,
      child: Container(
        constraints: BoxConstraints(minHeight: narrow ? 35 : 37),
        alignment: Alignment.center,
        padding: EdgeInsets.symmetric(horizontal: narrow ? 8 : 13),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (live) ...[
              Icon(
                Icons.radio_button_checked,
                size: 11,
                color: selected ? ink : _light,
              ),
              const SizedBox(width: 4),
            ],
            Text(
              text,
              style: type(
                narrow ? 12 : 13,
                color: selected ? ink : white,
                weight: selected ? FontWeight.w700 : FontWeight.w600,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _frame(double width) {
    final inset = width < 420 ? 9.0 : 14.0;
    final liveReady = _live && _connection == CameraConnection.live;
    final showStatus = !_live || liveReady;
    return ColoredBox(
      color: const Color(0xff121b19),
      child: Stack(
        fit: StackFit.expand,
        children: [
          if (_live)
            KaohsiungCamera(
              key: _camera,
              fit: BoxFit.contain,
              onConnectionChanged: (state) {
                if (mounted && _live && _connection != state) {
                  setState(() => _connection = state);
                }
              },
            )
          else
            Image.asset(
              'assets/earthworks.jpg',
              fit: BoxFit.contain,
              semanticLabel: tr(
                '工地機具示範影格',
                'Construction machinery reference frame',
              ),
            ),
          if (!_live && _boxes)
            IgnorePointer(
              child: CustomPaint(painter: _DetectionPainter(_threshold)),
            ),
          if (showStatus) ...[
            IgnorePointer(child: CustomPaint(painter: _Brackets(inset - 5))),
            Positioned(
              left: inset + 3,
              top: inset + 3,
              child: _hudBadge(
                liveReady ? 'LIVE' : 'REFERENCE',
                liveReady ? const Color(0xff80dfac) : amber,
              ),
            ),
            Positioned(
              right: inset + 3,
              top: inset + 3,
              child: _hudBadge(_live ? 'C000347' : 'YOLO26-L', null),
            ),
          ],
          if (_live && !liveReady) Center(child: _status()),
        ],
      ),
    );
  }

  Widget _hudBadge(String text, Color? dot) => DecoratedBox(
    decoration: BoxDecoration(
      color: const Color(0xd91b2322),
      borderRadius: BorderRadius.circular(3),
    ),
    child: Padding(
      padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 4),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (dot != null) ...[
            Container(
              width: 6,
              height: 6,
              decoration: BoxDecoration(color: dot, shape: BoxShape.circle),
            ),
            const SizedBox(width: 5),
          ],
          Text(text, style: technical(11.5, color: white, spacing: 1.25)),
        ],
      ),
    ),
  );

  Widget _status() => Column(
    mainAxisSize: MainAxisSize.min,
    children: [
      if (_connection == CameraConnection.connecting)
        const SizedBox(
          width: 23,
          height: 23,
          child: CircularProgressIndicator(strokeWidth: 2, color: amber),
        )
      else
        const Icon(Icons.videocam_off_outlined, color: _light, size: 24),
      const SizedBox(height: 9),
      Text(
        _connection == CameraConnection.connecting
            ? tr('正在連線至高雄鏡頭…', 'Connecting to Kaohsiung…')
            : tr('暫時無法取得直播影像', 'The live feed is unavailable'),
        style: type(14, color: white),
      ),
      if (_connection == CameraConnection.unavailable) ...[
        const SizedBox(height: 7),
        TextButton.icon(
          onPressed: _retry,
          icon: const Icon(Icons.refresh, size: 16, color: amber),
          label: Text(tr('重新連線', 'Reconnect'), style: type(13, color: amber)),
        ),
      ],
    ],
  );

  Widget _toolbar(double width) {
    final shown = _detections.where((d) => d.score * 100 >= _threshold).length;
    final tight = width < 480;
    final label = tr('信心門檻', 'Confidence threshold');
    final boxesLabel = tr(
      _boxes ? '隱藏辨識框' : '顯示辨識框',
      _boxes ? 'Hide detections' : 'Show detections',
    );
    return Padding(
      padding: EdgeInsets.symmetric(horizontal: tight ? 8 : 14),
      child: SizedBox(
        height: 54,
        child: Row(
          children: [
            if (!_live) ...[
              const Icon(Icons.filter_center_focus, size: 17, color: amber),
              const SizedBox(width: 7),
              Expanded(
                child: Text(
                  tr('$shown 個偵測物件', '$shown detections'),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: type(13, color: white, weight: FontWeight.w600),
                ),
              ),
              PopupMenuButton<int>(
                tooltip: label,
                initialValue: _threshold,
                onSelected: (v) => setState(() => _threshold = v),
                itemBuilder: (_) => [
                  for (final value in [85, 90, 95])
                    CheckedPopupMenuItem<int>(
                      checked: _threshold == value,
                      value: value,
                      child: Text('$value%'),
                    ),
                ],
                child: Padding(
                  padding: const EdgeInsets.all(7),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      if (!tight) ...[
                        Text(
                          tr('信心門檻', 'Confidence'),
                          style: type(12, color: _light),
                        ),
                        const SizedBox(width: 7),
                      ],
                      Text(
                        '≥ $_threshold%',
                        style: technical(14, color: white, spacing: .3),
                      ),
                      const Icon(
                        Icons.keyboard_arrow_down,
                        size: 17,
                        color: _light,
                      ),
                    ],
                  ),
                ),
              ),
              _iconButton(
                boxesLabel,
                _boxes
                    ? Icons.visibility_outlined
                    : Icons.visibility_off_outlined,
                () => setState(() => _boxes = !_boxes),
                selected: _boxes,
              ),
            ] else ...[
              const Icon(Icons.location_on_outlined, color: amber, size: 17),
              const SizedBox(width: 6),
              Expanded(
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      tr('九如二路・松江路', 'Jiuru 2nd Rd · Songjiang Rd'),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: type(13, color: white, weight: FontWeight.w600),
                    ),
                    ActionArea(
                      onTap: () => openUrl('https://traffic.tbkc.gov.tw/'),
                      label: tr(
                        '影像來源：高雄市政府交通局，開啟來源網站',
                        'Open source: Kaohsiung Transportation Bureau',
                      ),
                      child: Text(
                        tr(
                          '影像來源：高雄市政府交通局 ↗',
                          'Source: Kaohsiung Transportation Bureau ↗',
                        ),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: type(11.5, color: _light),
                      ),
                    ),
                  ],
                ),
              ),
            ],
            Container(
              width: 1,
              height: 17,
              margin: const EdgeInsets.symmetric(horizontal: 5),
              color: const Color(0xff52605b),
            ),
            _iconButton(
              _theater
                  ? tr('關閉放大模式', 'Close expanded view')
                  : tr('放大影像', 'Expand camera'),
              _theater ? Icons.fullscreen_exit : Icons.fullscreen,
              _toggleTheater,
              focus: _theater ? null : _expandFocus,
            ),
          ],
        ),
      ),
    );
  }

  Widget _iconButton(
    String label,
    IconData icon,
    VoidCallback onPressed, {
    bool selected = false,
    FocusNode? focus,
  }) => IconButton(
    onPressed: onPressed,
    focusNode: focus,
    tooltip: label,
    visualDensity: VisualDensity.compact,
    constraints: const BoxConstraints(minWidth: 36, minHeight: 40),
    color: selected ? amber : _light,
    icon: Icon(icon, size: 21),
  );
}

class _DetectionPainter extends CustomPainter {
  const _DetectionPainter(this.threshold);
  final int threshold;

  @override
  void paint(Canvas canvas, Size size) {
    final stroke = Paint()
      ..color = amber
      ..strokeWidth = 1.45
      ..style = PaintingStyle.stroke;
    final tag = Paint()..color = const Color(0xf01d241f);
    final fontSize = size.width < 450 ? 9.0 : 12.0;
    for (final d in _detections.reversed) {
      if (d.score * 100 < threshold) continue;
      final box = Rect.fromLTRB(
        d.box.left * size.width,
        d.box.top * size.height,
        d.box.right * size.width,
        d.box.bottom * size.height,
      );
      canvas.drawRect(box, stroke);
      final text = TextPainter(
        text: TextSpan(
          text: 'MACHINERY  ${(d.score * 100).round()}%',
          style: technical(fontSize, color: amber, spacing: .64),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      final y = math.max(0.0, box.top - text.height - 5);
      final x = math.min(box.left, size.width - text.width - 9);
      canvas.drawRect(
        Rect.fromLTWH(x, y, text.width + 9, text.height + 5),
        tag,
      );
      text.paint(canvas, Offset(x + 4, y + 2));
    }
  }

  @override
  bool shouldRepaint(_DetectionPainter oldDelegate) =>
      threshold != oldDelegate.threshold;
}

class _Brackets extends CustomPainter {
  const _Brackets(this.inset);
  final double inset;

  @override
  void paint(Canvas canvas, Size size) {
    final brush = Paint()
      ..color = const Color(0xccffffff)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1;
    const arm = 9.0;
    for (final x in [inset, size.width - inset]) {
      for (final y in [inset, size.height - inset]) {
        final dx = x == inset ? arm : -arm;
        final dy = y == inset ? arm : -arm;
        canvas.drawPath(
          Path()
            ..moveTo(x + dx, y)
            ..lineTo(x, y)
            ..lineTo(x, y + dy),
          brush,
        );
      }
    }
  }

  @override
  bool shouldRepaint(_Brackets oldDelegate) => inset != oldDelegate.inset;
}
