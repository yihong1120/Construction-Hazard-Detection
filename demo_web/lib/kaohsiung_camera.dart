import 'package:flutter/foundation.dart';
import 'package:flutter/rendering.dart' show PlatformViewHitTestBehavior;
import 'package:flutter/widgets.dart';

import 'src/camera_stub.dart'
    if (dart.library.js_interop) 'src/camera_web.dart';

enum CameraConnection { connecting, live, unavailable }

/// Displays the public Kaohsiung test camera. Removing it stops the stream.
class KaohsiungCamera extends StatefulWidget {
  const KaohsiungCamera({
    super.key,
    required this.onConnectionChanged,
    this.fit = BoxFit.cover,
  });

  final ValueChanged<CameraConnection> onConnectionChanged;
  final BoxFit fit;

  @override
  State<KaohsiungCamera> createState() => _KaohsiungCameraState();
}

class _KaohsiungCameraState extends State<KaohsiungCamera> {
  VoidCallback? _stop;
  CameraConnection? _lastStatus;

  void _report(CameraConnection status) {
    if (!mounted || _lastStatus == status) return;
    _lastStatus = status;
    widget.onConnectionChanged(status);
  }

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_lastStatus == null) {
        _report(
          kIsWeb ? CameraConnection.connecting : CameraConnection.unavailable,
        );
      }
    });
  }

  void _attach(Object host) {
    if (!mounted) return;
    _stop?.call();
    _stop = mountKaohsiungCamera(host, widget.fit, (playing) {
      _report(playing ? CameraConnection.live : CameraConnection.unavailable);
    });
  }

  @override
  void dispose() {
    _stop?.call();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!kIsWeb) return const SizedBox.expand();
    return HtmlElementView.fromTagName(
      key: ValueKey(widget.fit),
      tagName: 'div',
      hitTestBehavior: PlatformViewHitTestBehavior.transparent,
      onElementCreated: _attach,
    );
  }
}
