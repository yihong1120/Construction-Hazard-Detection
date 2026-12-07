import 'dart:async';
import 'dart:js_interop';

import 'package:flutter/widgets.dart';
import 'package:web/web.dart' as web;

// C000347 (Jiuru 2nd Rd / Songjiang Rd), listed by the Kaohsiung
// Transportation Bureau at https://traffic.tbkc.gov.tw/api/cctvs .
const _stream = 'https://cctv1.itc.tbkc.gov.tw/6e559e58/';

VoidCallback mountKaohsiungCamera(
  Object element,
  BoxFit fit,
  ValueChanged<bool> onPlaying,
) {
  final camera = _MjpegCamera(element as web.HTMLDivElement, fit, onPlaying);
  camera.start();
  return camera.dispose;
}

class _MjpegCamera {
  _MjpegCamera(this.host, this.fit, this.onPlaying);

  final web.HTMLDivElement host;
  final BoxFit fit;
  final ValueChanged<bool> onPlaying;

  web.HTMLImageElement? _active;
  web.HTMLImageElement? _pending;
  Timer? _deadline;
  Timer? _renew;
  bool _closed = false;

  void start() {
    final image = web.HTMLImageElement()
      ..alt = '高雄市政府交通局 · 九如二路與松江路即時路況'
      ..draggable = false
      ..referrerPolicy = 'no-referrer';
    host.style
      ..width = '100%'
      ..height = '100%'
      ..overflow = 'hidden'
      ..pointerEvents = 'none';
    image.style
      ..width = '100%'
      ..height = '100%'
      ..display = 'block'
      ..objectFit = switch (fit) {
        BoxFit.fill => 'fill',
        BoxFit.cover => 'cover',
        BoxFit.none => 'none',
        BoxFit.scaleDown => 'scale-down',
        _ => 'contain',
      };

    _pending = image;
    image.onload = ((web.Event _) {
      if (_closed || _pending != image || image.naturalWidth == 0) return;
      _deadline?.cancel();
      final previous = _active;
      host.replaceChildren(image);
      _active = image;
      _pending = null;
      _release(previous);
      onPlaying(true);

      // An MJPEG <img> emits one load event even while frames are advancing.
      // Renew in the background so a stalled upstream cannot look live forever.
      if (!_closed) _renew = Timer(const Duration(seconds: 25), start);
    }).toJS;
    image.onerror = ((web.Event _) {
      if (!_closed && (_pending == image || _active == image)) _fail();
    }).toJS;

    _deadline = Timer(const Duration(seconds: 10), _fail);
    // Distinct request URLs prevent the browser from reusing the old response.
    image.src = '$_stream?view=${DateTime.now().microsecondsSinceEpoch}';
  }

  void _fail() {
    if (_closed) return;
    dispose();
    onPlaying(false);
  }

  static void _release(web.HTMLImageElement? image) {
    if (image == null) return;
    image.onload = null;
    image.onerror = null;
    image.removeAttribute('src');
    image.remove();
  }

  void dispose() {
    _closed = true;
    _deadline?.cancel();
    _renew?.cancel();
    _release(_pending);
    _release(_active);
    _pending = null;
    _active = null;
  }
}
