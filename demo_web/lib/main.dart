import 'dart:async';
import 'dart:js_interop';

import 'package:flutter/gestures.dart';
import 'package:flutter_web_plugins/url_strategy.dart';
import 'package:material_ui/material_ui.dart';
import 'package:web/web.dart' as web;

import 'case_library.dart';
import 'design.dart';
import 'details.dart';
import 'monitor.dart';
import 'pipeline.dart';

void main() {
  // Workspace owns the two bookmarkable tabs. Dialogs use Flutter's Navigator.
  setUrlStrategy(null);
  WidgetsFlutterBinding.ensureInitialized().ensureSemantics();
  runApp(const DemoApp());
}

class DemoApp extends StatefulWidget {
  const DemoApp({super.key});
  @override
  State<DemoApp> createState() => _DemoAppState();
}

class _DemoAppState extends State<DemoApp> {
  bool en = false;
  @override
  void initState() {
    super.initState();
    try {
      en = web.window.localStorage.getItem('demo-language') == 'en';
    } catch (_) {}
  }

  void _language() {
    setState(() => en = !en);
    try {
      web.window.localStorage.setItem('demo-language', en ? 'en' : 'zh');
    } catch (_) {}
  }

  @override
  Widget build(BuildContext context) => MaterialApp(
    debugShowCheckedModeBanner: false,
    title: en ? 'Visionnaire · Site safety monitor' : 'Visionnaire · 工地安全監控',
    locale: en
        ? const Locale('en')
        : const Locale.fromSubtags(
            languageCode: 'zh',
            scriptCode: 'Hant',
            countryCode: 'TW',
          ),
    supportedLocales: const [
      Locale.fromSubtags(
        languageCode: 'zh',
        scriptCode: 'Hant',
        countryCode: 'TW',
      ),
      Locale('en'),
    ],
    localizationsDelegates: GlobalMaterialLocalizations.delegates,
    theme: ThemeData(
      useMaterial3: true,
      colorScheme: ColorScheme.fromSeed(seedColor: amber)
          .copyWith(primary: ink, surface: white),
      scaffoldBackgroundColor: paper,
      fontFamily: 'DM Sans',
      fontFamilyFallback: const ['Noto TC'],
      tooltipTheme: const TooltipThemeData(
        waitDuration: Duration(milliseconds: 400),
      ),
    ),
    scrollBehavior: const MaterialScrollBehavior().copyWith(
      dragDevices: {
        PointerDeviceKind.touch,
        PointerDeviceKind.stylus,
        PointerDeviceKind.trackpad,
      },
    ),
    home: Workspace(en: en, changeLanguage: _language),
  );
}

class Workspace extends StatefulWidget {
  const Workspace({super.key, required this.en, required this.changeLanguage});
  final bool en;
  final VoidCallback changeLanguage;
  @override
  State<Workspace> createState() => _WorkspaceState();
}

class _WorkspaceState extends State<Workspace> {
  final scroll = ScrollController();
  late bool library;
  late final JSFunction hashListener;
  @override
  void initState() {
    super.initState();
    library = web.window.location.hash == '#cases';
    hashListener = ((web.Event _) => _syncPage()).toJS;
    web.window.addEventListener('hashchange', hashListener);
  }

  void _syncPage() {
    final next = web.window.location.hash == '#cases';
    if (mounted && next != library) {
      setState(() => library = next);
      if (scroll.hasClients) scroll.jumpTo(0);
    }
  }

  void _openPage(bool cases) {
    web.window.location.hash = cases ? 'cases' : 'overview';
    _syncPage();
  }

  @override
  void dispose() {
    web.window.removeEventListener('hashchange', hashListener);
    scroll.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final en = widget.en;
    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            _TopBar(
              en: en,
              library: library,
              changeLanguage: widget.changeLanguage,
              openPage: _openPage,
              about: () => showProjectDetail(context, en),
            ),
            Expanded(
              child: LayoutBuilder(
                builder: (context, viewport) {
                  final small = viewport.maxWidth < 700;
                  final side = small
                      ? 16.0
                      : viewport.maxWidth < 1050
                      ? 28.0
                      : 48.0;
                  return SingleChildScrollView(
                    controller: scroll,
                    child: Center(
                      child: ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 1510),
                        child: Padding(
                          padding: EdgeInsets.fromLTRB(
                            side,
                            small ? 23 : 30,
                            side,
                            20,
                          ),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              _Masthead(en: en, library: library),
                              SizedBox(height: small ? 18 : 24),
                              if (library)
                                CaseLibrary(en: en)
                              else ...[
                                LayoutBuilder(
                                  builder: (context, bounds) {
                                    if (bounds.maxWidth < 930 ||
                                        MediaQuery.textScalerOf(context)
                                                .scale(16) >
                                            20) {
                                      return Column(
                                        children: [
                                          Monitor(en: en),
                                          const SizedBox(height: 16),
                                          CasePreview(
                                            en: en,
                                            openLibrary: () => _openPage(true),
                                          ),
                                        ],
                                      );
                                    }
                                    final sidebar = (bounds.maxWidth * .31)
                                        .clamp(310.0, 415.0);
                                    final cameraWidth =
                                        bounds.maxWidth - sidebar - 20;
                                    return Row(
                                      crossAxisAlignment:
                                          CrossAxisAlignment.start,
                                      children: [
                                        Expanded(child: Monitor(en: en)),
                                        const SizedBox(width: 20),
                                        SizedBox(
                                          width: sidebar,
                                          child: CasePreview(
                                            en: en,
                                            openLibrary: () => _openPage(true),
                                            height: cameraWidth * 9 / 16 + 108,
                                          ),
                                        ),
                                      ],
                                    );
                                  },
                                ),
                                SizedBox(height: small ? 23 : 28),
                                Pipeline(en: en),
                              ],
                              SizedBox(height: small ? 22 : 28),
                              const Divider(height: 1, color: line),
                              Padding(
                                padding: const EdgeInsets.only(top: 13),
                                child: Wrap(
                                  alignment: WrapAlignment.spaceBetween,
                                  spacing: 10,
                                  runSpacing: 8,
                                  children: [
                                    Row(
                                      mainAxisSize: MainAxisSize.min,
                                      children: [
                                        const BrandMark(size: 19),
                                        const SizedBox(width: 8),
                                        Text(
                                          'Visionnaire',
                                          style: type(
                                            14,
                                            weight: FontWeight.w800,
                                          ),
                                        ),
                                        const SizedBox(width: 9),
                                        Text(
                                          en ? 'Public demo' : '公開展示站',
                                          style: type(12.5, color: muted),
                                        ),
                                      ],
                                    ),
                                    ActionArea(
                                      onTap: () =>
                                          openUrl('$repoUrl/blob/main/LICENSE'),
                                      label: 'AGPL-3.0',
                                      child: Text(
                                        'Construction Hazard Detection   /   AGPL-3.0',
                                        style: technical(12, spacing: .6),
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _Masthead extends StatelessWidget {
  const _Masthead({required this.en, required this.library});
  final bool en;
  final bool library;
  @override
  Widget build(BuildContext context) {
    final narrow = MediaQuery.sizeOf(context).width < 700;
    return Row(
      crossAxisAlignment: CrossAxisAlignment.center,
      children: [
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Kicker(library ? 'CASE LIBRARY' : 'MONITORING WORKSPACE'),
              const SizedBox(height: 6),
              Semantics(
                header: true,
                child: Text(
                  library
                      ? (en ? 'Case library' : '偵測案例庫')
                      : (en ? 'Site safety monitor' : '工地安全監控'),
                  style: type(
                    narrow ? 32 : 42,
                    weight: FontWeight.w800,
                    spacing: en ? -1.5 : 0,
                    height: 1.25,
                  ),
                ),
              ),
              const SizedBox(height: 6),
              Text(
                library
                    ? (en
                          ? 'Explore annotated images and the rules behind each warning.'
                          : '對照專案標註影像，檢視每一種警示的判斷依據。')
                    : (en
                          ? 'Inspect site imagery, explore detections and review safety evidence.'
                          : '檢視現場影像與 AI 辨識結果，探索工地安全事件。'),
                style: type(narrow ? 14 : 16, color: muted, height: 1.45),
              ),
            ],
          ),
        ),
        if (!narrow) const SizedBox(width: 15),
        if (!narrow) _LocalClock(en: en),
      ],
    );
  }
}

class _LocalClock extends StatefulWidget {
  const _LocalClock({required this.en});
  final bool en;
  @override
  State<_LocalClock> createState() => _LocalClockState();
}

class _LocalClockState extends State<_LocalClock> {
  late final Timer ticker;
  @override
  void initState() {
    super.initState();
    ticker = Timer.periodic(
      const Duration(seconds: 15),
      (_) => setState(() {}),
    );
  }

  @override
  void dispose() {
    ticker.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) =>
      ClockReadout(now: DateTime.now(), en: widget.en);
}

class _TopBar extends StatelessWidget {
  const _TopBar({
    required this.en,
    required this.library,
    required this.changeLanguage,
    required this.openPage,
    required this.about,
  });
  final bool en, library;
  final VoidCallback changeLanguage, about;
  final ValueChanged<bool> openPage;
  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, bounds) {
        final mobile = bounds.maxWidth < 820;
        final side = bounds.maxWidth < 700
            ? 16.0
            : bounds.maxWidth < 1050
            ? 28.0
            : 48.0;
        return Container(
          width: double.infinity,
          decoration: const BoxDecoration(
            color: white,
            border: Border(bottom: BorderSide(color: line)),
          ),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 1510),
              child: Padding(
                padding: EdgeInsets.symmetric(horizontal: side),
                child: Column(
                  children: [
                    SizedBox(
                      height: mobile ? 57 : 68,
                      child: Row(
                        children: [
                          ActionArea(
                            label: en
                                ? 'Visionnaire overview'
                                : 'Visionnaire 監控總覽',
                            onTap: () => openPage(false),
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                BrandMark(size: mobile ? 33 : 38),
                                const SizedBox(width: 9),
                                Text(
                                  'Visionnaire',
                                  style: type(
                                    mobile ? 22 : 24,
                                    weight: FontWeight.w800,
                                    spacing: -.9,
                                  ),
                                ),
                              ],
                            ),
                          ),
                          if (!mobile) ...[
                            const SizedBox(width: 11),
                            Container(
                              decoration: surface(color: paper, radius: 4),
                              padding: const EdgeInsets.fromLTRB(5, 2, 5, 3),
                              child: Text(
                                'DEMO',
                                style: technical(11, color: muted, spacing: 1),
                              ),
                            ),
                          ],
                          if (!mobile) ...[
                            const SizedBox(width: 28),
                            Expanded(child: _nav()),
                          ] else
                            const Spacer(),
                          ActionArea(
                            onTap: changeLanguage,
                            label: en ? '切換為繁體中文' : 'Switch to English',
                            child: Padding(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 8,
                                vertical: 9,
                              ),
                              child: Row(
                                children: [
                                  const Icon(
                                    Icons.language,
                                    size: 17,
                                    color: ink,
                                  ),
                                  const SizedBox(width: 5),
                                  Text(
                                    en ? '繁中' : 'EN',
                                    style: type(14, weight: FontWeight.w700),
                                  ),
                                ],
                              ),
                            ),
                          ),
                          const SizedBox(width: 9),
                          Container(width: 1, height: 21, color: line),
                          const SizedBox(width: 9),
                          ActionArea(
                            onTap: () => openUrl(repoUrl),
                            label: 'GitHub',
                            child: Padding(
                              padding: const EdgeInsets.symmetric(
                                vertical: 8,
                                horizontal: 5,
                              ),
                              child: Row(
                                children: [
                                  const Icon(
                                    Icons.code_rounded,
                                    size: 20,
                                    color: ink,
                                  ),
                                  if (bounds.maxWidth > 359) ...[
                                    const SizedBox(width: 5),
                                    Text(
                                      'GitHub',
                                      style: type(14, weight: FontWeight.w700),
                                    ),
                                  ],
                                ],
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                    if (mobile)
                      SizedBox(
                        height: 40,
                        child: _nav(even: true, icons: bounds.maxWidth >= 360),
                      ),
                  ],
                ),
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _nav({bool even = false, bool icons = true}) {
    final items = [
      (
        en ? 'Overview' : '監控總覽',
        Icons.dashboard_outlined,
        !library,
        () => openPage(false),
      ),
      (
        en ? 'Case library' : '偵測案例',
        Icons.photo_library_outlined,
        library,
        () => openPage(true),
      ),
      (en ? 'Project' : '專案資訊', Icons.info_outline_rounded, false, about),
    ];
    final buttons = <Widget>[];
    for (final (label, icon, active, action) in items) {
      final tab = ActionArea(
        radius: 0,
        selected: active,
        onTap: action,
        child: Container(
          padding: EdgeInsets.symmetric(horizontal: even ? 2 : 14),
          decoration: BoxDecoration(
            border: Border(
              bottom: BorderSide(
                color: active ? amber : Colors.transparent,
                width: 3,
              ),
            ),
          ),
          alignment: Alignment.center,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              if (icons) ...[
                Icon(icon, color: active ? ink : muted, size: 16),
                const SizedBox(width: 6),
              ],
              Text(
                label,
                style: type(
                  14,
                  weight: active ? FontWeight.w700 : FontWeight.w500,
                  color: active ? ink : muted,
                ),
              ),
            ],
          ),
        ),
      );
      buttons.add(even ? Expanded(child: tab) : tab);
    }
    return Row(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: buttons,
    );
  }
}
