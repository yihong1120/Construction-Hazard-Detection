{{flutter_js}}
{{flutter_build_config}}
_flutter.loader.load({
  config: {canvasKitBaseUrl: new URL('canvaskit/', document.baseURI).href},
  onEntrypointLoaded: async (initializer) => {
    const engine = await initializer.initializeEngine();
    await engine.runApp();
    document.getElementById('loading')?.remove();
  }
});
