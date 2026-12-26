package dev.thatredox.chunkynative.opencl;

import dev.thatredox.chunkynative.opencl.context.ContextManager;
import dev.thatredox.chunkynative.opencl.renderer.OpenClPathTracingRenderer;
import dev.thatredox.chunkynative.opencl.renderer.OpenClPreviewRenderer;
import dev.thatredox.chunkynative.opencl.renderer.map.GpuMapRenderer;
import dev.thatredox.chunkynative.opencl.tonemap.ChunkyImposterGpuPostProcessingFilter;
import dev.thatredox.chunkynative.opencl.tonemap.HableToneMappingImposterGpuPostprocessingFilter;
import dev.thatredox.chunkynative.opencl.tonemap.UE4ToneMappingImposterGpuPostprocessingFilter;
import dev.thatredox.chunkynative.opencl.ui.ChunkyClTab;
import dev.thatredox.chunkynative.opencl.ui.EmissiveTab;
import dev.thatredox.chunkynative.opencl.ui.OpenClSettingsLocker;
import se.llbit.chunky.Plugin;
import se.llbit.chunky.main.Chunky;
import se.llbit.chunky.renderer.scene.SceneFactory;
import se.llbit.chunky.renderer.DefaultRenderManager;
import se.llbit.chunky.main.ChunkyOptions;
import se.llbit.chunky.model.BlockModel;
import se.llbit.chunky.renderer.postprocessing.HableToneMappingFilter;
import se.llbit.chunky.renderer.postprocessing.PostProcessingFilters;
import se.llbit.chunky.renderer.postprocessing.UE4ToneMappingFilter;
import se.llbit.chunky.ui.ChunkyFx;
import se.llbit.chunky.ui.render.RenderControlsTab;
import se.llbit.chunky.ui.render.RenderControlsTabTransformer;
import se.llbit.log.Log;

import javax.swing.*;
import java.awt.*;
import java.util.ArrayList;
import java.util.List;
import java.util.Timer;
import java.util.TimerTask;

/**
 * This plugin changes the Chunky path tracing renderer to a gpu based path tracer.
 */
public class ChunkyCl implements Plugin {
    @Override
    public void attach(Chunky chunky) {
        // Check if we have block models
        try {
            Class<?> test = BlockModel.class;
        } catch (NoClassDefFoundError e) {
            Log.error("ChunkyCL requires Chunky 2.5.0. Could not load block models.", e);
            return;
        }

        // Install the modded-sign crash fix before OpenCL setup: scene loading
        // crashes on malformed sign NBT regardless of which renderer is used,
        // so this must also be active on the CPU-fallback path below.
        dev.thatredox.chunkynative.compat.SignBlockCompat.install(chunky);

        // Verify the OpenCL native library is loadable before registering renderers.
        try {
            Class.forName("org.jocl.CL");
        } catch (UnsatisfiedLinkError | ClassNotFoundException e) {
            Log.error("Failed to load ChunkyCL. Could not load OpenCL native library.", e);
            return;
        }

        // Compile OpenCL kernels before the UI launches.
        // A Swing dialog with an indeterminate progress bar is shown while
        // compilation runs on a background thread.  attach() blocks until
        // the context is ready so the renderers never have to wait.
        if (!compileWithProgressDialog()) {
            Log.error("ChunkyCL disabled: OpenCL initialization failed; falling back to the built-in CPU renderer. Use the OpenCL tab to select a different device (takes effect on restart).");
            // Still register the OpenCL tab so the device selector remains
            // available to change the persisted clDevice setting.
            RenderControlsTabTransformer prevT = chunky.getRenderControlsTabTransformer();
            chunky.setRenderControlsTabTransformer(tabs -> {
                List<RenderControlsTab> transformed = new ArrayList<>(prevT.apply(tabs));
                transformed.add(new ChunkyClTab(chunky.getSceneManager().getScene()));
                return transformed;
            });
            return;
        }

        Chunky.addRenderer(new OpenClPathTracingRenderer());
        Chunky.addPreviewRenderer(new OpenClPreviewRenderer());

        // Make OpenCL renderer the default for new scenes and set current scene to use it
        chunky.setSceneFactory(new SceneFactory() {
            @Override public se.llbit.chunky.renderer.scene.Scene newScene() {
                se.llbit.chunky.renderer.scene.Scene s = new se.llbit.chunky.renderer.scene.Scene();
                s.setRenderer("ChunkyClRenderer");
                s.setPreviewRenderer("ChunkyClPreviewRenderer");
                return s;
            }

            @Override public se.llbit.chunky.renderer.scene.Scene copyScene(se.llbit.chunky.renderer.scene.Scene scene) {
                se.llbit.chunky.renderer.scene.Scene s = new se.llbit.chunky.renderer.scene.Scene(scene);
                s.setRenderer("ChunkyClRenderer");
                s.setPreviewRenderer("ChunkyClPreviewRenderer");
                return s;
            }
        });

        // Update current scene to use OpenCL renderers if available
        try {
            se.llbit.chunky.renderer.scene.Scene current = chunky.getSceneManager().getScene();
            current.setRenderer("ChunkyClRenderer");
            current.setPreviewRenderer("ChunkyClPreviewRenderer");
            try {
                // Force a redraw so the preview uses the newly selected preview renderer immediately
                Object rm = chunky.getRenderController().getRenderManager();
                if (rm instanceof DefaultRenderManager) {
                    ((DefaultRenderManager) rm).redrawScreen();
                }
            } catch (Exception ignored) {}
        } catch (Exception ignored) {}

        RenderControlsTabTransformer prev = chunky.getRenderControlsTabTransformer();
        chunky.setRenderControlsTabTransformer(tabs -> {
            // First, call the previous transformer (this allows other plugins to work).
            List<RenderControlsTab> transformed = new ArrayList<>(prev.apply(tabs));

            // Wrap existing Lighting / Advanced tabs to lock unsupported settings
            // when the OpenCL renderer is active
            transformed = new ArrayList<>(OpenClSettingsLocker.wrapTabs(transformed));

            // Add the new tabs
            transformed.add(new ChunkyClTab(chunky.getSceneManager().getScene()));
            transformed.add(new EmissiveTab(chunky.getSceneManager().getScene()));

            return transformed;
        });

        addImposterFilter("NONE", ChunkyImposterGpuPostProcessingFilter.Filter.NONE);
        addImposterFilter("GAMMA", ChunkyImposterGpuPostProcessingFilter.Filter.GAMMA);
        addImposterFilter("TONEMAP1", ChunkyImposterGpuPostProcessingFilter.Filter.TONEMAP1);
        addImposterFilter("TONEMAP2", ChunkyImposterGpuPostProcessingFilter.Filter.ACES);

        // HABLE (TONEMAP3) uses a dedicated kernel so user-configurable Hable
        // parameters (shoulder/linear/toe/whitepoint) are honored, not hardcoded.
        PostProcessingFilters.getPostProcessingFilterFromId("TONEMAP3").ifPresent(filter ->
                PostProcessingFilters.addPostProcessingFilter(new HableToneMappingImposterGpuPostprocessingFilter((HableToneMappingFilter) filter)));

        PostProcessingFilters.getPostProcessingFilterFromId("UE4_FILMIC").ifPresent(filter ->
                PostProcessingFilters.addPostProcessingFilter(new UE4ToneMappingImposterGpuPostprocessingFilter((UE4ToneMappingFilter) filter)));

        // Install GPU-accelerated 2D map renderer (replaces CPU nearest-neighbour upscaling)
        try {
            GpuMapRenderer.install(chunky);
        } catch (Exception e) {
            Log.warn("ChunkyCL: Could not install GPU map renderer", e);
        }
    }

    /**
     * Show a Swing dialog with an indeterminate progress bar while OpenCL
     * kernels compile.  Blocks the calling thread until compilation finishes.
     * Swing is used because JavaFX has not been initialized at this point.
     *
     * @return true if the OpenCL context initialized successfully.
     */
    private boolean compileWithProgressDialog() {
        final long startTime = System.currentTimeMillis();

        // Kick off background compilation (sets up Timer-based logging too)
        ContextManager.initAsync();

        // Build the dialog on the Event Dispatch Thread
        final JDialog[] dialogRef = new JDialog[1];
        final JLabel[] elapsedLabel = new JLabel[1];
        try {
            SwingUtilities.invokeAndWait(() -> {
                JDialog dialog = new JDialog((Frame) null, "ChunkyCL", false);
                dialog.setDefaultCloseOperation(WindowConstants.DO_NOTHING_ON_CLOSE);

                JPanel panel = new JPanel();
                panel.setLayout(new BoxLayout(panel, BoxLayout.Y_AXIS));
                panel.setBorder(BorderFactory.createEmptyBorder(15, 20, 15, 20));

                JLabel title = new JLabel("Compiling OpenCL kernels\u2026");
                title.setFont(title.getFont().deriveFont(Font.BOLD, 13f));
                title.setAlignmentX(Component.LEFT_ALIGNMENT);
                panel.add(title);

                panel.add(Box.createVerticalStrut(6));

                JLabel elapsed = new JLabel("Elapsed: 0 s");
                elapsed.setAlignmentX(Component.LEFT_ALIGNMENT);
                panel.add(elapsed);

                panel.add(Box.createVerticalStrut(8));

                JProgressBar bar = new JProgressBar();
                bar.setIndeterminate(true);
                bar.setAlignmentX(Component.LEFT_ALIGNMENT);
                bar.setMaximumSize(new Dimension(Integer.MAX_VALUE, bar.getPreferredSize().height));
                panel.add(bar);

                dialog.setContentPane(panel);
                dialog.pack();
                dialog.setSize(Math.max(dialog.getWidth(), 340), dialog.getHeight());
                dialog.setLocationRelativeTo(null);
                dialog.setAlwaysOnTop(true);
                dialog.setVisible(true);

                dialogRef[0] = dialog;
                elapsedLabel[0] = elapsed;
            });
        } catch (Exception e) {
            Log.warn("Could not show compile progress dialog", e);
        }

        // Update the elapsed-time label every second
        Timer uiTimer = new Timer("ChunkyCL-DialogTimer", true);
        uiTimer.scheduleAtFixedRate(new TimerTask() {
            @Override
            public void run() {
                long secs = (System.currentTimeMillis() - startTime) / 1000;
                SwingUtilities.invokeLater(() -> {
                    if (elapsedLabel[0] != null) {
                        elapsedLabel[0].setText(String.format("Elapsed: %d s", secs));
                    }
                });
            }
        }, 1000, 1000);

        // Block until compilation finishes (or fails)
        try {
            ContextManager.get();
            long totalSecs = (System.currentTimeMillis() - startTime) / 1000;
            Log.info(String.format("ChunkyCL: Compilation finished (%d s). Launching UI...", totalSecs));
            return true;
        } catch (Exception e) {
            long totalSecs = (System.currentTimeMillis() - startTime) / 1000;
            Log.error(String.format("OpenCL compilation failed after %d s", totalSecs), e);
            return false;
        } finally {
            uiTimer.cancel();

            // Tear down the dialog
            SwingUtilities.invokeLater(() -> {
                if (dialogRef[0] != null) {
                    dialogRef[0].dispose();
                }
            });
        }
    }

    private static void addImposterFilter(String id, ChunkyImposterGpuPostProcessingFilter.Filter f) {
        PostProcessingFilters.getPostProcessingFilterFromId(id).ifPresent(filter ->
                PostProcessingFilters.addPostProcessingFilter(new ChunkyImposterGpuPostProcessingFilter(filter, f))
        );
    }

    public static void main(String[] args) throws Exception {
        // Start Chunky normally with this plugin attached.
        Chunky.loadDefaultTextures();
        Chunky chunky = new Chunky(ChunkyOptions.getDefaults());
        new ChunkyCl().attach(chunky);
        ChunkyFx.startChunkyUI(chunky);
    }
}
