package dev.artracker.demo;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.provider.Settings;
import android.util.Size;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.accessibility.AccessibilityNodeInfo;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import androidx.activity.ComponentActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.core.content.ContextCompat;
import com.google.common.util.concurrent.ListenableFuture;
import java.nio.ByteBuffer;
import java.util.ArrayDeque;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

public final class CameraActivity extends ComponentActivity implements SurfaceHolder.Callback {
    static { System.loadLibrary("targetstudio"); }
    private static native long createLive(AssetManager assets);
    private static native void processLive(long handle, ByteBuffer plane, int width, int height,
        int stride, int rotation, int outputWidth, int outputHeight, Bitmap bitmap,
        int action, double seconds, double[] metrics);
    private static native void releaseLive(long handle);

    private static final String[] STAGE = {"Aim the box at a flat, textured surface.",
        "Too little matching detail. Try a patterned area.", "Surface found · XFeat",
        "Tracking surface · Optical flow", "Looking for your selected surface…"};

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final AtomicInteger action = new AtomicInteger();
    private final Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Object surfaceGate = new Object();
    private final double[] metrics = new double[3];
    private final ArrayDeque<Long> timestamps = new ArrayDeque<>();
    private SurfaceView preview;
    private volatile String frameDescription="Live camera with surface selection guide and character overlay";
    private TextView status;
    private Button select;
    private ProcessCameraProvider provider;
    private ImageAnalysis analysis;
    private boolean starting, settingsRequired, hasTarget, commandPending;
    private boolean hasFrame, cameraUnavailable;
    private volatile boolean ready, closed, failed;
    // Only the analysis worker accesses the native handle and pixel buffer.
    private long handle;
    private int lastState = -1;
    private Bitmap bitmap;

    private int dp(int n) { return Math.round(n*getResources().getDisplayMetrics().density); }
    private TextView label(int size,int color) {
        TextView v = new TextView(this); v.setTextSize(size); v.setTextColor(color); return v;
    }
    @Override protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(0xff101a20);
        root.setOnApplyWindowInsetsListener((v,i) -> {
            v.setPadding(dp(12)+i.getSystemWindowInsetLeft(),dp(6)+i.getSystemWindowInsetTop(),
                dp(12)+i.getSystemWindowInsetRight(),dp(6)+i.getSystemWindowInsetBottom());
            return i;
        });
        TextView title = label(23,0xfff0f5f3); title.setText("Surface camera"); root.addView(title);
        status = label(15,0xffa0e5cc); status.setText("Opening rear camera…"); root.addView(status);
        preview = new SurfaceView(this) {
            @Override public void onInitializeAccessibilityNodeInfo(AccessibilityNodeInfo info) {
                super.onInitializeAccessibilityNodeInfo(info);
                info.setContentDescription(frameDescription);
            }
        };
        preview.setImportantForAccessibility(android.view.View.IMPORTANT_FOR_ACCESSIBILITY_YES);
        root.addView(preview,new LinearLayout.LayoutParams(-1,0,1));
        LinearLayout buttons = new LinearLayout(this);
        select = new Button(this); select.setAllCaps(false); select.setText("Use surface");
        select.setEnabled(false); select.setOnClickListener(v -> selectSurface());
        buttons.addView(select,new LinearLayout.LayoutParams(0,dp(48),2));
        Button back = new Button(this); back.setAllCaps(false); back.setText("Demos"); back.setOnClickListener(v -> finish());
        buttons.addView(back,new LinearLayout.LayoutParams(0,dp(48),1)); root.addView(buttons);
        setContentView(root);
        preview.getHolder().addCallback(this);
        if (!permitted() && saved == null) requestPermissions(new String[]{Manifest.permission.CAMERA},1);
    }
    private boolean permitted() {
        return checkSelfPermission(Manifest.permission.CAMERA)==PackageManager.PERMISSION_GRANTED;
    }
    private void showStatus(String message) {
        status.setText(message);
        status.setVisibility(android.view.View.VISIBLE);
    }
    private void permissionUi() {
        showStatus("Allow camera access to select a surface.");
        settingsRequired = !shouldShowRequestPermissionRationale(Manifest.permission.CAMERA);
        select.setText(settingsRequired ? "Open settings" : "Allow camera"); select.setEnabled(true);
    }
    @Override protected void onResume() {
        super.onResume();
        if (permitted()) startCamera(); else permissionUi();
    }
    @Override public void onRequestPermissionsResult(int request,String[] permissions,int[] results) {
        super.onRequestPermissionsResult(request,permissions,results);
        if (request==1) { if (permitted()) startCamera(); else permissionUi(); }
    }
    private void selectSurface() {
        if (!permitted()) {
            if (settingsRequired) startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                Uri.parse("package:"+getPackageName())));
            else requestPermissions(new String[]{Manifest.permission.CAMERA},1);
            return;
        }
        commandPending = true;
        select.setEnabled(false);
        action.set(hasTarget ? 2 : 1);
    }
    private void startCamera() {
        if (starting || analysis!=null || closed) return;
        starting = true; select.setEnabled(false); status.setText("Opening rear camera…");
        ListenableFuture<ProcessCameraProvider> future = ProcessCameraProvider.getInstance(this);
        future.addListener(() -> {
            starting = false;
            if (closed) return;
            try {
                provider = future.get();
                CameraSelector lens = CameraSelector.DEFAULT_BACK_CAMERA;
                if (!provider.hasCamera(lens)) { status.setText("No rear camera is available."); return; }
                ImageAnalysis stream = new ImageAnalysis.Builder()
                    .setTargetResolution(new Size(640,480))
                    .setTargetRotation(getWindowManager().getDefaultDisplay().getRotation())
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build();
                stream.setAnalyzer(worker,this::analyze);
                androidx.camera.core.Camera camera = provider.bindToLifecycle(this,lens,stream);
                analysis = stream;
                camera.getCameraInfo().getCameraState().observe(this,state -> {
                    if (closed || failed) return;
                    if (state.getError()!=null) {
                        cameraUnavailable=true;
                        select.setEnabled(false); showStatus("Camera unavailable. Check camera access or return to Demos.");
                    } else if (state.getType()==androidx.camera.core.CameraState.Type.OPEN && cameraUnavailable) {
                        cameraUnavailable=false;
                        if (hasFrame) {
                            status.setVisibility(android.view.View.GONE);
                            select.setEnabled(!commandPending);
                        }
                    }
                });
            } catch (Exception e) {
                android.util.Log.e("TargetStudio","Camera startup failed",e);
                status.setText("Could not open the rear camera. Return to Demos to try again.");
            }
        },ContextCompat.getMainExecutor(this));
    }
    private void analyze(ImageProxy image) {
        try {
            if (!ready || closed || failed) return;
            if (handle==0) handle=createLive(getAssets());
            int rotation=image.getImageInfo().getRotationDegrees();
            boolean turned=rotation==90 || rotation==270;
            int w=turned ? image.getHeight() : image.getWidth(), h=turned ? image.getWidth() : image.getHeight();
            double scale=Math.min(1.,640./Math.max(w,h));
            w=(int)Math.round(w*scale); h=(int)Math.round(h*scale);
            if (bitmap==null || bitmap.getWidth()!=w || bitmap.getHeight()!=h)
                bitmap=Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888);
            ImageProxy.PlaneProxy rgba=image.getPlanes()[0];
            int command=action.getAndSet(0);
            processLive(handle,rgba.getBuffer().slice(),image.getWidth(),image.getHeight(),rgba.getRowStride(),
                    rotation,w,h,bitmap,command,SystemClock.elapsedRealtime()/1000.,metrics);
            long now=SystemClock.elapsedRealtime();
            if (!timestamps.isEmpty() && now-timestamps.getLast()>1500) timestamps.clear();
            timestamps.add(now); if (timestamps.size()>30) timestamps.removeFirst();
            int state=(int)metrics[1];
            double rate=(timestamps.size()-1)*1000./Math.max(1,now-timestamps.getFirst());
            String line=String.format(Locale.US,"%.1f FPS     %.0f MiB RSS     %.0f inliers",rate,metrics[2],metrics[0]);
            present(STAGE[state],line);
            if (command!=0 || state!=lastState) {
                runOnUiThread(() -> {
                    if (closed || failed || (commandPending && command==0)) return;
                    commandPending=false;
                    hasFrame=true; hasTarget=state>=2;
                    select.setEnabled(!cameraUnavailable); select.setText(hasTarget ? "Choose another" : "Use surface");
                    if (!cameraUnavailable) status.setVisibility(android.view.View.GONE);
                });
                lastState=state;
            }
        } catch (RuntimeException e) {
            failed=true; android.util.Log.e("TargetStudio","Live tracking failed",e);
            runOnUiThread(() -> { if (!closed) { select.setEnabled(false); showStatus("Camera frame unavailable. Return to Demos to retry."); } });
        } finally { image.close(); }
    }
    private void drawLine(Canvas canvas,String text,float baseline,int color) {
        textPaint.setColor(color);
        textPaint.setTextSize(15*getResources().getDisplayMetrics().scaledDensity);
        float available=Math.max(1,canvas.getWidth()-2*dp(4));
        float width=textPaint.measureText(text);
        if (width>available) textPaint.setTextSize(textPaint.getTextSize()*available/width);
        canvas.drawText(text,dp(4),baseline,textPaint);
    }

    // The camera pixels and both readouts become visible in a single surface post.
    private void present(String stage,String metricsLine) {
        synchronized (surfaceGate) {
            SurfaceHolder holder=preview.getHolder();
            if (!ready || closed || !holder.getSurface().isValid()) return;
            Canvas canvas=holder.lockCanvas(); if (canvas==null) return;
            try {
                canvas.drawColor(0xff101a20);
                float band=Math.min(canvas.getHeight()/4f,Math.max(dp(26),22*getResources().getDisplayMetrics().scaledDensity));
                float scale=Math.min(canvas.getWidth()/(float)bitmap.getWidth(),(canvas.getHeight()-2*band)/bitmap.getHeight());
                float w=bitmap.getWidth()*scale,h=bitmap.getHeight()*scale;
                float x=(canvas.getWidth()-w)/2,y=(canvas.getHeight()-h)/2;
                canvas.drawBitmap(bitmap,null,new RectF(x,y,x+w,y+h),paint);
                drawLine(canvas,stage,.76f*band,0xffa0e5cc);
                drawLine(canvas,metricsLine,canvas.getHeight()-.24f*band,0xffd7e8e3);
            } finally { holder.unlockCanvasAndPost(canvas); }
            frameDescription=stage+". "+metricsLine;
        }
    }
    @Override public void surfaceCreated(SurfaceHolder h) { ready=true; }
    @Override public void surfaceChanged(SurfaceHolder h,int format,int width,int height) {}
    @Override public void surfaceDestroyed(SurfaceHolder h) { synchronized(surfaceGate) { ready=false; } }
    @Override protected void onDestroy() {
        closed=true;
        if (analysis!=null) { analysis.clearAnalyzer(); provider.unbind(analysis); }
        worker.execute(() -> { if (handle!=0) releaseLive(handle); if (bitmap!=null) bitmap.recycle(); });
        worker.shutdown();
        super.onDestroy();
    }
}
