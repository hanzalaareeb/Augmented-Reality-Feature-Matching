package dev.artracker.demo;

import android.app.Activity;
import android.content.res.AssetManager;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.Gravity;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.util.ArrayDeque;
import java.util.Locale;

public final class DemoActivity extends Activity implements SurfaceHolder.Callback {
    static { System.loadLibrary("targetstudio"); }
    private static native long openScene(AssetManager manager, int photo);
    private static native void render(long scene, Bitmap bitmap, double[] metrics);
    private static native double residentMiB();
    private static native void closeScene(long scene);

    private static final int BG = 0xff101a20, PANEL = 0xff1d2b32, WHITE = 0xfff0f5f3,
        MUTED = 0xffa8bbb9, MINT = 0xffa0e5cc, DARK = 0xff12382e;
    private final Object gate = new Object();
    private volatile boolean resumed, ready, paused, stopped;
    private volatile int photo, generation;
    private TextView fps, memory, error, status;
    private Button chameleon, wave, pause;
    private SurfaceView preview;
    private int dp(int n) { return Math.round(n * getResources().getDisplayMetrics().density); }
    private TextView text(String value, int sp, int color, boolean bold) {
        TextView t = new TextView(this);
        t.setText(value); t.setTextColor(color); t.setTextSize(sp);
        if (bold) t.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        return t;
    }
    private GradientDrawable shape(int color, int radius) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(color); d.setCornerRadius(dp(radius)); return d;
    }
    private LinearLayout group(boolean vertical) {
        LinearLayout view = new LinearLayout(this);
        view.setOrientation(vertical ? LinearLayout.VERTICAL : LinearLayout.HORIZONTAL);
        return view;
    }
    private LinearLayout.LayoutParams weighted(boolean vertically) {
        return new LinearLayout.LayoutParams(vertically ? -1 : 0, vertically ? 0 : -2, 1);
    }
    private Button button(String label, View.OnClickListener listener) {
        Button b = new Button(this);
        b.setAllCaps(false); b.setTextSize(15); b.setText(label); b.setMinWidth(0);
        b.setPadding(dp(6),0,dp(6),0); b.setTextColor(WHITE); b.setOnClickListener(listener);
        return b;
    }
    private void styleButtons() {
        for (Button b : new Button[]{chameleon,wave,pause}) {
            boolean selected = (b == chameleon && photo == 0) || (b == wave && photo == 1);
            b.setSelected(selected); b.setTextColor(selected ? DARK : WHITE);
            b.setBackground(shape(selected ? MINT : PANEL, 10));
        }
        pause.setText(paused ? "Resume" : "Pause");
    }
    private void signal() {
        synchronized (gate) { generation++; gate.notifyAll(); }
    }
    private void choose(int next) {
        if (photo != next) {
            photo = next;
            status.setText("Loading target…");
            fps.setText("—"); error.setText("—");
            styleButtons(); signal();
        }
    }
    private TextView metric(LinearLayout bar, String name, boolean vertical) {
        LinearLayout col = group(true);
        col.setPadding(dp(9),dp(5),dp(4),dp(5));
        col.addView(text(name,12,MUTED,false));
        TextView value = text("—",21,WHITE,true);
        col.addView(value); bar.addView(col, vertical ? new LinearLayout.LayoutParams(-1,-2) : weighted(false));
        return value;
    }
    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        if (saved != null) { photo = saved.getInt("photo"); paused = saved.getBoolean("paused"); }
        boolean wide = getResources().getConfiguration().orientation == Configuration.ORIENTATION_LANDSCAPE;
        LinearLayout root = group(true);
        root.setBackgroundColor(BG);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LAYOUT_STABLE |
            View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);
        root.setOnApplyWindowInsetsListener((v,insets) -> {
            v.setPadding(insets.getSystemWindowInsetLeft()+dp(14),insets.getSystemWindowInsetTop()+dp(8),
                insets.getSystemWindowInsetRight()+dp(14),insets.getSystemWindowInsetBottom()+dp(8));
            return insets;
        });
        root.addView(text("Target Studio",wide ? 22 : 30,WHITE,true));
        status = text("Loading target…",14,MINT,false);
        root.addView(status);
        LinearLayout body = group(!wide);
        root.addView(body,weighted(true));
        preview = new SurfaceView(this);
        preview.setContentDescription("Tracked print and animated character");
        body.addView(preview,new LinearLayout.LayoutParams(wide ? 0 : -1,wide ? -1 : 0,1));
        LinearLayout controls = group(true);
        controls.setGravity(Gravity.CENTER_VERTICAL);
        if (wide) controls.setPadding(dp(10),0,0,0);
        body.addView(controls,new LinearLayout.LayoutParams(wide ? dp(240) : -1,wide ? -1 : -2));
        LinearLayout bar = group(wide);
        bar.setBackground(shape(PANEL,12));
        controls.addView(bar);
        fps = metric(bar,"Hybrid FPS",wide);
        memory = metric(bar,"Process RSS",wide);
        error = metric(bar,"Corner error",wide);
        LinearLayout selector = group(false);
        selector.setPadding(0,dp(10),0,dp(6)); controls.addView(selector);
        chameleon = button("Chameleon", v -> choose(0));
        wave = button("Wave", v -> choose(1));
        LinearLayout.LayoutParams first = new LinearLayout.LayoutParams(0,dp(48),1);
        first.rightMargin = dp(6);
        selector.addView(chameleon,first);
        selector.addView(wave,new LinearLayout.LayoutParams(0,dp(48),1));
        pause = button("Pause",v -> {
            paused = !paused;
            if (paused) { status.setText("Paused"); fps.setText("0.0"); }
            styleButtons(); signal();
        });
        LinearLayout actions = group(false);
        Button camera = button("Camera", v -> startActivity(new android.content.Intent(this, CameraActivity.class)));
        camera.setBackground(shape(DARK,10));
        actions.addView(camera,first);
        actions.addView(pause,new LinearLayout.LayoutParams(0,dp(48),1));
        controls.addView(actions);
        styleButtons();
        setContentView(root);
        preview.getHolder().addCallback(this);
        new Thread(this::runDemo,"hybrid-tracker").start();
    }
    @Override protected void onSaveInstanceState(Bundle state) {
        super.onSaveInstanceState(state);
        state.putInt("photo",photo); state.putBoolean("paused",paused);
    }
    @Override protected void onResume() { super.onResume(); resumed = true; signal(); }
    @Override protected void onPause() { resumed = false; signal(); super.onPause(); }
    @Override protected void onDestroy() { stopped = true; signal(); super.onDestroy(); }
    @Override public void surfaceCreated(SurfaceHolder h) { ready = true; signal(); }
    @Override public void surfaceChanged(SurfaceHolder h,int format,int w,int height) { signal(); }
    @Override public void surfaceDestroyed(SurfaceHolder h) {
        synchronized (gate) { ready = false; generation++; gate.notifyAll(); }
    }

    private boolean present(Bitmap image,Paint paint,int version) {
        synchronized (gate) {
            SurfaceHolder holder = preview.getHolder();
            if (stopped || !ready || !resumed || version != generation || !holder.getSurface().isValid()) return false;
            Canvas c = holder.lockCanvas();
            if (c == null) return false;
            try {
                c.drawColor(BG);
                float scale = Math.min(c.getWidth()/560f,c.getHeight()/336f);
                float x = (c.getWidth()-560*scale)/2, y = (c.getHeight()-336*scale)/2;
                c.drawBitmap(image,null,new RectF(x,y,x+560*scale,y+336*scale),paint);
            } finally { holder.unlockCanvasAndPost(c); }
            return true;
        }
    }
    private void runDemo() {
        long scene = 0, lastUi = 0;
        int loaded = -1, seen = -1;
        Bitmap buffer = Bitmap.createBitmap(560,336,Bitmap.Config.ARGB_8888);
        ArrayDeque<Long> times = new ArrayDeque<>();
        Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG);
        double[] stats = new double[2];
        try {
            while (!stopped) {
                int version, desired;
                synchronized (gate) {
                    while (!stopped && (!ready || !resumed || (paused && seen == generation))) gate.wait();
                    if (stopped) break;
                    version = generation; desired = photo;
                }
                boolean firstFrame = loaded != desired;
                if (firstFrame) {
                    if (scene != 0) { closeScene(scene); scene = 0; }
                    scene = openScene(getAssets(),desired); loaded = desired;
                }
                if (seen != version) { times.clear(); lastUi = 0; }
                long start = SystemClock.elapsedRealtime();
                // While paused, a lifecycle repaint retains the last pose. A freshly selected target needs a frame.
                if (!paused || firstFrame) {
                    render(scene,buffer,stats);
                }
                if (!present(buffer,paint,version)) continue;
                seen = version;
                long now = SystemClock.elapsedRealtime();
                times.addLast(now); if (times.size()>30) times.removeFirst();
                if (now-lastUi >= 220 || paused) {
                    double rate = paused ? 0 : (times.size()-1)*1000.0/Math.max(1,now-times.getFirst());
                    String rateText = times.size()<2 && !paused ? "—" : String.format(Locale.US,"%.1f",rate);
                    String errorText = stats[0]<0 ? "—" : String.format(Locale.US,"%.2f px",stats[0]);
                    double rss = residentMiB();
                    String rssText = rss<0 ? "—" : String.format(Locale.US,"%.0f MiB",rss);
                    String state = paused ? "Paused" : stats[1]==1 ? "Optical flow" : stats[1]==2 ? "XFeat acquisition" : "Searching for target";
                    runOnUiThread(() -> {
                        if (!stopped && generation==version) {
                            fps.setText(rateText); error.setText(errorText); memory.setText(rssText); status.setText(state);
                        }
                    });
                    lastUi = now;
                }
                long delay = 33-(SystemClock.elapsedRealtime()-start);
                if (delay>0) Thread.sleep(delay);
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } catch (RuntimeException e) {
            android.util.Log.e("TargetStudio","Replay failed",e);
            runOnUiThread(() -> { if (!stopped) status.setText("Could not run the tracker: "+e.getMessage()); });
        } finally { if (scene!=0) closeScene(scene); buffer.recycle(); }
    }
}
