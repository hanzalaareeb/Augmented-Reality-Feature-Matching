package dev.artracker.demo;

import android.content.Context;
import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.Log;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;
import java.io.InputStream;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.util.Locale;
import org.junit.Test;
import org.junit.runner.RunWith;
import static org.junit.Assert.*;

@RunWith(AndroidJUnit4.class)
public class CameraDistanceTest {
    private static final int W=480,H=640;
    private static final float[] SCALES={.36f,.5f,.67f,.8f,1.25f,1.5f,2f,2.5f,3.25f,4f};
    private final Context app=InstrumentationRegistry.getInstrumentation().getTargetContext();
    private final Paint filter=new Paint(Paint.FILTER_BITMAP_FLAG);
    private final Bitmap input=Bitmap.createBitmap(W,H,Bitmap.Config.ARGB_8888);
    private final Bitmap output=Bitmap.createBitmap(W,H,Bitmap.Config.ARGB_8888);
    private final ByteBuffer bytes=ByteBuffer.allocateDirect(W*H*4);
    private final double[] stats=new double[3];
    private final int[] before=new int[W*H], after=new int[W*H];
    private long handle;

    // Use the same test APK against v1.1 and v1.2 without exposing the private JNI interface.
    private static Method method(String name,Class<?>... parameters) throws Exception {
        Method method=CameraActivity.class.getDeclaredMethod(name,parameters);
        method.setAccessible(true);
        return method;
    }
    private final Method process;
    public CameraDistanceTest() throws Exception {
        process=method("processLive",long.class,ByteBuffer.class,int.class,int.class,int.class,
            int.class,int.class,int.class,Bitmap.class,int.class,double.class,double[].class);
    }
    private Bitmap photo(String asset) throws Exception {
        try (InputStream stream=app.getAssets().open(asset)) { return BitmapFactory.decodeStream(stream); }
    }
    private void frame(Bitmap photo,float scale,int dx,int action) throws Exception {
        Canvas canvas=new Canvas(input);
        canvas.drawColor(Color.rgb(47,49,48));
        if (photo!=null) {
            float x=W/2f+dx,y=H/2f;
            canvas.drawBitmap(photo,null,new RectF(x-160*scale,y-120*scale,x+160*scale,y+120*scale),filter);
        }
        bytes.clear(); input.copyPixelsToBuffer(bytes); bytes.rewind();
        process.invoke(null,handle,bytes,W,H,W*4,0,W,H,output,action,0.,stats);
    }

    // A rendered character changes the camera pixels. Its two green eyes give
    // a second, independent check that the pose is near the known target center.
    private boolean verifyFrame(int dx,float scale) {
        input.getPixels(before,0,W,0,0,W,H); output.getPixels(after,0,W,0,0,W,H);
        int changed=0,eyes=0;
        long eyeX=0,eyeY=0;
        for (int i=0;i<after.length;i++) {
            if (after[i]==before[i]) continue;
            ++changed;
            if (after[i]==Color.rgb(161,237,173)) {
                ++eyes; eyeX+=i%W; eyeY+=i/W;
            }
        }
        boolean tracked=stats[1]==2 || stats[1]==3;
        assertEquals("Overlay agrees with stage",tracked,changed>0);
        assertEquals("Overlay agrees with inliers",tracked,stats[0]>0);
        if (!tracked) { assertEquals(4,(int)stats[1]); return false; }
        assertTrue("Enough geometric support",stats[0]>=12);
        double x=eyeX/(double)eyes, y=eyeY/(double)eyes;
        boolean centered=Math.abs(x-(W/2.+dx))<8+10*scale && Math.abs(y-H/2.)<9+24*scale;
        if (!centered) Log.i("DistanceReplay","Overlay off center at scale "+scale+", eyes="+eyes+" center="+x+","+y);
        return centered;
    }

    @Test public void reacquiresAfterLossAtDifferentDistances() throws Exception {
        Bitmap[] photos={photo("chameleon.jpg"),photo("wave.jpg")};
        boolean baseline="true".equals(InstrumentationRegistry.getArguments().getString("baseline"));
        int totalFar=0,totalNear=0;
        for (int p=0;p<photos.length;p++) {
            handle=(Long)method("createLive",AssetManager.class).invoke(null,app.getAssets());
            try {
                frame(photos[p],1,0,1);
                assertEquals("Selection acquired",2,(int)stats[1]);
                assertTrue(verifyFrame(0,1));
                for (float scale:SCALES) {
                    frame(null,1,0,0);
                    assertEquals("Lost on blank wall",4,(int)stats[1]);
                    assertFalse("Blank wall",verifyFrame(0,1));
                    frame(photos[1-p],1,0,0);
                    assertEquals("Reject unrelated photo",4,(int)stats[1]);
                    verifyFrame(0,1);
                    frame(photos[p],scale,9,0);
                    boolean acquired=verifyFrame(9,scale);
                    int found=(int)stats[0];
                    if (acquired) {
                        assertEquals("XFeat reacquired",2,(int)stats[1]);
                        frame(photos[p],scale,11,0);
                        acquired=verifyFrame(11,scale) && stats[1]==3;
                        if (!acquired) Log.i("DistanceReplay","Follow-up stage="+stats[1]+" inliers="+stats[0]);
                    }
                    Log.i("DistanceReplay",String.format(Locale.ROOT,"photo=%d scale=%.2f recovered=%s initialInliers=%d",p,scale,acquired,found));
                    if (acquired) { if (scale<1) ++totalFar; else ++totalNear; }
                }
            } finally { method("releaseLive",long.class).invoke(null,handle); }
        }
        Log.i("DistanceReplay","far="+totalFar+"/8 near="+totalNear+"/12");
        if (!baseline) {
            assertTrue("Far recovery",totalFar>=7);
            assertTrue("Near recovery",totalNear>=10);
        }
    }
}
