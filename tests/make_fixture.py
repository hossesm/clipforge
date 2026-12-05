"""Build a synthetic 3-minute test video: colour scenes + tone with loud bursts."""
import subprocess
import sys

out = sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/sample.mp4"
dur = 180
# loud bursts at 60s and 140s (simulated screams/hype)
vol = "if(between(t,60,64)+between(t,140,143),1.0,0.08)"
subprocess.run([
    "ffmpeg", "-y", "-v", "error",
    "-f", "lavfi", "-i", f"testsrc2=s=640x360:r=30:d={dur}",
    "-f", "lavfi", "-i", f"sine=f=440:d={dur}:sample_rate=48000",
    "-filter_complex",
    "[0:v]hue=h='if(lt(mod(t,30),15),0,120)',eq=brightness='if(lt(mod(t,30),15),0,-0.35)':eval=frame[v];[1:a]volume='" + vol + "':eval=frame[a]",
    "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", out,
], check=True)
print(out)
