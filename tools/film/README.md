# The moving street film

Scripts behind `assets/video/chicago-traffic-*.mp4` (Atlas page header and the moving scenes docs page).
Every path in the film is traced by Propagon for that frame. The picture around it is drawn by these scripts.

```
pip install propagon scipy pyarrow shapely embreex trimesh opencv-python-headless pillow
mkdir -p /tmp/film && cd /tmp/film && F=<this folder>
python3 $F/fetch.py                     # Overture Maps layers of the area -> ov.pkl
python3 $F/world.py                     # picture geometry and street texture
python3 $F/render.py 1920 1080 56 bg save   # the still street
python3 $F/trace.py 1                   # Propagon traces all 720 frames -> trace1.pkl
python3 $F/links.py trace1.pkl 1        # which paths are drawn, with fades
python3 $F/film.py "range(720)"         # frames -> fr/
ffmpeg -framerate 30 -i fr/%04d.jpg -c:v libx264 -preset slow -crf 25 -pix_fmt yuv420p -movflags +faststart -an film.mp4
```

Traffic repeats every 24 s, which makes the film loop without a cut (`traffic.py`).
