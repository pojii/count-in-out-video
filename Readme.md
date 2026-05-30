# Count In/Out Video

This project counts people moving in and out through a selected doorway area in a video. The current code is a Google Colab notebook:

- `count_in_out_video.ipynb`

The notebook uses OpenCV for video processing, Ultralytics YOLO11 for person detection, BoT-SORT for tracking, and a custom ROI/gate-crossing rule to decide whether each tracked person is counted as `IN` or `OUT`.

## How The Code Works

1. **Load the input video**

   The notebook opens:

   ```python
   VIDEO_PATH = "/content/entrance.mov"
   ```

   It reads the video metadata, including FPS, frame count, width, and height, then displays the first frame.

2. **Select the doorway ROI**

   The notebook creates an interactive ROI picker in Google Colab. You click four points on the first frame:

   ```text
   top-left -> top-right -> bottom-right -> bottom-left
   ```

   The selected points define the doorway polygon.

   The notebook also contains a fixed ROI example:

   ```python
   ROI_POINTS = np.array([
       [602, 29],
       [912, 39],
       [878, 879],
       [510, 979]
   ], dtype=np.int32)
   ```

   Change these coordinates if your video or doorway position is different.

3. **Install and import dependencies**

   The notebook installs:

   ```python
   !pip install -q ultralytics opencv-python tqdm
   ```

   Main libraries used:

   - `opencv-python` for video reading, drawing, and output writing
   - `ultralytics` for YOLO11 detection and tracking
   - `numpy` for geometry calculations
   - `tqdm` for progress display
   - `matplotlib` for displaying frames

4. **Define the entry direction**

   The code uses this vector to describe the approximate direction of entering:

   ```python
   ENTRY_VECTOR = np.array([1.0, -1.0], dtype=np.float32)
   ```

   This means the entry direction is roughly toward the upper-right of the frame, like the 2 o'clock direction. If your entrance direction is different, update this vector.

5. **Create a virtual gate**

   The code projects the ROI points onto the entry direction vector and creates a middle gate value:

   ```python
   gate_proj = (roi_proj_min + roi_proj_max) / 2.0
   ```

   Each tracked person's bottom-center point is projected onto the same direction vector. When a person crosses this virtual gate, the code checks their movement direction and decides whether they moved `IN` or `OUT`.

6. **Detect, track, and count people**

   For each video frame, the notebook runs:

   ```python
   results = model.track(
       frame,
       tracker="botsort.yaml",
       classes=[0],
       conf=CONF_THRES,
       iou=IOU_THRES,
       persist=True,
       verbose=False
   )
   ```

   Important details:

   - `classes=[0]` means only the COCO `person` class is detected.
   - BoT-SORT gives each person a tracking ID.
   - The code tracks each person's bottom-center point, which approximates their foot position.
   - A person is counted only once using `counted_ids`.
   - The code requires enough movement history before counting to reduce false positives.

7. **Write the output video**

   The output video is saved to:

   ```python
   OUTPUT_PATH = "/content/entrance_count_yolo11s_botsort.mp4"
   ```

   The output contains:

   - the selected ROI polygon
   - person bounding boxes
   - tracking IDs
   - short movement trails
   - live `IN` and `OUT` counters

## How To Run

### Option 1: Run In Google Colab

This notebook is designed for Google Colab.

1. Open `count_in_out_video.ipynb` in Google Colab.
2. Enable GPU:

   ```text
   Runtime -> Change runtime type -> Hardware accelerator -> GPU
   ```

3. Upload your video to Colab.
4. Make sure the video path matches the notebook:

   ```python
   VIDEO_PATH = "/content/entrance.mov"
   ```

   If your file has a different name, update `VIDEO_PATH`.

5. Run the cells from top to bottom.
6. In the ROI picker cell, click four doorway points and press `Done`.
7. If needed, copy the selected points into `ROI_POINTS`.
8. Run the YOLO tracking/counting cell.
9. The processed video will be saved as:

   ```text
   /content/entrance_count_yolo11s_botsort.mp4
   ```

10. Run the final cell to preview the output video inside Colab.

### Option 2: Run Locally With Jupyter

The notebook can also run locally, but the interactive ROI picker uses Google Colab APIs:

```python
from google.colab import output
```

For local Jupyter, you should manually set `ROI_POINTS` instead of using the Colab ROI picker.

1. Create and activate a Python environment.
2. Install dependencies:

   ```bash
   pip install ultralytics opencv-python tqdm matplotlib numpy jupyter
   ```

3. Start Jupyter:

   ```bash
   jupyter notebook
   ```

4. Open `count_in_out_video.ipynb`.
5. Update these paths:

   ```python
   VIDEO_PATH = "path/to/your/video.mov"
   OUTPUT_PATH = "path/to/output.mp4"
   ```

6. Manually update `ROI_POINTS` for your video.
7. Skip the Colab-only ROI picker cells.
8. Run the detection, tracking, and counting cells.

## Main Settings To Tune

Inside the tracking cell:

```python
CONF_THRES = 0.25
IOU_THRES = 0.50
MIN_MOVE_PIXELS = 25
MIN_DIRECTION_COS = 0.45
MIN_HISTORY_POINTS = 4
```

- `CONF_THRES`: lower detects more people but may add false positives.
- `IOU_THRES`: controls detection overlap filtering.
- `MIN_MOVE_PIXELS`: minimum movement required before counting.
- `MIN_DIRECTION_COS`: how closely movement must match the entry direction.
- `MIN_HISTORY_POINTS`: how many tracked positions are needed before counting.

Also tune:

```python
ENTRY_VECTOR = np.array([1.0, -1.0], dtype=np.float32)
```

Use this to match the real entrance direction in your video.

## Expected Input And Output

Input:

```text
entrance.mov
```

Output:

```text
entrance_count_yolo11s_botsort.mp4
```

The output video shows the counting overlay and prints final totals:

```text
Saved: /content/entrance_count_yolo11s_botsort.mp4
IN: <number>
OUT: <number>
```

## Notes

- The model file `yolo11s.pt` is downloaded automatically by Ultralytics the first time it is used.
- The notebook is configured for Colab paths under `/content`.
- Counting quality depends on correct ROI points and entry direction.
- If the camera angle changes, update both `ROI_POINTS` and `ENTRY_VECTOR`.
