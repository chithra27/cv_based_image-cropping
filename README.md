# Teams Gallery Removal

Automatically crop Microsoft Teams screenshots down to the shared-screen content rectangle, removing participant galleries, side panels, and meeting control bars when they appear around the shared content.

## 1. Objective

- Detect the main shared-screen rectangle.
- Remove participant galleries, participant panels, and Teams meeting controls.
- Handle unwanted UI on the left, right, top, or bottom.
- Save a cleaned image that contains only the shared content when a safe crop is found.
- Support batch processing for multiple screenshots.

## 2. Can This Be Done Using C# or Python?

Python is the recommended starting point for proof of concept work because OpenCV and NumPy make the image-processing logic quick to tune.

C# with OpenCvSharp is suitable after the detection logic is stable, especially when the final application must integrate with an existing .NET application or Windows service.

## 3. How the Detection Works

The current pipeline uses two detection passes:

1. Teams black-canvas detection.
2. Shared-content rectangle detection.
3. Side UI inset detection.

The Teams black-canvas pass is the primary detector for recordings: it finds the largest non-black shared desktop area and removes the outer Teams meeting background, right participant column, and bottom name strip.

The rectangle pass uses Canny edges, morphology, contours, rectangularity, area ratio, and centrality as a fallback to find the largest likely shared-screen content area.

The side-inset pass checks all four sides:

- `left`
- `right`
- `top`
- `bottom`

Each side receives a UI score using:

- Edge density: participant tiles usually create many visible rectangular boundaries.
- Darkness ratio: Teams gallery and meeting controls are commonly darker than shared content.
- Brightness uniformity: Teams UI panels are often visually flatter than shared content.

The project prefers the detected Teams shared-screen canvas. If no reliable shared screen is found, Teams-only frames can be skipped so the output folder contains only shared-screen images.

## 4. Folder Structure

```text
teams-gallery-removal/
  input/
  output/
  logs/
  config.default.json
  remove_gallery.py
  requirements.txt
  README.md
```

Place screenshots in `input/`. The processed images will be saved in timestamped subfolders inside `output/`. Logs and CSV metrics are written to `logs/`.

## 5. Python Implementation

### 5.1 Install Required Software

Install Python 3.9 or above, then install dependencies:

```powershell
pip install -r requirements.txt
```

### 5.2 Full Python Code

The implementation is in `remove_gallery.py`.

### 5.3 How to Use the Python Code

```powershell
python remove_gallery.py
```

Optional arguments:

```powershell
python remove_gallery.py --input input --output output --config config.default.json --log logs/processing.log --metrics logs/metrics.csv
```

### 5.4 Example Command

```powershell
cd teams-gallery-removal
python remove_gallery.py
```

## 6. C# Implementation Using OpenCvSharp

The guide recommends porting the same logic to C# only after validating the Python proof of concept with real screenshots.

Recommended .NET packages:

```powershell
dotnet add package OpenCvSharp4
dotnet add package OpenCvSharp4.runtime.win
```

## 7. Configuration Values Developers May Need to Tune

| Setting | Default | When to change |
| --- | ---: | --- |
| `detection_threshold` | `0.13` | Increase if false side-panel cropping happens; decrease if Teams UI is missed. |
| `dark_pixel_threshold` | `88` | Increase if Teams UI is lighter; decrease if dark shared content is falsely detected. |
| `canny_low`, `canny_high` | `45`, `145` | Tune only if edge detection is poor. |
| `min_content_area_ratio` | `0.28` | Lower if the shared content is small; raise if small panels are mistaken for content. |
| `min_rectangle_score` | `0.62` | Raise for stricter shared-rectangle detection; lower if real content rectangles are missed. |
| `max_side_scan_ratio` | `0.42` | Increase if Teams panels can occupy more screen width/height. |
| `background_dark_threshold` | `18` | Raise slightly if black Teams background is not removed; lower if dark shared content is being cut. |
| `active_projection_ratio` | `0.12` | Raise if participant avatars are included; lower if sparse shared screens are missed. |
| `dense_content_projection_ratio` | `0.65` | Raise if top participant tiles are included; lower if very sparse shared screens are missed. |
| `skip_no_shared` | `true` | Keeps Teams intro/avatar-only frames out of the output folder. |
| `min_final_area_ratio` | `0.25` | Safety guard to prevent tiny accidental crops. |

## 8. Known Limitations

- Heuristic detection can still fail on unusual layouts.
- Dark shared content can cause false positives.
- Light or transparent Teams gallery themes can reduce the usefulness of the darkness score.
- A visible border around the shared content improves rectangle detection accuracy.

## 9. Recommended Testing Checklist

- Gallery on the left side.
- Gallery on the right side.
- Gallery on the top.
- Gallery on the bottom.
- Teams control bar visible at top or bottom.
- Participant panel visible on the side.
- No gallery.
- Dark shared content.
- Light shared content.
- Different resolutions, including `1366x768`, `1920x1080`, and `4K`.

## 10. Suggested Next Improvement: Dynamic Boundary Detection

Dynamic boundary detection is now implemented as the side-inset fallback. The next accuracy improvement is to add a small labeled image set and measure:

- Correct crop rate.
- False crop rate.
- Missed UI rate.
- Average processing time.

## 11. Final Recommendation

Use this Python project for proof of concept and threshold tuning. After validating behavior with real Teams screenshots, port the same rectangle and side-inset logic to C# if production integration requires .NET.
