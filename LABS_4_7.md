# Computer Vision Labs 4-7

Run commands from the repository root using the virtual environment from
[README.md](README.md). Lab 6 and lab 7 have additional dependencies in their
own requirements files. The [printable targets](output/pdf/calibration-targets.pdf)
contain the chessboard and all three ArUco markers.

## Collect photos for labs 4-6

Use the same camera, lens, resolution and zoom throughout. Avoid cropping or
resizing the photos. Print the targets at 100% and check the physical sizes with
a ruler. Keep the chessboard flat and leave a white border around the markers.

| Lab | Input |
| --- | --- |
| 4 | At least 10 sharp photos of the entire chessboard, tilted in different directions and moved across the frame. Record the square size in millimeters. The printed board has 9 × 6 inner corners. |
| 5 | At least 5 photos of marker ID 0 on an object at distinct distances. Measure each distance from the camera lens to the center of the marker and record it in meters. Record the side length of the full black square. |
| 6 | One indoor photo containing all three markers. Place ID 0 nearest the camera, ID 1 in the middle and ID 2 farthest. All three should have the same measured side length. Place them in different parts of the frame so that none obscures another. |

To take photos for labs 5 and 6, run `python lab-4/capture.py --camera 2
--output lab-5/photos` or change the output folder to `lab-6/photos`.
Use the same camera index as in lab 4. Press S to save and Esc to exit.

## Run labs 4-6

For CPU-only labs 6 and 7, install CPU builds of PyTorch and torchvision
before the per-lab requirements:

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
```

Replace the example paths and target sizes with yours. Lab 5 takes a CSV with
the header `file,actual_m`, one row per photo, with filenames relative to the CSV.
For example, the row `marker_01.jpg,0.65` records a distance of 0.65 m.

```sh
python lab-4/main.py lab-4/photos --square-mm 33 --cols 7 --rows 7 --output lab-4/calibration.npz
python lab-5/main.py lab-4/calibration.npz photos/measurements.csv --marker-size-m 0.05

python -m pip install -r lab-6/requirements.txt
python lab-6/main.py lab-4/calibration.npz photos/three-markers.jpg --marker-size-m 0.05
```

Labs 4 and 5 use the chessboard and ArUco methods from
[CameraCalibration.ipynb](CameraCalibration.ipynb). The commands above use
the measured 8 × 8 board with 33 mm squares. For the printable 10 × 7 board,
pass `--cols 9 --rows 6` and the measured square size. The printed ArUco
markers 0, 1 and 2 are identical in the 4X4_50 and 4X4_250 dictionaries.

Lab 4 prints the camera matrix, both focal lengths in pixels and the RMS
reprojection error. Lab 5 compares the straight-line distance to each marker
with the tape measurement and writes `aruco-results.csv`.

On its first run lab 6 downloads the two Depth Anything V2 Small checkpoints.
Use `--relative-model` and `--metric-model` to point to local checkpoint folders.
The three marker numbers in the CSV follow ArUco depth, nearest first.
It saves the depth arrays, the colored maps and two CSV tables. It compares
the metric map with the Z position from ArUco along the optical axis. The
relative map estimates inverse depth in arbitrary units. The program compares
the ratios of successive gaps without treating the relative values as meters.

## Run lab 7

The target class is a person visible in the frame. The two classes in
`dataset/` are `0_absent` and `1_present`. The 50 photos are from COCO128;
`lab-7/dataset.csv` records the original image filenames and the split. Run the camera demo with:

```sh
python -m pip install -r lab-7/requirements.txt
python lab-7/video.py --weights lab-7/best.pt
```

Use `--video path/to/video.mp4` to check a recording or `--camera 1` to select
another camera. Press Esc to exit. The supplied weights were validated on
10 images; results are in `lab-7/validation.csv`. To train again on the same split, run
`python lab-7/train.py` and pass the printed path of the best weights to
`video.py`. If the dataset directory is missing, download and extract
[COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) and run
`python lab-7/prepare.py /path/to/coco128`.

## Report

Edit [report/report-4-7.md](report/report-4-7.md). Build a PDF using the same
Pandoc and Chrome commands as for labs 1-3, substituting `report-4-7.md`
and `output/pdf/report-4-7.pdf`. Add `--css print-extra.css` after `--css print-form.css` in the Pandoc command.
