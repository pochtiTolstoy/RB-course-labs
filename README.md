# Computer Vision Labs 1-3

See [Labs 4-7](LABS_4_7.md) for the other assignments.

Run the commands below from the repository root. Keep `source.jpg` and
`catball.mp4` in that directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use OpenCV 4.x for the Haar cascade API in lab 3.
OpenCV and Matplotlib need a graphical desktop to show their windows.
Lab 3 also needs the DejaVu Sans font to display the prompts required by
the assignment. On Debian and Ubuntu the font package is `fonts-dejavu-core`.

| Task | Command |
| --- | --- |
| 1. Compare image filters | `python lab-1/main.py` |
| 2. Find the ball in the video | `python lab-2/video.py` |
| 2. Find a colored object on camera | `python lab-2/camera.py` |
| 3. Detect a face, eyes and a smile | `python lab-3/main.py` |

Press **Esc** to exit the OpenCV windows. With several cameras, use
`--camera 1` to select camera 1. Lab 3 also accepts a recorded input with
`--video path/to/clip.mp4`.

## Record the camera experiments

- Lab 2 starts with HSV bounds for a yellow object. Point the camera at a yellow
  item against a differently colored background, or adjust the sliders for your
  object. The object should appear white in the mask. Keep the same bounds
  while testing at least two lighting conditions. Press **S** to save an
  annotated frame and its mask in `lab-2/screenshots/`. Note the object, the
  light and the HSV bounds printed in the terminal.
- Lab 3 uses the largest detected face. Press **S** to save frames in
  `lab-3/screenshots/`. Capture a smile with both eyes open and a frame with
  both prompts. The program prints the average FPS when it exits. A missed eye
  detection also triggers the eyes prompt.

## Edit and rebuild the report

Edit [report/report.md](report/report.md). The report images are in
`report/images/` and the rendered file is
[output/pdf/report.pdf](output/pdf/report.pdf).

Run these commands from the repository root with Pandoc and Google Chrome:

```sh
(cd report && pandoc report.md --standalone --embed-resources --css print-form.css -o /tmp/rb-labs-report.html)
google-chrome --headless --no-pdf-header-footer --print-to-pdf="$PWD/output/pdf/report.pdf" file:///tmp/rb-labs-report.html
```

To export the comparison grid without opening a window, run
`python lab-1/main.py --save /tmp/lab1.png`.
