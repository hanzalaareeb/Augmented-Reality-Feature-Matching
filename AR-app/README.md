# AR feature matching

Run this command from the repository root with [uv](https://docs.astral.sh/uv/).
It reads the Python and package versions from `main.py` and sets up the demo automatically.

```sh
uv run AR-app/main.py
```

The left pane shows a simulated camera view of a tilted chameleon picture.
The right pane shows the video projected onto the picture using ORB feature matching.
Press **Q** or **Esc** in the window to quit.

## Use a webcam

Open [Image01.jpg](legacy%20code/Proj/Image01.jpg) on another device or print it.
Run the following command, allow camera access if prompted, and hold the whole
picture in view. Try `--camera 1` if you have a second camera.

```sh
uv run AR-app/main.py --camera 0
```

## Check one frame without a window

```sh
uv run AR-app/main.py --preview preview.jpg
```

If your terminal is already in `AR-app`, use `uv run main.py` with the same options.
The original experiments and media live in `legacy code/Proj`. The Django project
under `arrapp` only defines the admin route. The demo runs independently of Django.
