# Artistic Patio Generator

## Run from PyCharm (supported workflow)

No Flask or other web framework is required.

1. Open the project in PyCharm and install its existing Python requirements (`matplotlib` is required by the generator).
2. Open **`web_ui.py`** in the project root.
3. Select **Run 'web_ui'** (or right-click the file and choose **Run**).
4. The PyCharm console prints the complete loopback URL and the default browser opens automatically.
5. Configure the patio and click **Run generator**. The browser streams output from the real `main.py` process. When it succeeds, click **Open generated PDF**.
6. Stop the PyCharm run or press Ctrl+C to stop the local server and any active generator.

The server binds only to `127.0.0.1` and uses port 8765 by default. If that port is busy, edit the PyCharm run configuration and add `--port 0` to select an available port automatically.

Opening `index.html` directly cannot execute Python; the page will explain that `web_ui.py` must be run.

## Other interfaces

The Tkinter interface remains available through `ui.py`, and the command-line interface through `main.py`.
