"""Small desktop front end for the Artistic Patio Generator."""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable
import webbrowser


APP_DIR = Path(__file__).resolve().parent


def build_command(
    width: str,
    height: str,
    patterns: str,
    output: str,
    monochrome: bool = False,
) -> list[str]:
    """Validate form values and return the generator command."""
    try:
        width_value = float(width)
        height_value = float(height)
        pattern_count = int(patterns)
    except ValueError as exc:
        raise ValueError("Width, height, and patterns must be numbers.") from exc

    for label, value in (("Width", width_value), ("Height", height_value)):
        if value <= 0:
            raise ValueError(f"{label} must be greater than zero.")
        if abs(value * 2 - round(value * 2)) > 1e-9:
            raise ValueError(f"{label} must use half-foot increments.")
    if pattern_count <= 0:
        raise ValueError("Patterns must be greater than zero.")
    if not output.strip():
        raise ValueError("Choose an output PDF filename.")

    command = [
        sys.executable,
        str(APP_DIR / "main.py"),
        "--width",
        str(width_value),
        "--height",
        str(height_value),
        "--patterns",
        str(pattern_count),
        "--output",
        output.strip(),
    ]
    if monochrome:
        command.append("--monochrome")
    return command


class PatioGeneratorUI:
    """A deliberately simple Tkinter window for common generator options."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Artistic Patio Generator")
        self.root.minsize(640, 500)
        self.process: subprocess.Popen[str] | None = None
        self.messages: queue.Queue[tuple[str, object]] = queue.Queue()

        self.width = tk.StringVar(value="12")
        self.height = tk.StringVar(value="10")
        self.patterns = tk.StringVar(value="3")
        self.output = tk.StringVar(value=str(APP_DIR / "patio_design_patterns.pdf"))
        self.monochrome = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Ready")

        self._build_window()

    def _build_window(self) -> None:
        frame = ttk.Frame(self.root, padding=18)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Artistic Patio Generator", font=("TkDefaultFont", 16, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 14)
        )
        fields = (
            ("Patio width (feet)", self.width),
            ("Patio height (feet)", self.height),
            ("Number of patterns", self.patterns),
        )
        for row, (label, variable) in enumerate(fields, start=1):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=4)
            ttk.Entry(frame, textvariable=variable, width=18).grid(row=row, column=1, sticky="w", pady=4)

        ttk.Label(frame, text="Output PDF").grid(row=4, column=0, sticky="w", pady=4)
        ttk.Entry(frame, textvariable=self.output).grid(row=4, column=1, sticky="ew", pady=4)
        ttk.Button(frame, text="Browse…", command=self._choose_output).grid(row=4, column=2, padx=(8, 0))
        ttk.Checkbutton(frame, text="Printer-friendly monochrome", variable=self.monochrome).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(6, 12)
        )

        self.generate_button = ttk.Button(frame, text="Generate PDF", command=self._start_generation)
        self.generate_button.grid(row=6, column=0, sticky="w")
        self.open_button = ttk.Button(frame, text="Open PDF", command=self._open_pdf, state="disabled")
        self.open_button.grid(row=6, column=1, sticky="w", padx=(8, 0))
        ttk.Label(frame, textvariable=self.status).grid(row=7, column=0, columnspan=3, sticky="w", pady=(12, 6))

        self.log = tk.Text(frame, height=15, wrap="word", state="disabled")
        self.log.grid(row=8, column=0, columnspan=3, sticky="nsew")
        scrollbar = ttk.Scrollbar(frame, command=self.log.yview)
        scrollbar.grid(row=8, column=3, sticky="ns")
        self.log.configure(yscrollcommand=scrollbar.set)

        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(8, weight=1)

    def _choose_output(self) -> None:
        selected = filedialog.asksaveasfilename(
            title="Save patio patterns",
            initialfile=Path(self.output.get()).name,
            defaultextension=".pdf",
            filetypes=(("PDF files", "*.pdf"),),
        )
        if selected:
            self.output.set(selected)

    def _start_generation(self) -> None:
        try:
            command = build_command(
                self.width.get(), self.height.get(), self.patterns.get(),
                self.output.get(), self.monochrome.get(),
            )
        except ValueError as exc:
            messagebox.showerror("Check your settings", str(exc))
            return

        self._replace_log("Starting generator…\n\n")
        self.status.set("Generating — larger patios may take a while…")
        self.generate_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
        threading.Thread(target=self._run_generator, args=(command,), daemon=True).start()
        self.root.after(100, self._poll_messages)

    def _run_generator(self, command: list[str]) -> None:
        try:
            self.process = subprocess.Popen(
                command, cwd=APP_DIR, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            assert self.process.stdout is not None
            for line in self.process.stdout:
                self.messages.put(("log", line))
            self.messages.put(("done", self.process.wait()))
        except Exception as exc:
            self.messages.put(("error", str(exc)))

    def _poll_messages(self) -> None:
        done = False
        while True:
            try:
                kind, value = self.messages.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self._append_log(str(value))
            elif kind == "done":
                done = True
                self._finish(int(value))
            else:
                done = True
                self._append_log(f"\nCould not start generator: {value}\n")
                self._finish(1)
        if not done:
            self.root.after(100, self._poll_messages)

    def _finish(self, return_code: int) -> None:
        self.generate_button.configure(state="normal")
        output_exists = Path(self.output.get()).with_suffix(".pdf").exists()
        if return_code == 0 and output_exists:
            self.status.set("Finished — your PDF is ready.")
            self.open_button.configure(state="normal")
        else:
            self.status.set("Generation did not finish. See the details below.")

    def _open_pdf(self) -> None:
        webbrowser.open(Path(self.output.get()).with_suffix(".pdf").resolve().as_uri())

    def _replace_log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.insert("end", text)
        self.log.configure(state="disabled")

    def _append_log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")


def main(window_factory: Callable[[], tk.Tk] = tk.Tk) -> None:
    root = window_factory()
    PatioGeneratorUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
