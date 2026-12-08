"""Settings window for the Visual Assistant: choose settings, then start and stop main.py.

    python launcher.py

Every setting is shown with a short explanation (vision/settings.py). Start runs main.py with
the chosen settings, and its output appears in the window; Stop ends it like Ctrl+C, so the
camera is released and the last phrase finishes. Settings apply when main.py starts, so change
them, then Stop and Start again. "Save as default" keeps your choices in va_settings.json
(gitignored) for next time. A local window (tkinter, part of Python), not a web page.

Keyboard: Tab / Shift+Tab move between controls, Space toggles a checkbox,
Ctrl+Enter (Cmd+Enter on a Mac) starts, Escape stops.

On macOS with Homebrew's Python, tkinter is a separate package: brew install python-tk@3.15
(use your Python's version).
"""
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk

from vision import settings

POLL_MS = 100
WRAP = 430


class SettingsWindow:
    def __init__(self, root, runner=None, path=settings.SETTINGS_FILE):
        self.root, self.path = root, path
        self.runner = runner or settings.Runner()
        self.vars, self.widgets = {}, {}
        root.title("Visual Assistant settings")
        root.minsize(760, 560)
        values = settings.load(path)

        outer = ttk.Frame(root, padding=10)
        outer.pack(fill="both", expand=True)
        left = self._scrollable(outer)                 # the settings list scrolls on small screens
        right = ttk.Frame(outer)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))

        for group in settings.GROUPS:
            frame = ttk.LabelFrame(left, text=group, padding=(8, 4))
            frame.pack(fill="x", pady=4)
            for setting in (s for s in settings.SETTINGS if s.group == group):
                self._add_row(frame, setting, values[setting.env])

        buttons = ttk.Frame(right)
        buttons.pack(fill="x")
        self.start_button = ttk.Button(buttons, text="Start", command=self.start)
        self.stop_button = ttk.Button(buttons, text="Stop", command=self.stop)
        self.start_button.pack(side="left")
        self.stop_button.pack(side="left", padx=4)
        ttk.Button(buttons, text="Save as default", command=self.save).pack(side="left", padx=4)
        ttk.Button(buttons, text="Reset to defaults", command=self.reset).pack(side="left")

        ttk.Label(right, text="Same settings from a terminal:").pack(anchor="w", pady=(10, 0))
        self.command = tk.StringVar()
        ttk.Entry(right, textvariable=self.command, state="readonly").pack(fill="x")
        self.status = tk.StringVar(value="Not running.")
        ttk.Label(right, textvariable=self.status).pack(anchor="w", pady=(8, 2))
        self.output = scrolledtext.ScrolledText(right, height=20, width=60, state="disabled", wrap="word")
        self.output.pack(fill="both", expand=True)

        for sequence in ("<Control-Return>", "<Command-Return>"):
            try:
                root.bind(sequence, lambda e: self.start())
            except tk.TclError:
                pass                                       # <Command-...> only exists on macOS
        root.bind("<Escape>", lambda e: self.stop())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        root.after(POLL_MS, self.poll)

    def _scrollable(self, parent):
        """A vertically scrolling frame (mouse wheel / trackpad too) for the settings list."""
        holder = ttk.Frame(parent)
        holder.pack(side="left", fill="y")
        canvas = tk.Canvas(holder, highlightthickness=0, width=WRAP + 60)
        bar = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(side="left", fill="y", expand=True)
        bar.pack(side="left", fill="y")

        def wheel(event):
            if event.num in (4, 5):                    # X11
                canvas.yview_scroll(-1 if event.num == 4 else 1, "units")
            elif event.delta:                          # macOS: small deltas; Windows: multiples of 120
                step = -event.delta if abs(event.delta) < 120 else -event.delta // 120
                canvas.yview_scroll(step, "units")
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            canvas.bind_all(sequence, lambda e: wheel(e) if str(e.widget).startswith(str(holder)) else None)
        self.settings_canvas = canvas
        return inner

    def _add_row(self, frame, setting, value):
        row = ttk.Frame(frame)
        row.pack(fill="x", pady=2)
        var = tk.StringVar(value=value)
        var.trace_add("write", lambda *a: self.refresh())
        self.vars[setting.env] = var
        if setting.choices == settings.ON_OFF:
            widget = ttk.Checkbutton(row, text=setting.label, variable=var, onvalue="on", offvalue="off")
            widget.pack(anchor="w")
        else:
            line = ttk.Frame(row)
            line.pack(fill="x")
            ttk.Label(line, text=setting.label + ":").pack(side="left")
            if setting.choices:
                widget = ttk.Combobox(line, textvariable=var, values=setting.choices, state="readonly", width=20)
            else:
                widget = ttk.Entry(line, textvariable=var, width=8 if setting.env == "VA_CAMERA_INDEX" else 34)
            widget.pack(side="left", padx=4)
        ttk.Label(row, text=setting.help, wraplength=WRAP, foreground="#555555").pack(anchor="w", padx=(22, 0))
        self.widgets[setting.env] = widget

    def values(self):
        return {env: var.get() for env, var in self.vars.items()}

    def refresh(self):
        """Grey out settings that don't apply; update the command line and the buttons."""
        values = self.values()
        for env, widget in self.widgets.items():
            on = settings.enabled(env, values)
            if isinstance(widget, ttk.Combobox):
                widget.configure(state="readonly" if on else "disabled")
            else:
                widget.state(["!disabled"] if on else ["disabled"])
        self.command.set(settings.command_line(values))
        running = self.runner.running
        self.start_button.state(["disabled"] if running else ["!disabled"])
        self.stop_button.state(["!disabled"] if running else ["disabled"])

    def write(self, line):
        self.output.configure(state="normal")
        self.output.insert("end", line + "\n")
        self.output.see("end")
        self.output.configure(state="disabled")

    def start(self):
        if self.runner.running:
            return
        try:
            self.runner.start(self.values())
        except ValueError as error:
            self.status.set(f"Not started: {error}")
            messagebox.showerror("Can't start", str(error), parent=self.root)
            return
        self.status.set("Running. Settings apply at start: Stop and Start again after changing them.")
        self.write(f"$ {settings.command_line(self.values())}")
        self.refresh()

    def stop(self):
        if self.runner.running:
            self.status.set("Stopping...")
            self.root.update_idletasks()
            self.runner.stop()
            self.status.set("Stopped.")
        self.refresh()

    def save(self):
        try:
            changed = settings.save(self.values(), self.path)
        except ValueError as error:
            self.status.set(f"Not saved: {error}")
            messagebox.showerror("Can't save", str(error), parent=self.root)
            return
        self.status.set(f"Saved {len(changed)} setting(s) that differ from the defaults.")

    def reset(self):
        for env, value in settings.defaults().items():
            self.vars[env].set(value)
        self.status.set("Defaults restored (not saved).")

    def poll(self):
        for line in self.runner.drain():
            self.write(line)
        if not self.runner.running and self.status.get().startswith("Running"):
            self.status.set("main.py has ended (see the output).")
        self.refresh()
        self.root.after(POLL_MS, self.poll)

    def close(self):
        self.runner.stop()
        self.root.destroy()


def main():
    root = tk.Tk()
    SettingsWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
