"""The settings list behind the settings window (launcher.py) and the runner that starts main.py."""
import glob
import json
import os
import re
import sys
import tempfile
import time
import unittest

from vision import settings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOT_IN_WINDOW = {"VA_RECORD_DIR", "VA_PROFILE_DIR"}          # folders: left to the defaults or a terminal


def code_settings():
    """{env name: default} for every VA_ setting main.py and vision/ read, as the code reads them."""
    found = {}
    for path in [os.path.join(ROOT, "main.py")] + glob.glob(os.path.join(ROOT, "vision", "**", "*.py"), recursive=True):
        text = open(path).read()
        for name in re.findall(r'"(VA_[A-Z_]+)"', text):
            found.setdefault(name, None)
        for name, default in re.findall(r'os\.environ\.get\("(VA_[A-Z_]+)", "([^"]*)"\)', text):
            found[name] = default
        for name in re.findall(r'env_on\("(VA_[A-Z_]+)"\)', text):      # env_on without a default: off
            found[name] = found[name] or "off"
    return found


class ListTests(unittest.TestCase):
    def test_every_setting_the_code_reads_is_in_the_window(self):
        missing = set(code_settings()) - set(settings.BY_ENV) - NOT_IN_WINDOW
        self.assertEqual(missing, set(), "add these to vision/settings.py SETTINGS")

    def test_defaults_match_the_code(self):
        for name, default in code_settings().items():
            if default is not None and name in settings.BY_ENV:
                self.assertEqual(settings.BY_ENV[name].default, default, name)
        self.assertEqual(settings.BY_ENV["VA_SPEECH"].default, "on")
        self.assertEqual(settings.BY_ENV["VA_STRENGTH_GUARD"].default, "contradiction")
        from vision.target_selection import BASELINE, METHODS
        self.assertEqual(set(settings.BY_ENV["VA_TARGET_SELECTION"].choices), {BASELINE, *METHODS})
        from vision.products.verification_guard import GUARD_MODES
        self.assertEqual(set(settings.BY_ENV["VA_STRENGTH_GUARD"].choices), set(GUARD_MODES))

    def test_every_setting_is_explained_and_grouped(self):
        for s in settings.SETTINGS:
            self.assertTrue(s.label and s.help and s.group in settings.GROUPS, s.env)
            self.assertIn(s.default, s.choices or (s.default,), s.env)
            for other, _ in s.requires:
                self.assertIn(other, settings.BY_ENV)


class RuleTests(unittest.TestCase):
    def test_validate(self):
        self.assertEqual(settings.validate(settings.defaults()), {})
        problems = settings.validate({"VA_AUTO": "yes", "VA_CAMERA_INDEX": "one", "VA_RECORD_TAGS": "colour=red",
                                      "VA_NOPE": "1"})
        self.assertEqual(set(problems), {"VA_AUTO", "VA_CAMERA_INDEX", "VA_RECORD_TAGS", "VA_NOPE"})
        self.assertEqual(settings.validate({"VA_RECORD_TAGS": "product_ndc=63981-604 angle=0"}), {})

    def test_dependencies(self):
        values = settings.defaults()
        self.assertTrue(settings.enabled("VA_AUTO", values))
        self.assertFalse(settings.enabled("VA_AUTO_OBJECTS", values))              # needs VA_AUTO=on
        self.assertTrue(settings.enabled("VA_AUTO_OBJECTS", dict(values, VA_AUTO="on")))
        no_tracking = dict(values, VA_TRACKING="off", VA_AUTO="on")
        for env in ("VA_AUTO", "VA_AUTO_OBJECTS", "VA_MULTI_FRAME"):
            self.assertFalse(settings.enabled(env, no_tracking), env)
        self.assertFalse(settings.enabled("VA_RECORD_TAGS", values))

    def test_save_only_changes_and_load_ignores_bad_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.json")
            self.assertEqual(settings.load(path), settings.defaults())               # no file yet
            changed = settings.save(dict(settings.defaults(), VA_AUTO="on", VA_CAMERA_INDEX="1"), path)
            self.assertEqual(changed, {"VA_AUTO": "on", "VA_CAMERA_INDEX": "1"})
            self.assertEqual(settings.load(path)["VA_AUTO"], "on")
            with self.assertRaises(ValueError):
                settings.save(dict(settings.defaults(), VA_AUTO="yes"), path)
            with open(path, "w") as f:
                json.dump({"VA_AUTO": "yes", "VA_SPEECH": "off", "VA_GONE": "1"}, f)
            loaded = settings.load(path)
            self.assertEqual((loaded["VA_AUTO"], loaded["VA_SPEECH"]), ("off", "off"))   # bad -> default
            with open(path, "w") as f:
                f.write("not json")
            self.assertEqual(settings.load(path), settings.defaults())

    def test_environment_and_command_line(self):
        values = dict(settings.defaults(), VA_AUTO="on", VA_RECORD_TAGS="angle=0 glare=none")
        env = settings.to_env(values, base={"PATH": "/bin", "VA_AUTO": "off"})
        self.assertEqual((env["PATH"], env["VA_AUTO"], env["VA_TRACKING"]), ("/bin", "on", "on"))
        self.assertNotIn("VA_RECORD_TAGS", settings.to_env(settings.defaults(), base={"VA_RECORD_TAGS": "x"}))
        self.assertEqual(settings.command_line(values), 'VA_AUTO=on VA_RECORD_TAGS="angle=0 glare=none" python main.py')
        self.assertEqual(settings.command_line(settings.defaults()), "python main.py")


FAKE_MAIN = ("import os, sys, time\n"
             "print('VA_AUTO', os.environ.get('VA_AUTO'), flush=True)\n"
             "try:\n    time.sleep(30)\nexcept KeyboardInterrupt:\n    print('clean stop', flush=True)\n")


class RunnerTests(unittest.TestCase):
    def wait_for(self, runner, text, seconds=10):
        lines, end = [], time.time() + seconds
        while time.time() < end:
            lines += runner.drain()
            if any(text in line for line in lines):
                return lines
            time.sleep(0.05)
        self.fail(f"{text!r} not in {lines}")

    def test_start_with_the_settings_and_stop_like_ctrl_c(self):
        runner = settings.Runner(command=(sys.executable, "-u", "-c", FAKE_MAIN))
        runner.start(dict(settings.defaults(), VA_AUTO="on"))
        self.assertTrue(runner.running)
        self.wait_for(runner, "VA_AUTO on")
        with self.assertRaises(RuntimeError):
            runner.start(settings.defaults())
        self.assertEqual(runner.stop(), 0)
        lines = self.wait_for(runner, "ended with code 0")
        if os.name == "posix":
            self.assertIn("clean stop", lines)
        self.assertFalse(runner.running)
        self.assertIsNone(runner.stop())

    def test_invalid_settings_are_not_started(self):
        runner = settings.Runner(command=(sys.executable, "-c", "pass"))
        with self.assertRaises(ValueError):
            runner.start(dict(settings.defaults(), VA_CAMERA_INDEX="x"))
        self.assertIsNone(runner.process)


try:
    import tkinter
    _root = tkinter.Tk()
    _root.destroy()
    HAVE_TK = True
except Exception:                                      # no tkinter, or no display
    HAVE_TK = False


@unittest.skipUnless(HAVE_TK, "tkinter with a display is needed for the window")
class WindowTests(unittest.TestCase):
    def test_the_window_greys_out_saves_and_runs(self):
        import tkinter
        import launcher
        root = tkinter.Tk()
        self.addCleanup(root.destroy)
        with tempfile.TemporaryDirectory() as tmp:
            runner = settings.Runner(command=(sys.executable, "-u", "-c", FAKE_MAIN))
            w = launcher.SettingsWindow(root, runner, path=os.path.join(tmp, "s.json"))
            self.assertEqual(set(w.vars), set(settings.BY_ENV))
            w.vars["VA_TRACKING"].set("off")
            root.update()
            self.assertTrue(w.widgets["VA_AUTO"].instate(["disabled"]))
            w.vars["VA_TRACKING"].set("on")
            w.vars["VA_AUTO"].set("on")
            root.update()
            self.assertFalse(w.widgets["VA_AUTO_OBJECTS"].instate(["disabled"]))
            self.assertEqual(w.command.get(), "VA_AUTO=on python main.py")
            w.save()
            self.assertEqual(json.load(open(os.path.join(tmp, "s.json"))), {"VA_AUTO": "on"})
            w.start()
            self.assertTrue(runner.running)
            w.stop()
            self.assertEqual(w.status.get(), "Stopped.")
            w.reset()
            self.assertEqual(w.values(), settings.defaults())


if __name__ == "__main__":
    unittest.main()
