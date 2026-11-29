"""Pluggable controller output backends for RPCS3 companion.

Backends:
  - dryrun   : Prints live telemetry & predicted controls without touching input.
  - vgamepad : Windows ViGEmBus Xbox 360 virtual controller (full analog sticks + 138/255 2nd-stage QB triggers!).
  - keyboard : Cross-platform keyboard output for RPCS3's built-in Keyboard Pad Handler (zero drivers on macOS!).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ControlLayout:
    """Logical ACFA action -> XInput/PS3 button mapping."""
    left_blade: str
    right_blade: str
    boost: str
    qb: str
    ob: str


LAYOUTS: dict[str, ControlLayout] = {
    # Regular-A: L2=Boost, R2=QB, Square=L-Arm, Cross=R-Arm, Triangle=OB
    "regular_a": ControlLayout(left_blade="X", right_blade="A", boost="LT", qb="RT", ob="Y"),
    # Regular-B: L2=L-Arm, R2=R-Arm, Cross=Boost, Square=QB, L3=OB
    "regular_b": ControlLayout(left_blade="LT", right_blade="RT", boost="A", qb="X", ob="L3"),
    # Simple: L1=L-Arm, R1=R-Arm, L2=Boost, R2=QB, Triangle=OB
    "simple": ControlLayout(left_blade="LB", right_blade="RB", boost="LT", qb="RT", ob="Y"),
}


class PadBackend:
    def apply(self, act: dict[str, float | int], layout: ControlLayout) -> None:
        raise NotImplementedError

    def neutral(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        self.neutral()


class DryRunBackend(PadBackend):
    def apply(self, act: dict[str, float | int], layout: ControlLayout) -> None:
        pass

    def neutral(self) -> None:
        pass


class VGamepadBackend(PadBackend):
    """Windows ViGEmBus Xbox 360 virtual gamepad (`pip install vgamepad`)."""

    def __init__(self) -> None:
        import vgamepad as vg  # type: ignore

        self.vg = vg
        self.pad = vg.VX360Gamepad()
        self.btn_map = {
            "A": vg.XUSB_BUTTON.XUSB_GAMEPAD_A,
            "B": vg.XUSB_BUTTON.XUSB_GAMEPAD_B,
            "X": vg.XUSB_BUTTON.XUSB_GAMEPAD_X,
            "Y": vg.XUSB_BUTTON.XUSB_GAMEPAD_Y,
            "LB": vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER,
            "RB": vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER,
            "L3": vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_THUMB,
            "R3": vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_THUMB,
        }

    def apply(self, act: dict[str, float | int], layout: ControlLayout) -> None:
        self.pad.reset()
        self.pad.left_joystick_float(float(act["lx"]), float(act["ly"]))
        self.pad.right_joystick_float(float(act["rx"]), float(act["ry"]))

        lt, rt = 0, 0

        def press(code: str, pressure: int = 255) -> None:
            nonlocal lt, rt
            if code == "LT":
                lt = max(lt, pressure)
            elif code == "RT":
                rt = max(rt, pressure)
            elif code in self.btn_map:
                self.pad.press_button(self.btn_map[code])

        if act["l_blade"]:
            press(layout.left_blade)
        if act["r_blade"]:
            press(layout.right_blade)
        if act["boost"]:
            press(layout.boost)
        if act["ob"]:
            press(layout.ob)
        qb_cls = int(act["qb_cls"])
        if qb_cls == 1:
            press(layout.qb, 138)  # 2nd-stage QB half-press!
        elif qb_cls == 2:
            press(layout.qb, 255)  # full-press QB!

        self.pad.left_trigger(lt)
        self.pad.right_trigger(rt)
        self.pad.update()

    def neutral(self) -> None:
        self.pad.reset()
        self.pad.update()


class KeyboardBackend(PadBackend):
    """Cross-platform keyboard output for RPCS3 Keyboard Pad Handler (`pip install pynput`).

    Default RPCS3 Keyboard mapping:
      Left Stick: W/A/S/D | Right Stick: I/J/K/L
      LT=Q, RT=E, LB=1, RB=3, X(Square)=Z, A(Cross)=X, B(Circle)=C, Y(Triangle)=V, L3=Shift
    """

    KEY_MAP = {
        "LS_UP": "w", "LS_DOWN": "s", "LS_LEFT": "a", "LS_RIGHT": "d",
        "RS_UP": "i", "RS_DOWN": "k", "RS_LEFT": "j", "RS_RIGHT": "l",
        "LT": "q", "RT": "e", "LB": "1", "RB": "3",
        "X": "z", "A": "x", "B": "c", "Y": "v", "L3": "f", "R3": "r",
    }

    def __init__(self) -> None:
        from pynput.keyboard import Controller  # type: ignore

        self.kb = Controller()
        self.held: set[str] = set()

    def _sync(self, want: set[str]) -> None:
        for k in list(self.held - want):
            self.kb.release(k)
            self.held.discard(k)
        for k in list(want - self.held):
            self.kb.press(k)
            self.held.add(k)

    def apply(self, act: dict[str, float | int], layout: ControlLayout) -> None:
        want: set[str] = set()
        lx, ly, rx, ry = float(act["lx"]), float(act["ly"]), float(act["rx"]), float(act["ry"])
        if ly > 0.30: want.add(self.KEY_MAP["LS_UP"])
        elif ly < -0.30: want.add(self.KEY_MAP["LS_DOWN"])
        if lx > 0.30: want.add(self.KEY_MAP["LS_RIGHT"])
        elif lx < -0.30: want.add(self.KEY_MAP["LS_LEFT"])
        if ry > 0.25: want.add(self.KEY_MAP["RS_UP"])
        elif ry < -0.25: want.add(self.KEY_MAP["RS_DOWN"])
        if rx > 0.20: want.add(self.KEY_MAP["RS_RIGHT"])
        elif rx < -0.20: want.add(self.KEY_MAP["RS_LEFT"])

        if act["l_blade"] and layout.left_blade in self.KEY_MAP:
            want.add(self.KEY_MAP[layout.left_blade])
        if act["r_blade"] and layout.right_blade in self.KEY_MAP:
            want.add(self.KEY_MAP[layout.right_blade])
        if act["boost"] and layout.boost in self.KEY_MAP:
            want.add(self.KEY_MAP[layout.boost])
        if act["ob"] and layout.ob in self.KEY_MAP:
            want.add(self.KEY_MAP[layout.ob])
        if int(act["qb_cls"]) > 0 and layout.qb in self.KEY_MAP:
            want.add(self.KEY_MAP[layout.qb])
        self._sync(want)

    def neutral(self) -> None:
        self._sync(set())


def make_backend(name: str) -> PadBackend:
    if name == "dryrun":
        return DryRunBackend()
    if name == "vgamepad":
        return VGamepadBackend()
    if name == "keyboard":
        return KeyboardBackend()
    raise ValueError(f"Unknown backend: {name}")
