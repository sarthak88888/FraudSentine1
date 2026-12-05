import json
import os

import scripts.check_windows_replace as cw


def test_the_swap_succeeds_while_the_old_file_is_held_open_and_the_watcher_sees_it():
    r = cw.run(hold_s=0.4, retries=40, delay_s=0.05)
    assert r["error"] is None and r["served_version"] == 2 and r["watcher_saw_version"] == 2
    assert r["replace_attempts"] == r["blocked_attempts"] + 1                  # every blocked attempt was retried, then one success
    assert (r["blocked_attempts"] > 0) if os.name == "nt" else (r["blocked_attempts"] == 0)
    assert r["os"] == os.name and r["seconds"] >= 0


def test_the_command_line_reports_ok_and_exits_zero(capsys):
    assert cw.main(["--hold", "0.2"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out[: out.rindex("}") + 1])["served_version"] == 2 and "OK: served v2, watcher saw v2" in out


def test_a_swap_that_can_never_succeed_is_reported_not_hidden(monkeypatch):
    monkeypatch.setattr(cw.os, "replace", lambda s, d: (_ for _ in ()).throw(PermissionError("locked")))
    r = cw.run(hold_s=0.1, retries=3, delay_s=0.01)
    assert r["error"] and "after 3 attempts" in r["error"] and r["blocked_attempts"] == 3 and r["served_version"] == 1
    assert r["watcher_saw_version"] is None
