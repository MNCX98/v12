"""config.json : une valeur du mauvais type ne doit plus faire planter le programme plus tard.

    python tests/test_config.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["DOFUSAUTO_NO_JOURNAL"] = "1"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import config as C   # noqa: E402

failures = 0


def check(ok, text):
    global failures
    print(f"[{'OK' if ok else 'ÉCHEC'}] {text}")
    failures += not ok


def write(data) -> Path:
    p = Path(tempfile.mkdtemp()) / "config.json"
    p.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return p


def main():
    d = C.Config()
    c = C.load_config(Path(tempfile.mkdtemp()) / "absent.json")
    check(c.load_warnings == [] and c.threshold == d.threshold, "fichier absent : réglages par défaut, aucun avertissement")

    c = C.load_config(write({"threshold": 0.85, "edge_margin_pct": 8, "return_enabled": True, "heal_item_name": "pain"}))
    check((c.threshold, c.edge_margin_pct, c.return_enabled, c.heal_item_name) == (0.85, 8, True, "pain") and not c.load_warnings,
          "valeurs correctes : lues telles quelles, aucun avertissement")

    c = C.load_config(write({"threshold": "abc", "return_after_s": "beaucoup", "heal_enabled": "peut-être",
                             "window_title_contains": 123, "edge_margin_pct": 7.5, "cooldown_after_click_s": None}))
    check(c.threshold == d.threshold and c.return_after_s == d.return_after_s and c.heal_enabled == d.heal_enabled
          and c.window_title_contains == d.window_title_contains and c.edge_margin_pct == d.edge_margin_pct
          and c.cooldown_after_click_s == d.cooldown_after_click_s,
          "valeurs invalides (texte, nombre à virgule pour un entier, vide…) : remplacées par les valeurs par défaut")
    check(len(c.load_warnings) == 6 and "threshold" in c.load_warnings[0] and "valeur par défaut" in c.load_warnings[0],
          f"un avertissement par valeur invalide ({len(c.load_warnings)}) : « {c.load_warnings[0][:90]}… »")

    c = C.load_config(write({"threshold": "0,85", "edge_margin_pct": "8", "scan_interval_ms": 700.0,
                             "return_enabled": "true", "heal_enabled": 0, "inconnue": 5}))
    check((c.threshold, c.edge_margin_pct, c.scan_interval_ms, c.return_enabled, c.heal_enabled) == (0.85, 8, 700, True, False)
          and not c.load_warnings, "conversions raisonnables : « 0,85 », « 8 », 700.0, « true », 0 ; clé inconnue ignorée")
    check(isinstance(c.edge_margin_pct, int) and isinstance(c.scan_interval_ms, int), "les entiers restent des entiers")

    for bad, label in (("{ pas du json", "JSON abîmé"), ("[1, 2, 3]", "JSON qui n'est pas un objet")):
        c = C.load_config(write(bad))
        check(c.threshold == d.threshold and len(c.load_warnings) == 1 and "illisible" in c.load_warnings[0],
              f"{label} : réglages par défaut + un avertissement")

    p = Path(tempfile.mkdtemp()) / "out.json"
    C.save_config(c, p)
    check("load_warnings" not in json.loads(p.read_text(encoding="utf-8")), "les avertissements ne sont jamais écrits dans config.json")

    # la fenêtre affiche les avertissements dans le journal
    from PySide6.QtWidgets import QApplication
    import gui.app as app_mod
    app = QApplication.instance() or QApplication([])
    bad_cfg = C.load_config(write({"threshold": "abc"}))
    old = app_mod.load_config
    app_mod.load_config = lambda path: bad_cfg
    try:
        win = app_mod.MainWindow()
    finally:
        app_mod.load_config = old
    text = win.logbox.toPlainText()
    check("⚠ config.json : la valeur de « threshold »" in text, "la fenêtre affiche l'avertissement dans son journal au démarrage")
    win.deleteLater()

    print("RÉSULTAT : " + ("tous les tests réussis" if not failures else f"{failures} échec(s)"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
