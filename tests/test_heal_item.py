"""Objet de soin au choix (potion par défaut, ou pain… choisi dans une capture).

    python tests/test_heal_item.py
"""
import os
os.environ["DOFUSAUTO_NO_JOURNAL"] = "1"      # les tests n'écrivent pas dans le vrai dossier logs
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2                      # noqa: E402
import numpy as np              # noqa: E402

FIX = ROOT / "tests" / "fixtures"
failures = 0


def check(ok, text):
    global failures
    print(f"[{'OK' if ok else 'ÉCHEC'}] {text}")
    failures += not ok


class _Cap:
    def __init__(self, img):
        self.img = img

    def grab(self):
        return self.img, (0, 0)


def main():
    import core.heal_item as hi
    import core.spells as sp
    import gui.app as app_mod
    import phases.p_vie as pv
    from core.config import Config
    from core.paths import ui_dir
    from core.vision import load_ui_templates
    from phases.base import Context

    tmp = Path(tempfile.mkdtemp())
    hi.spells_dir = lambda: tmp
    sp.spells_dir = lambda: tmp
    app_mod.spells_dir = lambda: tmp

    cfg = Config()
    check(cfg.heal_item_icon == "potion_vie" and cfg.heal_item_name == "potion", "par défaut : la potion de vie")

    scene = cv2.imdecode(np.fromfile(str(FIX / "27_hors_combat_vie_67.png"), np.uint8), cv2.IMREAD_COLOR)
    px, py = 1686, 442                                               # position de la potion dans cette capture
    crop = scene[py + 8:py + 38, px + 10:px + 50].copy()            # « un autre objet » : un morceau de l'icône
    hi.save_user_icon(crop)
    check((tmp / "conso_soin.png").is_file(), "l'image choisie est enregistrée dans le dossier spells (conso_soin.png)")
    check(sp.unused_icons({}) == [], "le nettoyage des icônes de sorts ne touche pas à l'objet de soin")

    pv._sleep = lambda s, stop: None
    clicks = []
    pv.inp.double_click = lambda x, y, gap_s=0.06: clicks.append((x, y))
    ui = load_ui_templates(ui_dir()) + load_ui_templates(tmp)

    def run(icon, name):
        clicks.clear()
        c = Config()
        c.heal_item_icon, c.heal_item_name = icon, name
        logs = []
        ctx = Context(c, _Cap(scene), [], ui, logs.append)
        res = pv.ensure_health(ctx, lambda: False)
        return res, list(clicks), logs

    res, cl, logs = run("potion_vie", "potion")
    check(cl and abs(cl[0][0] - (px + 30)) <= 2 and abs(cl[0][1] - (py + 21)) <= 2 and any("« potion »" in l for l in logs),
          f"potion par défaut : double clic sur la potion {cl[0] if cl else None}")
    res, cl, logs = run("conso_soin", "pain")
    check(cl and abs(cl[0][0] - (px + 30)) <= 2 and abs(cl[0][1] - (py + 23)) <= 3 and res == "fail",
          f"objet choisi : double clic sur CET objet {cl[0] if cl else None}, abandon propre quand le compteur ne bouge pas")
    check(any("J'utilise « pain »" in l for l in logs) and any("« pain » non utilisé" in l for l in logs)
          and not any("potion" in l.lower() for l in logs), "le journal parle de « pain », pas de potion")
    res, cl, logs = run("conso_inconnu", "pain")
    check(any("introuvable : j'utilise la potion" in l for l in logs) and cl
          and abs(cl[0][0] - (px + 30)) <= 2, "image de l'objet absente : retour automatique à la potion, avec avertissement")

    # l'interface
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    w = app_mod.MainWindow()
    w.cfg.heal_item_icon, w.cfg.heal_item_name = "potion_vie", "potion"
    w.set_heal_item(crop, "pain")
    check(w.cfg.heal_item_icon == "conso_soin" and w.cfg.heal_item_name == "pain" and w.heal_name.text() == "pain",
          "interface : objet choisi, nom « pain » enregistré dans la configuration")
    check(any(t.variant == "conso_soin" for t in w.ctx.ui_templates), "interface : l'image est rechargée tout de suite")
    check(w.heal_thumb.pixmap() is not None and not w.heal_thumb.pixmap().isNull(), "interface : l'aperçu s'affiche")
    w._reset_heal_item()
    check(w.cfg.heal_item_icon == "potion_vie" and w.cfg.heal_item_name == "potion" and not (tmp / "conso_soin.png").exists()
          and not any(t.variant == "conso_soin" for t in w.ctx.ui_templates), "interface : « Potion » rétablit la potion et supprime l'image choisie")
    w.deleteLater()

    print("RÉSULTAT : " + ("tous les tests réussis" if not failures else f"{failures} échec(s)"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
