"""Journal des clics, détection de changement de carte, retour sur la carte d'origine, branchement dans la boucle.

    python tests/test_map_return.py
Tout est simulé (fausse horloge, faux clics, fausses captures) : aucune attente réelle, aucun clic réel.
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ["DOFUSAUTO_NO_JOURNAL"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIX = ROOT / "tests" / "fixtures"

import cv2                       # noqa: E402
import numpy as np               # noqa: E402

from core import mapwatch as mw  # noqa: E402
from core.config import Config   # noqa: E402
from phases import mapguard, p_retour, runner   # noqa: E402
from phases.base import Context  # noqa: E402
from phases.p1_recherche import ScanOutcome     # noqa: E402

failures = 0
AREA = (316, 90, 1600, 967)


def check(ok, text):
    global failures
    print(f"[{'OK' if ok else 'ÉCHEC'}] {text}")
    failures += not ok


def img(name):
    return cv2.imdecode(np.fromfile(str(FIX / name), np.uint8), cv2.IMREAD_COLOR)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


class Journal:
    def __init__(self):
        self.lines = []

    def trace(self, m):
        self.lines.append(m)

    def write(self, m):
        self.lines.append(m)


class Cap:
    def __init__(self, scene):
        self.scene = scene
        self.viewport = SimpleNamespace(log_hook=None)

    def grab(self):
        return self.scene, (0, 0)


def make_ctx(scene, **cfg_over):
    cfg = Config()
    cfg.return_enabled, cfg.return_after_s, cfg.return_check_map = True, 300, True     # scénarios avec vérification du décor
    for k, v in cfg_over.items():
        setattr(cfg, k, v)
    logs = []
    ctx = Context(cfg, Cap(scene), [], [], logs.append)
    ctx.journal = Journal()
    return ctx, logs


def part_geometry():
    check(mw.rel_position(AREA, 316, 90) == (0.0, 0.0) and mw.rel_position(AREA, 1600, 967) == (100.0, 100.0),
          "position en % : coins haut gauche (0, 0) et bas droit (100, 100)")
    px, py = mw.rel_position(AREA, 316 + 0.03 * 1284, 90 + 0.5 * 877)
    side, dist = mw.nearest_side(px, py)
    check(side == "gauche" and abs(dist - 3) < 0.1, f"clic à 3 % du bord gauche : bord le plus proche = {side} ({dist:.1f} %)")
    check(mw.nearest_side(50, 98)[0] == "bas" and mw.nearest_side(97, 40)[0] == "droite" and mw.nearest_side(40, 4)[0] == "haut",
          "bord le plus proche : haut, bas, droite reconnus")
    check([mw.opposite(s) for s in mw.SIDES] == ["droite", "gauche", "bas", "haut"], "bord opposé")
    pts = mw.border_points(AREA, "droite")
    check(len(pts) == 3 and all(abs(x - (1600 - 1284 * 0.025)) < 2 for x, _ in pts) and pts[0][1] == 90 + 877 // 2,
          f"points du bord droit : {pts}")
    check(all(abs(y - (90 + 877 * 0.025)) < 2 for _, y in mw.border_points(AREA, "haut")), "points du bord haut")


def part_signature():
    a, a2, b = img("32_ennemi_cache_arc.png"), img("35_deplacement_tour1.png"), img("33_bord_haut_entoure_1.png")
    c = img("27_hors_combat_vie_67.png")
    sa, sa2, sb, sc = (mw.signature(x) for x in (a, a2, b, c))
    d_same, d_diff, d_far = mw.distance(sa, sa2), mw.distance(sa, sb), mw.distance(sa, sc)
    check(sa.nbytes < 5000, f"la signature est minuscule : {sa.shape} = {sa.nbytes} octets")
    check(d_same < mw.CHANGE_THRESHOLD, f"même carte (en combat, personnages et sorts différents) : écart {d_same:.1f} < {mw.CHANGE_THRESHOLD:.0f}")
    check(d_diff >= mw.CHANGE_THRESHOLD, f"deux cartes différentes en combat (cas le plus difficile, cases plates) : écart {d_diff:.1f}")
    check(d_far > 30, f"carte normale hors combat contre carte de combat : écart {d_far:.1f}")
    check(mw.signature(np.zeros((10, 10, 3), np.uint8)) is None and mw.signature(None) is None, "image inutilisable : pas de signature")


def part_guard():
    ctx, _ = make_ctx(img("32_ennemi_cache_arc.png"))
    ctx.last_area = AREA
    mapguard.trace_click(ctx, "monstre", 316 + 0.03 * 1284, 90 + 0.5 * 877)
    line = ctx.journal.lines[-1]
    check("[monstre]" in line and "3 % depuis la gauche" in line and "50 % depuis le haut" in line and "bord le plus proche : gauche" in line,
          f"journal d'un clic : « {line} »")
    check(ctx.last_click["side"] == "gauche" and abs(ctx.last_click["dist"] - 3) < 0.1, "dernier clic mémorisé (bord, distance)")
    ctx2 = Context(Config(), Cap(None))              # sans journal, sans zone connue
    mapguard.trace_click(ctx2, "placement", 10, 10)
    check(ctx2.last_click["side"] is None, "zone de jeu inconnue : pas d'erreur, clic noté sans position")

    a, a2, c = img("32_ennemi_cache_arc.png"), img("35_deplacement_tour1.png"), img("27_hors_combat_vie_67.png")
    ctx, _ = make_ctx(a)
    ctx.last_area = AREA
    mapguard.trace_click(ctx, "monstre", 340, 500)
    n0 = len(ctx.journal.lines)
    mapguard.watch_map(ctx, a)
    mapguard.watch_map(ctx, a2)
    check(len(ctx.journal.lines) == n0 and not ctx.stats, "même carte : rien d'inutile dans le journal")
    clock = Clock()
    mapguard.time = clock
    mapguard.watch_map(ctx, c)
    last = ctx.journal.lines[-1]
    check("CHANGEMENT DE CARTE probable" in last and "[monstre]" in last and ctx.stats.get("map_changes") == 1,
          f"changement de carte détecté et relié au dernier clic : « {last[:120]}… »")
    mapguard.watch_map(ctx, a)
    check(ctx.stats.get("map_changes") == 1, "le chargement d'une carte (deux écarts de suite) n'est compté qu'une fois")
    import time as real_time
    mapguard.time = real_time


def run_return(scenario):
    """Joue try_return avec une fausse horloge. scenario : dict de réglages du faux monde."""
    origin, other = img("32_ennemi_cache_arc.png"), img("27_hors_combat_vie_67.png")
    cap_scene = other if scenario.get("away", True) else origin
    ctx, logs = make_ctx(cap_scene, **scenario.get("cfg", {}))
    ctx.last_area = AREA
    ctx.ref_sig = None if scenario.get("no_ref") else mw.signature(origin)
    if "click" in scenario:
        side, dist = scenario["click"]
        ctx.last_click = {"kind": "monstre", "side": side, "dist": dist, "t": 0}
    clicks = []
    clock = Clock()

    def fake_click(x, y):
        clicks.append((x, y))
        if scenario.get("click_works", True) and len(clicks) >= scenario.get("works_at_click", 1):
            ctx.capture.scene = origin                           # la carte change : on est de retour
    p_retour.time, p_retour.inp.click = clock, fake_click
    p_retour.scan = lambda scene, tpl, thr: SimpleNamespace(
        detections=[1] if (scenario.get("monsters", True) and scene is origin) else [])
    stop = scenario.get("stop_after_clicks")
    should_stop = (lambda: len(clicks) >= stop) if stop is not None else (lambda: False)
    verdict = p_retour.try_return(ctx, should_stop)
    return verdict, clicks, logs, ctx


def part_return():
    c = Config()
    check(c.return_enabled is False and c.return_check_map is False and c.return_after_s == 300,
          "par défaut : retour désactivé, version simple (sans vérification du décor), délai 300 s")
    v, cl, logs, _ = run_return({})
    check(v == "none" and not cl and "je ne sais pas où" in logs[-1], "aucun clic connu : je continue de chercher")
    v, cl, logs, _ = run_return({"click": ("gauche", 40.0)})
    check(v == "none" and not cl and "loin des bords" in logs[-1], "dernier clic au milieu de la carte : je continue de chercher, aucun clic")
    v, cl, logs, _ = run_return({"click": ("gauche", 3.0), "away": False})
    check(v == "none" and not cl and "n'a pas changé" in logs[-1], "bord proche mais décor inchangé : je reste, aucun clic")
    v, cl, logs, _ = run_return({"click": ("gauche", 3.0), "no_ref": True})
    check(v == "none" and not cl, "pas de décor de référence : je continue de chercher, aucun clic")

    v, cl, logs, ctx = run_return({"click": ("gauche", 3.0)})
    check(v == "ok" and len(cl) == 1 and cl[0][0] > 1500 and cl[0][1] == 90 + 877 // 2,
          f"sorti par la gauche : clic sur le bord DROIT {cl[0] if cl else None}, retour réussi")
    check(ctx.stats.get("returns") == 1 and ctx.stats.get("returns_ok") == 1, "compteurs de session : 1 retour tenté, 1 réussi")
    v, cl, logs, _ = run_return({"click": ("haut", 4.0)})
    check(v == "ok" and cl[0][1] > 900, f"sorti par le haut : clic sur le bord BAS {cl[0] if cl else None}")
    v, cl, logs, _ = run_return({"click": ("droite", 5.0)})
    check(v == "ok" and cl[0][0] < 400, f"sorti par la droite : clic sur le bord GAUCHE {cl[0] if cl else None}")
    v, cl, logs, _ = run_return({"click": ("gauche", 3.0), "works_at_click": 2})
    check(v == "ok" and len(cl) == 2 and any("un autre point" in l for l in logs),
          "première case du bord bloquée : j'essaie un autre point, puis retour réussi")
    v, cl, logs, _ = run_return({"click": ("gauche", 3.0), "click_works": False})
    check(v == "fail" and len(cl) == 3, f"bord impossible à franchir : {len(cl)} essais puis échec (arrêt du programme)")
    v, cl, logs, _ = run_return({"click": ("gauche", 3.0), "monsters": False})
    check(v == "fail" and len(cl) == 1, "carte changée mais aucun monstre : échec (arrêt du programme)")
    v, cl, logs, _ = run_return({"click": ("gauche", 3.0), "stop_after_clicks": 1, "click_works": False})
    check(v == "stop", "F12 pendant le retour : arrêt immédiat")
    v, cl, logs, _ = run_return({"click": ("gauche", 3.0), "away": False, "click_works": False, "cfg": {"return_check_map": False}})
    check(v == "fail" and len(cl) == 3, "version simple (sans vérification du décor) : il tente le retour dès que le dernier clic était près du bord")
    v, cl, logs, _ = run_return({"click": ("gauche", 3.0), "away": False, "click_works": False})
    check(v == "none" and not cl, "avec vérification du décor (option cochée) : même situation, aucun clic")
    check(p_retour.CLICK_WAIT_S <= 10 and p_retour.MONSTER_WAIT_S <= 20, "attentes courtes (pas de blocage)")


def run_loop(cfg_over, verdicts, until=1000.0, detection_script=None):
    clock = Clock()
    t0 = clock.t
    runner.time = clock
    calls = []
    cfg = Config()
    cfg.unload_enabled = cfg.heal_enabled = False
    cfg.scan_interval_ms = 1000
    for k, v in cfg_over.items():
        setattr(cfg, k, v)
    logs = []
    ctx = Context(cfg, Cap(None), [], [], logs.append)
    ctx.journal = None
    seq = iter(verdicts)
    n = {"scans": 0}

    def fake_scan(c, do_click):
        n["scans"] += 1
        det = detection_script(clock.t - t0) if detection_script else None
        return ScanOutcome(None, det, False)

    def fake_return(c, stop):
        calls.append(clock.t - t0)
        return next(seq, "none")
    runner.scan_once, runner.close_stray_popups, runner.try_return = fake_scan, lambda c, s: False, fake_return
    tmp = Path(tempfile.mkdtemp())
    import core.paths as paths
    old = paths.logs_dir
    paths.logs_dir = lambda: tmp
    try:
        runner.run_phases(ctx, lambda: clock.t - t0 > until)
    finally:
        paths.logs_dir = old
    return calls, logs, clock.t - t0, n["scans"]


def part_runner():
    calls, logs, _, scans = run_loop({"return_enabled": False}, ["fail"])
    check(not calls and scans > 100, "retour désactivé (par défaut) : la boucle ne l'appelle jamais, comportement d'avant")
    calls, logs, _, _ = run_loop({"return_enabled": True, "return_after_s": 300}, ["none"] * 5)
    check(len(calls) == 3 and 299 < calls[0] < 310 and calls[1] - calls[0] >= 299,
          f"retour activé, délai 300 s, rien à faire : examiné à {[round(c) for c in calls]} s (une fois par délai)")
    calls, logs, end, _ = run_loop({"return_enabled": True, "return_after_s": 300}, ["fail"])
    check(len(calls) == 1 and end < 320 and any("n'a pas abouti" in l for l in logs),
          f"retour échoué : le programme s'arrête à {end:.0f} s avec un message")
    calls, logs, end, _ = run_loop({"return_enabled": True, "return_after_s": 300}, ["ok", "none", "none"])
    check(len(calls) >= 2 and calls[1] - calls[0] >= 299, "retour réussi : la boucle reprend, nouveau délai complet")
    det = lambda t: object() if 100 < t < 250 or 400 < t < 520 else None
    calls, logs, _, _ = run_loop({"return_enabled": True, "return_after_s": 300}, ["none"] * 5, detection_script=det)
    check(all(c > 520 + 299 for c in calls), f"un monstre vu remet le compteur à zéro : examen à {[round(c) for c in calls]} s")
    calls, logs, end, _ = run_loop({"return_enabled": False, "lost_stop_after_s": 100}, [])
    check(end < 120 and any("Aucun monstre reconnu depuis 100 s" in l for l in logs),
          f"« Arrêt si aucun monstre » inchangé : arrêt à {end:.0f} s")
    calls, logs, end, _ = run_loop({"return_enabled": True, "return_after_s": 300, "lost_stop_after_s": 100}, ["none"])
    check(end < 120 and not calls, "« Arrêt si aucun monstre » reste prioritaire quand il est réglé plus court")


def main():
    for part in (part_geometry, part_signature, part_guard, part_return, part_runner):
        part()
    print("RÉSULTAT : " + ("tous les tests réussis" if not failures else f"{failures} échec(s)"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
