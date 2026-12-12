"""Retour sur la carte d'origine après une sortie accidentelle par le bord de la carte (option, désactivée par défaut).

Appelé par la boucle principale quand aucun monstre n'a été vu pendant `return_after_s` secondes. Règle :
  - le dernier clic sur la carte était près d'un bord ? sinon le personnage n'a pas pu en sortir : on continue de chercher ;
  - (option) le décor est-il vraiment différent de celui de la dernière carte où un monstre a été vu ? sinon on est
    toujours au même endroit : on continue de chercher ;
  - on clique le bord OPPOSÉ à celui par où l'on est sorti (jusqu'à 3 points le long de ce bord, au cas où une case est
    bloquée), puis on attend de revoir un monstre. Une seule tentative : en cas d'échec, le programme s'arrête.

Retourne : 'none' (rien fait : on continue de chercher), 'ok' (retour réussi), 'fail' (tenté sans succès : s'arrêter),
'stop' (arrêt demandé par l'utilisateur)."""
import time

from core import input as inp
from core import mapwatch as mw
from core.maparea import map_area
from core.vision import scan
from phases.base import Context
from phases.mapguard import bump, remember_area, trace_click

CLICK_WAIT_S = 8.0          # attente maximale d'un changement de carte après un clic sur le bord
MONSTER_WAIT_S = 15.0       # attente maximale d'un monstre après le retour (chargement de la carte compris)
BAND_EXTRA_PCT = 12.0       # « près d'un bord » = à moins de (marge de bord + 12) % de ce bord


def _wait_change(ctx: Context, before, should_stop) -> bool | None:
    """Attend que le décor change par rapport à `before`. True = changé, False = rien, None = arrêt demandé."""
    end = time.time() + CLICK_WAIT_S
    while time.time() < end:
        if should_stop():
            return None
        time.sleep(0.5)
        scene, _ = ctx.capture.grab()
        now = mw.signature(scene)
        if before is not None and now is not None and mw.distance(before, now) >= ctx.config.map_change_threshold:
            return True
    return False


def try_return(ctx: Context, should_stop) -> str:
    cfg = ctx.config
    head = f"Aucun monstre depuis {cfg.return_after_s} s"
    click = ctx.last_click
    if not click or not click.get("side"):
        ctx.log(f"{head} : je ne sais pas où j'ai cliqué en dernier, je continue de chercher.")
        return "none"
    band = max(0, cfg.edge_margin_pct) + BAND_EXTRA_PCT
    if click["dist"] > band:
        ctx.log(f"{head} : mon dernier clic ({click['kind']}) était à {click['dist']:.0f} % du bord {click['side']}, "
                f"loin des bords (limite {band:.0f} %) : je n'ai pas pu changer de carte, je continue de chercher.")
        return "none"
    scene, _ = ctx.capture.grab()
    if cfg.return_check_map:
        now = mw.signature(scene)
        if ctx.ref_sig is None or now is None:
            ctx.log(f"{head} : je n'ai pas de décor de référence pour comparer, je continue de chercher.")
            return "none"
        d = mw.distance(ctx.ref_sig, now)
        if d < cfg.map_change_threshold:
            ctx.log(f"{head} : le décor n'a pas changé (écart {d:.1f}, seuil {cfg.map_change_threshold:.0f}) : "
                    "je suis toujours sur la même carte, je continue de chercher.")
            return "none"
        ctx.log(f"{head} : le décor est différent (écart {d:.1f}) : j'ai quitté la carte.")
    else:
        ctx.log(f"{head} : mon dernier clic ({click['kind']}) était à {click['dist']:.0f} % du bord {click['side']}.")
    area = ctx.last_area or map_area(scene)
    exit_side, target = click["side"], mw.opposite(click["side"])
    ctx.log(f"Retour sur la carte d'origine : je suis probablement sorti par le bord {exit_side}, je clique le bord {target}.")
    bump(ctx, "returns")
    remember_area(ctx, scene, area)
    changed = False
    for x, y in mw.border_points(area, target):
        if should_stop():
            return "stop"
        scene, (ox, oy) = ctx.capture.grab()
        before = mw.signature(scene)
        trace_click(ctx, "retour", x, y)
        inp.click(ox + x, oy + y)
        state = _wait_change(ctx, before, should_stop)
        if state is None:
            return "stop"
        if state:
            changed = True
            break
        ctx.log("Le clic sur le bord n'a pas fait changer de carte : j'essaie un autre point du bord.")
    if not changed:
        ctx.log("⚠ Aucun clic sur le bord n'a fait changer de carte.")
        return "fail"
    end = time.time() + MONSTER_WAIT_S
    while time.time() < end:
        if should_stop():
            return "stop"
        scene, _ = ctx.capture.grab()
        if scan(scene, ctx.templates, cfg.threshold).detections:
            bump(ctx, "returns_ok")
            ctx.log("✔ Retour réussi : je revois un monstre.")
            return "ok"
        time.sleep(1.0)
    ctx.log("⚠ J'ai changé de carte mais je ne vois aucun monstre.")
    return "fail"
