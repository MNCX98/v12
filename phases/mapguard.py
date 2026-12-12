"""Suivi de la carte pour le journal : position des clics, changement de carte détecté hors combat.

Rien ici ne clique ni ne décide : ces fonctions notent seulement ce qui se passe (fichier journal) et mémorisent de quoi
revenir sur la carte d'origine. Elles ne doivent JAMAIS gêner le programme : toute erreur est ignorée."""
import time

from core import mapwatch as mw
from core.maparea import map_area


def bump(ctx, key: str, n: int = 1) -> None:
    try:
        ctx.stats[key] = ctx.stats.get(key, 0) + n
    except Exception:
        pass


def remember_area(ctx, scene, area=None) -> None:
    """Mémorise la zone de jeu (pour situer les clics en %)."""
    try:
        ctx.last_area = area if area is not None else map_area(scene)
    except Exception:
        pass


def mark_origin(ctx, scene) -> None:
    """Un monstre vient d'être vu ici : c'est la « carte d'origine » (décor de référence pour un éventuel retour)."""
    try:
        ctx.ref_sig = mw.signature(scene)
    except Exception:
        pass


def trace_click(ctx, kind: str, x: float, y: float) -> None:
    """Note un clic sur la carte (nature + position en % de la zone de jeu) et le mémorise comme « dernier clic »."""
    try:
        area = ctx.last_area
        if not area:
            ctx.trace(f"Clic carte [{kind}] en ({int(x)}, {int(y)}) (zone de jeu inconnue)")
            ctx.last_click = {"kind": kind, "side": None, "dist": None, "t": time.time()}
            return
        px, py = mw.rel_position(area, x, y)
        side, dist = mw.nearest_side(px, py)
        ctx.last_click = {"kind": kind, "side": side, "dist": dist, "px": px, "py": py, "t": time.time()}
        ctx.trace(f"Clic carte [{kind}] en ({int(x)}, {int(y)}) : {px:.0f} % depuis la gauche, {py:.0f} % depuis le haut "
                  f"(bord le plus proche : {side}, à {dist:.0f} %)")
    except Exception:
        pass


def watch_map(ctx, scene) -> None:
    """Compare le décor à celui de l'observation précédente (hors combat) : un gros écart = changement de carte probable.
    Écrit dans le journal seulement (les petits écarts, dus aux personnages, ne sont pas notés)."""
    try:
        sig = mw.signature(scene)
        if sig is None:
            return
        prev, ctx.prev_sig = ctx.prev_sig, sig
        if prev is None:
            return
        d = mw.distance(prev, sig)
        if d < mw.NOTE_MIN:
            return
        changed = d >= ctx.config.map_change_threshold
        text = f"Décor : écart {d:.1f} avec l'observation précédente (seuil {ctx.config.map_change_threshold:.0f}) → "
        if changed:
            c = ctx.last_click
            text += "CHANGEMENT DE CARTE probable"
            if c and c.get("side"):
                text += (f" · dernier clic carte : [{c['kind']}] à {c['dist']:.0f} % du bord {c['side']}, "
                         f"il y a {time.time() - c['t']:.0f} s")
            if time.time() - ctx.last_change_t > 10:        # un chargement de carte donne deux écarts de suite
                bump(ctx, "map_changes")
            ctx.last_change_t = time.time()
        else:
            text += "même carte"
        ctx.trace(text)
    except Exception:
        pass
