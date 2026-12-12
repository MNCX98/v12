"""Surveillance de la carte.

  - position d'un clic dans la zone de jeu (en % depuis la gauche et depuis le haut), bord le plus proche ;
  - « signature » du décor : une image minuscule (48×27) de la carte, pour savoir si le décor a changé d'une observation
    à l'autre (changement de carte). Valable HORS combat : en combat, le jeu dessine la carte autrement ;
  - points à cliquer sur un bord de la carte (retour sur la carte d'origine).

Fonctions pures (aucun clic, aucune capture) : faciles à tester."""
import cv2
import numpy as np

SIG_SIZE = (48, 27)                         # largeur, hauteur de la signature (≈ 4 ko)
REGION = (0.17, 0.09, 0.82, 0.93)           # partie de l'image comparée (fractions x0, y0, x1, y1) : toujours dans la carte
CHANGE_THRESHOLD = 16.0                     # écart moyen (0-255) à partir duquel le décor est jugé différent
NOTE_MIN = 6.0                              # en dessous, l'écart est trop petit pour être noté dans le journal
BORDER_INSET_PCT = 2.5                      # distance au bord des points cliqués pour revenir (en % de la zone)
SIDES = ("gauche", "droite", "haut", "bas")
_OPPOSITE = {"gauche": "droite", "droite": "gauche", "haut": "bas", "bas": "haut"}


def opposite(side: str) -> str:
    return _OPPOSITE[side]


def signature(scene: np.ndarray) -> np.ndarray | None:
    """Image minuscule du décor (uint8), ou None si l'image est inutilisable."""
    if scene is None or scene.ndim != 3 or scene.shape[0] < 100 or scene.shape[1] < 100:
        return None
    h, w = scene.shape[:2]
    fx0, fy0, fx1, fy1 = REGION
    reg = scene[int(h * fy0):int(h * fy1), int(w * fx0):int(w * fx1)]
    return cv2.resize(reg, SIG_SIZE, interpolation=cv2.INTER_AREA)


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Écart moyen entre deux signatures (0 = identiques, 255 = opposées)."""
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def rel_position(area: tuple[int, int, int, int], x: float, y: float) -> tuple[float, float]:
    """Position (x, y) en % de la zone de jeu : (0, 0) = coin haut gauche, (100, 100) = coin bas droit."""
    x0, y0, x1, y1 = area
    return (x - x0) / max(1, x1 - x0) * 100.0, (y - y0) / max(1, y1 - y0) * 100.0


def nearest_side(px: float, py: float) -> tuple[str, float]:
    """Bord le plus proche d'une position en % et distance à ce bord (en % de la zone)."""
    d = {"gauche": px, "droite": 100.0 - px, "haut": py, "bas": 100.0 - py}
    side = min(d, key=d.get)
    return side, d[side]


def border_points(area: tuple[int, int, int, int], side: str, spread=(50, 30, 70)) -> list[tuple[int, int]]:
    """Points à cliquer le long du bord `side` de la zone de jeu (un par valeur de `spread`, en % de la longueur du bord)."""
    x0, y0, x1, y1 = area
    w, h = x1 - x0, y1 - y0
    ix, iy = w * BORDER_INSET_PCT / 100.0, h * BORDER_INSET_PCT / 100.0
    pts = []
    for s in spread:
        if side == "gauche":
            pts.append((x0 + ix, y0 + h * s / 100.0))
        elif side == "droite":
            pts.append((x1 - ix, y0 + h * s / 100.0))
        elif side == "haut":
            pts.append((x0 + w * s / 100.0, y0 + iy))
        else:
            pts.append((x0 + w * s / 100.0, y1 - iy))
    return [(int(x), int(y)) for x, y in pts]
