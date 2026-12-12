"""Objet utilisé pour se soigner : la potion intégrée, ou un autre objet (pain…) choisi par le joueur dans une capture.

L'image choisie est enregistrée dans le dossier « spells » sous le nom conso_soin.png (sans le préfixe « usr_ » des
icônes de sorts, pour que le nettoyage des icônes de sorts inutilisées ne la supprime jamais)."""
import cv2
import numpy as np

from core.paths import spells_dir

DEFAULT_ICON = "potion_vie"        # image intégrée (assets/ui/potion_vie.png)
USER_ICON = "conso_soin"           # image choisie par le joueur (spells/conso_soin.png)
DEFAULT_NAME = "potion"


def user_icon_path():
    return spells_dir() / f"{USER_ICON}.png"


def save_user_icon(image: np.ndarray) -> str:
    """Enregistre l'image choisie (BGR) et retourne son nom d'icône."""
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Impossible d'encoder l'image de l'objet de soin.")
    user_icon_path().write_bytes(buf.tobytes())
    return USER_ICON


def delete_user_icon() -> None:
    try:
        user_icon_path().unlink()
    except OSError:
        pass


def effective_icon(icon: str, ui_templates) -> str:
    """L'icône à chercher à l'écran : celle choisie si elle est chargée, sinon la potion intégrée."""
    if icon and any(t.variant == icon for t in ui_templates):
        return icon
    return DEFAULT_ICON


def display_name(name: str | None) -> str:
    return (name or "").strip() or DEFAULT_NAME
