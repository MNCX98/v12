"""Contexte partagé par toutes les phases."""
from dataclasses import dataclass, field
from typing import Callable

from core.capture import WindowCapture
from core.config import Config
from core.spells import SpellBook
from core.vision import Template


@dataclass
class Context:
    config: Config
    capture: WindowCapture
    templates: list[Template] = field(default_factory=list)      # monstres
    ui_templates: list[Template] = field(default_factory=list)   # boutons / icônes du jeu
    log: Callable[[str], None] = print
    select_unverified: bool = False                              # la dernière sélection du sort n'a pas pu être vérifiée
    me_hint: tuple[int, int] | None = None                       # dernière position connue de mon personnage
    no_enemy_streak: int = 0                                     # tours de suite où aucun adversaire n'a été repéré
    hint_unverified: bool = False                                # la dernière position connue est une supposition (déplacement non vérifié)
    progress: int = 0                                            # compteur d'actions réussies (lancers, déplacements) : détecte un combat bloqué
    failed_moves: list = field(default_factory=list)             # cases visées sans succès pendant le tour en cours
    last_enemies: list = field(default_factory=list)             # dernières positions connues des adversaires (combat en cours) : repli si plus aucun n'est visible
    opening_recast_fails: int = 0                                # relances ratées du sort d'ouverture dans ce combat (2 de suite : on arrête d'essayer)
    journal: object | None = None                                # journal de session (fichier) ; None = pas de fichier
    last_area: tuple | None = None                               # dernière zone de jeu mesurée (x0, y0, x1, y1)
    last_click: dict | None = None                               # dernier clic sur la carte : nature, position en %, bord le plus proche
    ref_sig: object | None = None                                # décor de la dernière carte où un monstre a été vu (« carte d'origine »)
    prev_sig: object | None = None                               # décor de l'observation précédente (hors combat)
    last_change_t: float = 0.0                                   # heure du dernier changement de carte détecté
    stats: dict = field(default_factory=dict)                    # compteurs de la session (combats, changements de carte, retours)
    spells: SpellBook | None = None                              # sorts à jouer (None = profil intégré)

    def trace(self, msg: str) -> None:
        """Ligne de détail dans le fichier journal seulement (pas dans la fenêtre)."""
        j = self.journal
        if j is not None:
            try:
                j.trace(msg)
            except Exception:
                pass
