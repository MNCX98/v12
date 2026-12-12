"""Réglages de l'application, stockés dans config.json à côté du .exe."""
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Config:
    window_title_contains: str = "BlueStacks"   # partie du titre de la fenêtre à observer
    threshold: float = 0.80                     # confiance minimale (0.50 à 0.99)
    scan_interval_ms: int = 500                 # pause entre deux observations
    cooldown_after_click_s: float = 4.0         # pause après un clic (laisse le jeu réagir)
    edge_margin_pct: int = 3                    # ne pas cliquer un monstre à moins de x % du bord de la carte (0 = désactivé) : un clic au bord change de carte
    lost_stop_after_s: int = 0                  # aucun monstre reconnu pendant x secondes : le programme s'arrête avec une capture (0 = jamais)
    click_count: int = 2                        # 1 = simple clic, 2 = double clic
    click_interval_ms: int = 200                # délai entre deux clics d'un double clic
    detect_combat: bool = True                  # phase 2 : attendre le combat après le clic
    combat_wait_s: int = 20                     # attente maximale du bouton « Prêt »
    ui_threshold: float = 0.85                  # confiance minimale pour les boutons du jeu
    do_placement: bool = True                   # phase 3 : se placer puis cliquer sur « Prêt »
    placement_rule: str = "closest"             # closest = plus proche des monstres, farthest, stay
    do_turns: bool = True                       # phases 4-5 : jouer les tours (sorts + fin du tour)
    spell_profile: str = ""                     # profil de sorts utilisé (vide = profil intégré : Coagulation + Pied du Sacrieur)
    casts_per_turn: int = 2                     # nombre de lancers de Coagulation par tour
    pause_between_casts_ms: int = 500           # pause supplémentaire entre deux lancers d'un même tour
    unload_enabled: bool = True                 # inventaire plein : transférer les objets dans la monture
    unload_mode: str = "visibles"               # « visibles » (selon les filtres de l'inventaire) ou « tous »
    heal_enabled: bool = True                   # avant chaque combat : vérifier la vie et boire des potions si besoin
    heal_item_icon: str = "potion_vie"          # image de l'objet de soin : potion_vie (intégrée) ou conso_soin (choisie dans une capture)
    heal_item_name: str = "potion"              # nom de l'objet de soin dans le journal (potion, pain…)
    min_hp_percent: int = 70                    # vie minimale (%) pour lancer un combat
    opening_spell: bool = True                  # 1er tour du combat uniquement : lancer le sort d'ouverture sur soi, avant Coagulation
    opening_recast: bool = True                 # aux tours suivants : relancer le sort d'ouverture dès qu'il est de nouveau disponible (plus de chiffre sur l'icône)
    return_enabled: bool = False                # sortie accidentelle par le bord : revenir sur la carte d'origine (désactivé par défaut)
    return_after_s: int = 300                   # délai sans monstre avant de tenter le retour
    return_check_map: bool = False              # option : ne revenir que si le décor a vraiment changé (décochée = version simple)
    map_change_threshold: float = 16.0          # écart de décor (0-255) à partir duquel on juge que la carte a changé
    journal_keep_days: int = 14                 # les journaux plus vieux sont supprimés
    second_spell: bool = True                   # après les Coagulations réussies : lancer le Pied du Sacrieur
    move_when_out_of_range: bool = True         # personne à portée : se rapprocher du monstre le plus proche
    max_move_cells: int = 4                     # nombre maximum de cases parcourues pour se rapprocher
    turn_wait_s: int = 120                      # attente maximale de mon tour
    turn_start_delay_s: float = 2.5             # attente après le début du tour (bandeau « À toi de jouer »)
    blind_range_max_cells: int = 5              # portée du sort illisible à l'écran : on n'essaie que les adversaires à cette distance maximale (en cases)
    range_min_fraction: float = 0.05            # part de violet autour d'un monstre pour le dire « à portée »
    loop_combats: bool = True                   # phase 6 : enchaîner les combats sans fin (False = un seul combat)
    sequence_seconds: int = 40                  # durée de l'enregistrement de séquence
    turn_bar_compact: bool = True               # True : barre d'ordre de jeu compacte (un portrait, boutons à gauche) ; False : frise large de portraits
    challenges_panel_open: bool = False         # True si le panneau « Challenges » est déplié en combat (sa colonne d'icônes à gauche est alors ignorée)
    save_diagnostics: bool = True               # enregistre une image annotée à chaque clic


def _coerce(value, default):
    """Convertit `value` vers le type de `default` (bool, int, float, str). Lève ValueError si c'est impossible."""
    kind = type(default)
    if kind is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0", "oui", "non"):
            return value.strip().lower() in ("true", "1", "oui")
        raise ValueError("vrai/faux attendu")
    if kind is int:
        if isinstance(value, bool):
            raise ValueError("nombre entier attendu")
        if isinstance(value, (int, float)) and float(value).is_integer():
            return int(value)
        if isinstance(value, str):
            return int(float(value.strip().replace(",", ".")))
        raise ValueError("nombre entier attendu")
    if kind is float:
        if isinstance(value, bool):
            raise ValueError("nombre attendu")
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            return float(value.strip().replace(",", "."))
        raise ValueError("nombre attendu")
    if kind is str:
        if isinstance(value, str):
            return value
        raise ValueError("texte attendu")
    return value


def load_config(path: Path) -> Config:
    """Lit config.json. Une clé inconnue est ignorée ; une valeur du mauvais type (texte à la place d'un nombre…) est
    remplacée par la valeur par défaut, et l'avertissement est dans `cfg.load_warnings` (affiché dans le journal)."""
    cfg = Config()
    cfg.load_warnings = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("config.json doit contenir un objet")
        known = {f.name: f for f in fields(Config)}
        for k, v in data.items():
            if k not in known:
                continue
            default = getattr(Config(), k)
            try:
                setattr(cfg, k, _coerce(v, default))
            except (ValueError, TypeError):
                cfg.load_warnings.append(f"config.json : la valeur de « {k} » ({v!r}) n'est pas valide, "
                                         f"j'utilise la valeur par défaut ({default!r}).")
    except FileNotFoundError:
        pass
    except ValueError as e:                                   # fichier abîmé : on repart des valeurs par défaut
        cfg.load_warnings.append(f"config.json illisible ({e}) : j'utilise les réglages par défaut.")
    return cfg


def save_config(cfg: Config, path: Path) -> None:
    path.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
