"""Fenêtre principale (PySide6)."""
import os
import sys
import time
from datetime import datetime

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPlainTextEdit,
                               QPushButton, QSizePolicy, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
                               QDialog, QInputDialog)

from core import input as inp
from core.capture import WindowCapture
from core.config import load_config, save_config
from core.paths import captures_dir, config_path, logs_dir, monsters_dir, spells_dir, ui_dir
from core.vision import load_templates, load_ui_templates
from phases.base import Context
from core.imgio import save_image
from core.recorder import record_sequence
from phases.p1_recherche import scan_once
from phases.p2_combat import test_ui
from phases.p3_placement import RULES, test_placement
from core.combat import apply_layout
from core.heal_item import DEFAULT_ICON, DEFAULT_NAME, delete_user_icon, display_name, save_user_icon
from core.journal import Journal, format_duration
from core.spells import load_icon_image, resolve_spellbook
from gui.spells_tab import CropDialog, SpellsTab, to_qimage
from phases.p4_tour import test_combat
from phases.runner import run_phases

VERSION = "0.9.6"

# Modes pendant lesquels DofusAuto se réduit pour ne pas cacher le jeu, puis revient.
HIDE_MODES = {"test", "testui", "testplace", "testcombat", "snapshot", "sequence"}
HIDE_DELAY_MS = 700      # laisse à Windows le temps de réduire la fenêtre avant la capture


class Worker(QThread):
    """Exécute une tâche hors du thread de l'interface."""
    log = Signal(str)
    frame = Signal(object)

    def __init__(self, ctx: Context, mode: str):
        super().__init__()
        self.ctx, self.mode = ctx, mode
        self._stop = False
        ctx.log = self._log

    def _log(self, msg: str) -> None:
        """Une ligne : dans le fichier journal, puis dans la fenêtre."""
        j = self.ctx.journal
        if j is not None:
            j.write(msg)
        self.log.emit(msg)

    def _session_header(self) -> list[str]:
        cfg, ctx = self.ctx.config, self.ctx
        monsters = sorted({t.monster for t in ctx.templates})
        spells = ctx.spells.name if ctx.spells else "intégré"
        return [
            f"DofusAuto {VERSION}",
            f"Détection : seuil {cfg.threshold:.2f} · marge de bord {cfg.edge_margin_pct} % · {cfg.click_count} clic(s) · "
            f"arrêt si aucun monstre : {cfg.lost_stop_after_s or 'jamais'}",
            f"Combat : sorts « {spells} » · sort d'ouverture {'oui' if cfg.opening_spell else 'non'}"
            f"{' (relancé quand rechargé)' if cfg.opening_spell and cfg.opening_recast else ''} · "
            f"{cfg.casts_per_turn} lancer(s) par tour",
            f"Vie : {'contrôlée avant chaque combat' if cfg.heal_enabled else 'non contrôlée'} (minimum {cfg.min_hp_percent} %, "
            f"objet « {display_name(cfg.heal_item_name)} ») · inventaire plein : "
            f"{'transfert dans la monture' if cfg.unload_enabled else 'non géré'}",
            f"Retour sur la carte d'origine : "
            f"{'oui, après ' + str(cfg.return_after_s) + ' s sans monstre' if cfg.return_enabled else 'non'}",
            f"Monstres : {', '.join(monsters) or 'aucun'} ({len(ctx.templates)} images)",
        ]

    def _session_summary(self, seconds: float) -> str:
        st = self.ctx.stats
        text = f"Fin de session : durée {format_duration(seconds)} · {st.get('combats', 0)} combat(s) terminé(s)"
        text += f" · {st.get('map_changes', 0)} changement(s) de carte détecté(s)"
        if st.get("returns"):
            text += f" · {st['returns']} retour(s) tenté(s), {st.get('returns_ok', 0)} réussi(s)"
        return text

    def request_stop(self):
        self._stop = True

    def _should_stop(self) -> bool:
        return self._stop or inp.is_key_down(inp.VK_F12)

    def run(self):
        try:
            if self.mode == "loop":
                j, t0 = self.ctx.journal, time.time()
                self.ctx.stats.clear()
                self.ctx.last_click = self.ctx.ref_sig = self.ctx.prev_sig = None
                if j is not None:
                    j.start_session(self._session_header())
                try:
                    run_phases(self.ctx, self._should_stop, self.frame.emit)
                finally:
                    if j is not None:
                        j.end_session(self._session_summary(time.time() - t0))
            elif self.mode == "test":
                self.frame.emit(scan_once(self.ctx, do_click=False).frame)
            elif self.mode == "testcombat":
                self.frame.emit(test_combat(self.ctx))
            elif self.mode == "testplace":
                self.frame.emit(test_placement(self.ctx))
            elif self.mode == "testui":
                self.frame.emit(test_ui(self.ctx))
            elif self.mode == "sequence":
                record_sequence(self.ctx.capture, captures_dir(), self.ctx.config.sequence_seconds,
                                self._log, self._should_stop, self.frame.emit)
            elif self.mode == "snapshot":
                img, _ = self.ctx.capture.grab()
                name = datetime.now().strftime("capture_%Y%m%d_%H%M%S.png")
                save_image(captures_dir() / name, img)
                self._log(f"Capture enregistrée : captures/{name}  ({img.shape[1]}×{img.shape[0]} px)")
                self.frame.emit(img)
        except Exception as e:
            self._log(f"⚠ {e}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"DofusAuto {VERSION} : combats en boucle")
        self.resize(1000, 780)
        self.cfg = load_config(config_path())
        self.ctx = Context(self.cfg, WindowCapture(self.cfg.window_title_contains))
        self.journal = Journal(keep_days=self.cfg.journal_keep_days)
        self.ctx.journal = self.journal
        apply_layout(self.cfg)
        self.ctx.spells = resolve_spellbook(self.cfg.spell_profile)
        self.worker: Worker | None = None

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(8)

        # --- En haut : monstres chargés --------------------------------
        self.info = QLabel()
        self.info.setWordWrap(True)
        root.addWidget(self.info)

        # --- Aperçu ----------------------------------------------------
        self.preview = QLabel("L'aperçu de ce que le programme voit apparaîtra ici.")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(640, 300)
        self.preview.setStyleSheet("background:#222;color:#aaa;")
        root.addWidget(self.preview, 1)

        # --- Onglets ---------------------------------------------------
        tabs = QTabWidget()
        tabs.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        root.addWidget(tabs)

        # Onglet « Combat »
        tab_combat = QWidget()
        lay = QHBoxLayout(tab_combat)
        col = QVBoxLayout()
        self.btn_start = QPushButton("▶  Démarrer")
        self.btn_stop = QPushButton("■  Arrêter (F12)")
        for b in (self.btn_start, self.btn_stop):
            b.setMinimumSize(170, 42)
            f = b.font()
            f.setPointSize(f.pointSize() + 2)
            f.setBold(True)
            b.setFont(f)
            col.addWidget(b)
        col.addStretch(1)
        lay.addLayout(col)

        steps = QGroupBox("Étapes du combat")
        grid = QGridLayout(steps)
        self.chk_combat = QCheckBox("Phase 2 : attendre le combat")
        self.chk_combat.setChecked(self.cfg.detect_combat)
        self.chk_combat.toggled.connect(lambda v: setattr(self.cfg, "detect_combat", bool(v)))
        grid.addWidget(self.chk_combat, 0, 0)
        self.chk_place = QCheckBox("Phase 3 : placement")
        self.chk_place.setChecked(self.cfg.do_placement)
        self.chk_place.toggled.connect(lambda v: setattr(self.cfg, "do_placement", bool(v)))
        grid.addWidget(self.chk_place, 1, 0)
        self.rule = QComboBox()
        for key, label in RULES.items():
            self.rule.addItem(label, key)
        idx = self.rule.findData(self.cfg.placement_rule)
        self.rule.setCurrentIndex(idx if idx >= 0 else 0)
        self.rule.currentIndexChanged.connect(lambda _: setattr(self.cfg, "placement_rule", self.rule.currentData()))
        grid.addWidget(self.rule, 1, 1)
        self.chk_turns = QCheckBox("Phases 4-5 : jouer les tours")
        self.chk_turns.setChecked(self.cfg.do_turns)
        self.chk_turns.toggled.connect(lambda v: setattr(self.cfg, "do_turns", bool(v)))
        grid.addWidget(self.chk_turns, 2, 0)
        casts_row = QHBoxLayout()
        casts_row.addWidget(QLabel("Lancers par tour :"))
        self.casts = QSpinBox()
        self.casts.setRange(1, 3)
        self.casts.setValue(self.cfg.casts_per_turn)
        self.casts.valueChanged.connect(lambda v: setattr(self.cfg, "casts_per_turn", int(v)))
        casts_row.addWidget(self.casts)
        casts_row.addStretch(1)
        grid.addLayout(casts_row, 2, 1)
        self.chk_loop = QCheckBox("Phase 6 : enchaîner les combats")
        self.chk_loop.setChecked(self.cfg.loop_combats)
        self.chk_loop.toggled.connect(lambda v: setattr(self.cfg, "loop_combats", bool(v)))
        grid.addWidget(self.chk_loop, 3, 0)
        self.chk_open = QCheckBox("Sort d'ouverture (1er tour)")
        self.chk_open.setChecked(self.cfg.opening_spell)
        self.chk_open.toggled.connect(lambda v: setattr(self.cfg, "opening_spell", bool(v)))
        grid.addWidget(self.chk_open, 4, 0)
        self.chk_recast = QCheckBox("Le relancer dès qu'il est rechargé")
        self.chk_recast.setToolTip("Tant que le sort d'ouverture se recharge, son icône porte un chiffre. Dès que le chiffre "
                                   "disparaît, le programme le relance sur son personnage, comme au premier tour.")
        self.chk_recast.setChecked(self.cfg.opening_recast)
        self.chk_recast.setEnabled(self.cfg.opening_spell)
        self.chk_recast.toggled.connect(lambda v: setattr(self.cfg, "opening_recast", bool(v)))
        self.chk_open.toggled.connect(self.chk_recast.setEnabled)
        grid.addWidget(self.chk_recast, 4, 1)
        self.chk_heal = QCheckBox("Contrôler la vie avant chaque combat")
        self.chk_heal.setChecked(self.cfg.heal_enabled)
        self.chk_heal.toggled.connect(lambda v: setattr(self.cfg, "heal_enabled", bool(v)))
        grid.addWidget(self.chk_heal, 5, 0)
        heal_row = QHBoxLayout()
        heal_row.addWidget(QLabel("Vie minimale :"))
        self.min_hp = QSpinBox()
        self.min_hp.setRange(1, 100)
        self.min_hp.setSingleStep(5)
        self.min_hp.setSuffix(" %")
        self.min_hp.setValue(self.cfg.min_hp_percent)
        self.min_hp.valueChanged.connect(lambda v: setattr(self.cfg, "min_hp_percent", int(v)))
        heal_row.addWidget(self.min_hp)
        heal_row.addStretch(1)
        item_row = QHBoxLayout()
        item_row.addWidget(QLabel("Objet de soin :"))
        self.heal_thumb = QLabel()
        self.heal_thumb.setFixedSize(36, 36)
        self.heal_thumb.setAlignment(Qt.AlignCenter)
        self.heal_thumb.setStyleSheet("background:#222;")
        item_row.addWidget(self.heal_thumb)
        self.heal_name = QLineEdit(display_name(self.cfg.heal_item_name))
        self.heal_name.setMaximumWidth(110)
        self.heal_name.setToolTip("Nom de l'objet, utilisé dans le journal (potion, pain…).")
        self.heal_name.textChanged.connect(lambda t: setattr(self.cfg, "heal_item_name", display_name(t)))
        item_row.addWidget(self.heal_name)
        self.btn_heal_pick = QPushButton("Choisir…")
        self.btn_heal_pick.setToolTip("Choisir l'image de l'objet à utiliser pour se soigner (pain, potion d'un autre type…) "
                                      "en la découpant dans une capture du jeu.")
        self.btn_heal_pick.clicked.connect(self._pick_heal_item)
        self.btn_heal_reset = QPushButton("Potion")
        self.btn_heal_reset.setToolTip("Revenir à la potion de vie intégrée.")
        self.btn_heal_reset.clicked.connect(self._reset_heal_item)
        item_row.addWidget(self.btn_heal_pick)
        item_row.addWidget(self.btn_heal_reset)
        item_row.addStretch(1)
        heal_col = QVBoxLayout()
        heal_col.addLayout(heal_row)
        heal_col.addLayout(item_row)
        grid.addLayout(heal_col, 5, 1)
        self._refresh_heal_thumb()
        self.chk_unload = QCheckBox("Inventaire plein : transférer dans la monture")
        self.chk_unload.setChecked(self.cfg.unload_enabled)
        self.chk_unload.toggled.connect(lambda v: setattr(self.cfg, "unload_enabled", bool(v)))
        grid.addWidget(self.chk_unload, 6, 0)
        self.unload_mode = QComboBox()
        self.unload_mode.addItem("Objets visibles (selon les filtres)", "visibles")
        self.unload_mode.addItem("Tous les objets", "tous")
        self.unload_mode.setCurrentIndex(1 if self.cfg.unload_mode == "tous" else 0)
        self.unload_mode.currentIndexChanged.connect(
            lambda _i: setattr(self.cfg, "unload_mode", self.unload_mode.currentData()))
        grid.addWidget(self.unload_mode, 6, 1)
        pause_row = QHBoxLayout()
        pause_row.addWidget(QLabel("Pause entre les attaques :"))
        self.pause = QSpinBox()
        self.pause.setRange(0, 5000)
        self.pause.setSingleStep(100)
        self.pause.setSuffix(" ms")
        self.pause.setValue(self.cfg.pause_between_casts_ms)
        self.pause.valueChanged.connect(lambda v: setattr(self.cfg, "pause_between_casts_ms", int(v)))
        pause_row.addWidget(self.pause)
        pause_row.addStretch(1)
        grid.addLayout(pause_row, 3, 1)
        grid.setColumnStretch(2, 1)
        lay.addWidget(steps, 1)
        tabs.addTab(tab_combat, "Combat")

        # Onglet « Sorts »
        self.spells_tab = SpellsTab(self.cfg, self._grab_game_image, self)
        self.spells_tab.changed.connect(self._spells_changed)
        tabs.addTab(self.spells_tab, "Sorts")

        # Onglet « Tests »
        tab_tests = QWidget()
        lay = QHBoxLayout(tab_tests)
        box = QGroupBox("Tester sans cliquer (DofusAuto se réduit pendant le test)")
        grid = QGridLayout(box)
        self.btn_test = QPushButton("Monstres")
        self.btn_testui = QPushButton("Boutons du jeu")
        self.btn_testplace = QPushButton("Placement")
        self.btn_testcombat = QPushButton("Combat")
        for i, b in enumerate((self.btn_test, self.btn_testui, self.btn_testplace, self.btn_testcombat)):
            b.setMinimumHeight(32)
            grid.addWidget(b, i // 2, i % 2)
        lay.addWidget(box, 2)
        box = QGroupBox("Enregistrer ce que voit le programme")
        v = QVBoxLayout(box)
        self.btn_snap = QPushButton("Une capture")
        self.btn_seq = QPushButton("Une séquence (1 image par seconde)")
        for b in (self.btn_snap, self.btn_seq):
            b.setMinimumHeight(32)
            v.addWidget(b)
        lay.addWidget(box, 1)
        tabs.addTab(tab_tests, "Tests")

        # Onglet « Réglages »
        tab_set = QWidget()
        lay = QHBoxLayout(tab_set)
        box = QGroupBox("Détection et clics")
        form = QFormLayout(box)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(0.50, 0.99)
        self.spin.setSingleStep(0.01)
        self.spin.setDecimals(2)
        self.spin.setValue(self.cfg.threshold)
        self.spin.valueChanged.connect(self._threshold_changed)
        form.addRow("Seuil de confiance :", self.spin)
        self.clicks = QSpinBox()
        self.clicks.setRange(1, 3)
        self.clicks.setValue(self.cfg.click_count)
        self.clicks.valueChanged.connect(lambda v: setattr(self.cfg, "click_count", int(v)))
        form.addRow("Clics sur le monstre :", self.clicks)
        self.edge_margin = QSpinBox()
        self.edge_margin.setRange(0, 25)
        self.edge_margin.setSuffix(" %")
        self.edge_margin.setSpecialValueText("désactivé")
        self.edge_margin.setToolTip("Un clic sur une case du bord de la carte fait changer de carte. Les monstres à moins de "
                                    "x % du bord (de la zone de jeu) ne sont pas cliqués ; ils restent détectés ailleurs. 0 = désactivé.")
        self.edge_margin.setValue(self.cfg.edge_margin_pct)
        self.edge_margin.valueChanged.connect(lambda v: setattr(self.cfg, "edge_margin_pct", int(v)))
        form.addRow("Marge de bord de carte :", self.edge_margin)
        self.lost_stop = QSpinBox()
        self.lost_stop.setRange(0, 3600)
        self.lost_stop.setSuffix(" s")
        self.lost_stop.setSpecialValueText("jamais")
        self.lost_stop.setToolTip("Aucun monstre reconnu pendant ce délai : le programme s'arrête avec une capture "
                                  "(peut-être sur une autre carte). « jamais » : il continue de chercher.")
        self.lost_stop.setValue(self.cfg.lost_stop_after_s)
        self.lost_stop.valueChanged.connect(lambda v: setattr(self.cfg, "lost_stop_after_s", int(v)))
        form.addRow("Arrêt si aucun monstre :", self.lost_stop)
        self.chk_return = QCheckBox("Revenir sur la carte d'origine")
        self.chk_return.setToolTip(
            "Si aucun monstre n'est vu pendant le délai ci-dessous ET que le dernier clic sur la carte était près d'un bord, "
            "le programme considère qu'il est sorti par ce bord : il clique le bord opposé pour revenir, puis cherche de "
            "nouveau un monstre. Une seule tentative : s'il échoue, il s'arrête avec une capture.\n"
            "Si le dernier clic était au milieu de la carte, il n'a pas pu en sortir : le programme continue de chercher.")
        self.chk_return.setChecked(self.cfg.return_enabled)
        self.chk_return.toggled.connect(self._return_toggled)
        form.addRow(self.chk_return)
        self.return_delay = QSpinBox()
        self.return_delay.setRange(30, 3600)
        self.return_delay.setSuffix(" s")
        self.return_delay.setToolTip("Durée sans aucun monstre reconnu avant de tenter le retour (réapparition des monstres comprise).")
        self.return_delay.setValue(self.cfg.return_after_s)
        self.return_delay.valueChanged.connect(lambda v: setattr(self.cfg, "return_after_s", int(v)))
        form.addRow("   Délai sans monstre :", self.return_delay)
        self.chk_return_check = QCheckBox("Vérifier que la carte a vraiment changé (optionnel)")
        self.chk_return_check.setToolTip(
            "Décochée par défaut (version simple : le retour ne dépend que du délai et du dernier clic). Cochée, le programme "
            "compare le décor actuel à celui de la dernière carte où un monstre a été vu : s'il est le même, il ne bouge pas "
            "(évite de quitter une carte où il se trouve bien). Les écarts mesurés sont écrits dans le fichier journal.")
        self.chk_return_check.setChecked(self.cfg.return_check_map)
        self.chk_return_check.toggled.connect(lambda v: setattr(self.cfg, "return_check_map", bool(v)))
        form.addRow(self.chk_return_check)
        self.return_delay.setEnabled(self.cfg.return_enabled)
        self.chk_return_check.setEnabled(self.cfg.return_enabled)
        lay.addWidget(box, 1)
        box = QGroupBox("Images et dossiers")
        grid = QGridLayout(box)
        self.btn_reload = QPushButton("Recharger les images")
        self.btn_imgs = QPushButton("Dossier des images")
        self.btn_logs = QPushButton("Dossier des journaux")
        self.btn_caps = QPushButton("Dossier des captures")
        for i, b in enumerate((self.btn_reload, self.btn_imgs, self.btn_logs, self.btn_caps)):
            b.setMinimumHeight(30)
            grid.addWidget(b, i // 2, i % 2)
        lay.addWidget(box, 1)
        tabs.addTab(tab_set, "Réglages")

        # --- Journal ---------------------------------------------------
        root.addWidget(QLabel("Journal :"))
        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumBlockCount(500)
        self.logbox.setMaximumHeight(150)
        root.addWidget(self.logbox)

        self.btn_start.clicked.connect(lambda: self._launch("loop"))
        self.btn_test.clicked.connect(lambda: self._launch("test"))
        self.btn_testui.clicked.connect(lambda: self._launch("testui"))
        self.btn_testplace.clicked.connect(lambda: self._launch("testplace"))
        self.btn_testcombat.clicked.connect(lambda: self._launch("testcombat"))
        self.btn_snap.clicked.connect(lambda: self._launch("snapshot"))
        self.btn_seq.clicked.connect(lambda: self._launch("sequence"))
        self.btn_stop.clicked.connect(self._stop)
        self.btn_reload.clicked.connect(self._reload_templates)
        self.btn_imgs.clicked.connect(lambda: self._open(monsters_dir()))
        self.btn_logs.clicked.connect(lambda: self._open(logs_dir()))
        self.btn_caps.clicked.connect(lambda: self._open(captures_dir()))

        self.log(f"DofusAuto {VERSION} : le journal est enregistré dans le dossier « logs » (journal_AAAA-MM-JJ.txt).")
        for warning in getattr(self.cfg, "load_warnings", []):
            self.log("⚠ " + warning)
        self._reload_templates()
        self._set_running(False)
        QTimer.singleShot(0, lambda: self.log("Prêt. Place BlueStacks bien visible (sans le recouvrir), "
                                              "puis utilise l'onglet « Tests » ou « Démarrer »."))

    # --- utilitaires -------------------------------------------------
    def log(self, msg: str):
        """Message de l'interface : fenêtre + fichier journal."""
        self._show_log(msg)
        self.journal.write(msg)

    def _show_log(self, msg: str):
        """Fenêtre seulement (le fichier journal a déjà reçu les messages du programme en cours d'exécution)."""
        self.logbox.appendPlainText(f"[{datetime.now():%H:%M:%S}] {msg}")

    def _open(self, path):
        path.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(path))

    def _return_toggled(self, on: bool):
        self.cfg.return_enabled = bool(on)
        self.return_delay.setEnabled(on)
        self.chk_return_check.setEnabled(on)

    def _threshold_changed(self, v: float):
        self.cfg.threshold = round(v, 2)

    def _grab_game_image(self):
        """Capture du jeu à l'échelle du programme (pour découper l'icône d'un sort)."""
        self.ctx.capture.title_contains = self.cfg.window_title_contains
        return self.ctx.capture.grab()[0]

    # --- objet de soin (potion par défaut, ou pain, etc. choisi dans une capture) -----------------------
    HEAL_TIP = ("Choisis une capture où l'objet est bien visible dans la barre d'objets, puis entoure UNIQUEMENT l'image de "
                "l'objet.\nNe prends PAS le petit nombre (stock) affiché en haut à gauche : commence juste en dessous. "
                "Ce nombre change à chaque utilisation, et le programme s'en sert pour vérifier que l'objet a bien été utilisé.\n"
                "Pour une taille d'image identique à celle du programme, utilise « Capturer le jeu ».")

    def _refresh_heal_thumb(self):
        img = load_icon_image(self.cfg.heal_item_icon)
        if img is None:
            img = load_icon_image(DEFAULT_ICON)
        if img is None:
            self.heal_thumb.clear()
            return
        self.heal_thumb.setPixmap(QPixmap.fromImage(to_qimage(img)).scaled(
            34, 34, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _reload_ui_templates(self):
        self.ctx.ui_templates = load_ui_templates(ui_dir()) + load_ui_templates(spells_dir())

    def set_heal_item(self, crop, name: str | None = None) -> None:
        """Utilise `crop` (image BGR découpée dans une capture) comme objet de soin."""
        self.cfg.heal_item_icon = save_user_icon(crop)
        if name:
            self.heal_name.setText(name)           # met aussi à jour la configuration
        self._reload_ui_templates()
        self._refresh_heal_thumb()
        self.log(f"Objet de soin : « {display_name(self.cfg.heal_item_name)} » (image choisie). "
                 "Vérifie-le avec Tests > Boutons du jeu.")

    def _pick_heal_item(self):
        dlg = CropDialog(self, self._grab_game_image, "Choisir l'objet de soin", self.HEAL_TIP)
        if dlg.exec() != QDialog.Accepted:
            return
        current = self.heal_name.text().strip()
        default = "objet de soin" if current in ("", DEFAULT_NAME) else current
        name, ok = QInputDialog.getText(self, "Nom de l'objet", "Nom de l'objet (affiché dans le journal) :", text=default)
        self.set_heal_item(dlg.crop(), name.strip() if ok and name.strip() else default)

    def _reset_heal_item(self):
        self.cfg.heal_item_icon = DEFAULT_ICON
        delete_user_icon()
        self.heal_name.setText(DEFAULT_NAME)
        self._reload_ui_templates()
        self._refresh_heal_thumb()
        self.log("Objet de soin : potion de vie (image intégrée).")

    def _spells_changed(self):
        """Profil de sorts modifié ou changé : recharge les icônes et les sorts à jouer."""
        self.ctx.ui_templates = load_ui_templates(ui_dir()) + load_ui_templates(spells_dir())
        self.ctx.spells = resolve_spellbook(self.cfg.spell_profile)
        self.log(f"Sorts : profil « {self.ctx.spells.name} ».")

    def _reload_templates(self):
        self.ctx.templates = load_templates(monsters_dir())
        self.ctx.ui_templates = load_ui_templates(ui_dir()) + load_ui_templates(spells_dir())
        monsters = {}
        for t in self.ctx.templates:
            monsters.setdefault(t.monster, 0)
            monsters[t.monster] += 1
        txt = ", ".join(f"{m} ({n} variante{'s' if n > 1 else ''})" for m, n in monsters.items())
        self.info.setText(f"Monstres chargés : {txt or 'aucun : ajoute des images dans le dossier des images'}")
        self.log(f"{len(self.ctx.templates)} image(s) de monstre et "
                 f"{len(self.ctx.ui_templates)} image(s) de bouton chargée(s).")

    def _set_running(self, running: bool):
        self.btn_start.setEnabled(not running)
        self.btn_test.setEnabled(not running)
        self.btn_testui.setEnabled(not running)
        self.btn_testplace.setEnabled(not running)
        self.btn_testcombat.setEnabled(not running)
        self.btn_snap.setEnabled(not running)
        self.btn_seq.setEnabled(not running)
        self.btn_reload.setEnabled(not running)
        self.btn_stop.setEnabled(running)

    def _launch(self, mode: str):
        if self.worker and self.worker.isRunning():
            return
        self.ctx.capture.title_contains = self.cfg.window_title_contains
        self.ctx.spells = resolve_spellbook(self.cfg.spell_profile)
        self.worker = Worker(self.ctx, mode)
        self.worker.log.connect(self._show_log)
        self.worker.frame.connect(self._show_frame)
        self.worker.finished.connect(self._worker_finished)
        self._set_running(True)
        if mode in HIDE_MODES:
            self._prev_state = self.windowState() & ~Qt.WindowMinimized
            self._hidden = True
            self.showMinimized()
            QTimer.singleShot(HIDE_DELAY_MS, self.worker.start)
        else:
            self.worker.start()

    def _worker_finished(self):
        self._set_running(False)
        if getattr(self, "_hidden", False):
            self._hidden = False
            self.setWindowState(self._prev_state | Qt.WindowActive)
            self.show()
            self.raise_()
            self.activateWindow()

    def _stop(self):
        if self.worker:
            self.worker.request_stop()

    def _show_frame(self, img: np.ndarray):
        h, w = img.shape[:2]
        qimg = QImage(img.data, w, h, 3 * w, QImage.Format_BGR888).copy()
        pix = QPixmap.fromImage(qimg).scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview.setPixmap(pix)

    def closeEvent(self, event):
        self._stop()
        if self.worker:
            self.worker.wait(3000)
        try:
            save_config(self.cfg, config_path())
        except OSError:
            pass
        event.accept()


def run():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
