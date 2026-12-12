"""Journal de session enregistré dans un fichier : logs/journal_AAAA-MM-JJ.txt (un fichier par jour).

Contient les mêmes lignes que la fenêtre « Journal », plus des lignes de détail qui n'y apparaissent pas (clics sur la
carte avec leur position, écarts de décor…). Les fichiers de plus de `keep_days` jours sont supprimés au démarrage d'une
session. Écrire dans le journal ne doit jamais gêner le programme : toute erreur d'écriture est ignorée."""
import os
import re
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

PREFIX = "journal_"
NOISE_PREFIX = "Aucune cible ("      # une ligne par observation sans monstre : trop répétitive pour le fichier
NOISE_BORDER = re.compile(r"^\d+ monstre\(s\) reconnu\(s\), tous à moins de ")   # idem : monstres tous au bord, observation après observation
NOISE_EVERY_S = 60                   # au plus une de ces lignes par minute (les autres sont comptées)


class Journal:
    def __init__(self, folder: Path | None = None, keep_days: int = 14):
        self._folder = folder
        self.keep_days = keep_days
        self._lock = threading.Lock()
        self._noise_skipped = 0
        self._noise_last = 0.0

    # --- fichier -------------------------------------------------------------------------------------
    def folder(self) -> Path:
        if self._folder is not None:
            return self._folder
        from core.paths import logs_dir
        return logs_dir()

    def path_for(self, day: date | None = None) -> Path:
        return self.folder() / f"{PREFIX}{(day or date.today()):%Y-%m-%d}.txt"

    def _append(self, line: str) -> None:
        if os.environ.get("DOFUSAUTO_NO_JOURNAL"):        # tests : aucun fichier écrit dans le vrai dossier logs
            return
        try:
            with open(self.path_for(), "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def prune(self) -> int:
        """Supprime les journaux plus vieux que keep_days jours. Retourne le nombre de fichiers supprimés."""
        removed = 0
        try:
            limit = date.today() - timedelta(days=max(1, self.keep_days))
            for f in self.folder().glob(f"{PREFIX}*.txt"):
                try:
                    day = datetime.strptime(f.stem[len(PREFIX):], "%Y-%m-%d").date()
                except ValueError:
                    continue
                if day < limit:
                    f.unlink(missing_ok=True)
                    removed += 1
        except OSError:
            pass
        return removed

    # --- écriture ------------------------------------------------------------------------------------
    def _stamp(self) -> str:
        return f"[{datetime.now():%H:%M:%S}]"

    def write(self, text: str) -> None:
        """Une ligne du journal (la même que dans la fenêtre)."""
        with self._lock:
            if text.startswith(NOISE_PREFIX) or NOISE_BORDER.match(text):    # lignes répétitives : une par minute au plus
                now = time.time()
                if now - self._noise_last < NOISE_EVERY_S:
                    self._noise_skipped += 1
                    return
                self._noise_last = now
                if self._noise_skipped:
                    text += f"  [+{self._noise_skipped} observation(s) identique(s) non répétée(s)]"
                    self._noise_skipped = 0
            elif self._noise_skipped:
                self._append(f"{self._stamp()} (… {self._noise_skipped} observation(s) identique(s) non répétée(s))")
                self._noise_skipped = 0
                self._noise_last = 0.0
            self._append(f"{self._stamp()} {text}")

    def trace(self, text: str) -> None:
        """Ligne de détail (fichier seulement, pas dans la fenêtre) : clics, écarts de décor…"""
        with self._lock:
            self._append(f"{self._stamp()}   · {text}")

    # --- sessions ------------------------------------------------------------------------------------
    def start_session(self, header: list[str]) -> None:
        self.prune()
        with self._lock:
            self._noise_skipped = 0
            self._noise_last = 0.0
            self._append("")
            self._append(f"==== Session démarrée le {datetime.now():%Y-%m-%d à %H:%M:%S} ====")
            for line in header:
                self._append(f"     {line}")

    def end_session(self, summary: str) -> None:
        with self._lock:
            if self._noise_skipped:
                self._append(f"{self._stamp()} (… {self._noise_skipped} observation(s) identique(s) non répétée(s))")
                self._noise_skipped = 0
            self._append(f"==== {summary} ====")


def format_duration(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
