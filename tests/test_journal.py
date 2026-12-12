"""Journal de session dans un fichier (logs/journal_AAAA-MM-JJ.txt).

    python tests/test_journal.py
"""
import os
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

os.environ.pop("DOFUSAUTO_NO_JOURNAL", None)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import journal as jr   # noqa: E402

failures = 0


def check(ok, text):
    global failures
    print(f"[{'OK' if ok else 'ÉCHEC'}] {text}")
    failures += not ok


def main():
    tmp = Path(tempfile.mkdtemp())
    j = jr.Journal(tmp, keep_days=14)

    j.start_session(["DofusAuto test", "Réglages : seuil 0.80"])
    j.write("Démarré. Appuie sur F12 pour arrêter.")
    j.trace("Clic carte [monstre] en (500, 400) : 50 % depuis la gauche")
    j.end_session("Fin de session : durée 0:00:05 · 3 combat(s) terminé(s)")
    f = j.path_for()
    text = f.read_text(encoding="utf-8")
    check(f.name == f"journal_{date.today():%Y-%m-%d}.txt", f"un fichier par jour : {f.name}")
    check("==== Session démarrée le" in text and "DofusAuto test" in text and "Réglages : seuil 0.80" in text,
          "en-tête de session (version, réglages)")
    check("] Démarré. Appuie sur F12 pour arrêter." in text, "les lignes du programme sont horodatées")
    check("   · Clic carte [monstre] en (500, 400)" in text, "les lignes de détail (clics) sont repérables")
    check(text.rstrip().endswith("==== Fin de session : durée 0:00:05 · 3 combat(s) terminé(s) ===="), "résumé de fin de session")

    # « Aucune cible » : une ligne par minute au plus
    j2 = jr.Journal(Path(tempfile.mkdtemp()))
    for _ in range(200):
        j2.write("Aucune cible (meilleur score 0.41, seuil 0.80) · image 1920×1020")
    j2.write("Cible : sanglier_gris/devant_gauche score 0.91")
    t2 = j2.path_for().read_text(encoding="utf-8")
    check(t2.count("Aucune cible (") == 1 and "199 observation(s)" in t2 and "Cible : sanglier_gris" in t2,
          "200 « Aucune cible » de suite : 1 ligne + un compte, la ligne suivante est bien écrite")

    # « monstres tous au bord de la carte » : même regroupement
    j5 = jr.Journal(Path(tempfile.mkdtemp()))
    border = "2 monstre(s) reconnu(s), tous à moins de 8 % du bord de la carte : je n'y touche pas (ils risquent de me faire changer de carte), j'attends qu'ils s'éloignent."
    for _ in range(100):
        j5.write(border)
    j5.write("Cible : plaine/devant_gauche score 0.92")
    t5 = j5.path_for().read_text(encoding="utf-8")
    check(t5.count("tous à moins de 8 %") == 1 and "99 observation(s)" in t5 and "Cible : plaine" in t5,
          "100 lignes « monstres tous au bord » de suite : 1 ligne + un compte")
    j6 = jr.Journal(Path(tempfile.mkdtemp()))
    for _ in range(3):
        j6.write("Cible : sanglier_gris/devant_gauche score 0.91 en (500, 400)")
    check(j6.path_for().read_text(encoding="utf-8").count("Cible : sanglier_gris") == 3, "les autres lignes ne sont jamais regroupées")

    # nettoyage des vieux journaux
    j3 = jr.Journal(Path(tempfile.mkdtemp()), keep_days=14)
    old = j3.folder() / f"journal_{date.today() - timedelta(days=30):%Y-%m-%d}.txt"
    recent = j3.folder() / f"journal_{date.today() - timedelta(days=3):%Y-%m-%d}.txt"
    other = j3.folder() / "notes.txt"
    for p in (old, recent, other):
        p.write_text("x", encoding="utf-8")
    removed = j3.prune()
    check(removed == 1 and not old.exists() and recent.exists() and other.exists(),
          "les journaux de plus de 14 jours sont supprimés, pas les récents ni les autres fichiers")

    # jamais bloquant : dossier impossible
    j4 = jr.Journal(Path("/proc/nexiste/pas"))
    try:
        j4.write("test"); j4.trace("test"); j4.start_session(["x"]); j4.end_session("x")
        check(True, "dossier inaccessible : aucune erreur, le programme n'est pas gêné")
    except Exception as e:
        check(False, f"dossier inaccessible : {e}")

    check(jr.format_duration(3725) == "1:02:05", "durée affichée en h:mm:ss")

    # session complète lancée comme dans la fenêtre : en-tête, lignes du programme, détails, résumé
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["DOFUSAUTO_NO_JOURNAL"] = "1"                 # la fenêtre ne doit pas écrire dans le vrai dossier logs
    from PySide6.QtWidgets import QApplication
    import gui.app as app_mod
    app = QApplication.instance() or QApplication([])
    win = app_mod.MainWindow()
    os.environ.pop("DOFUSAUTO_NO_JOURNAL", None)
    folder = Path(tempfile.mkdtemp())
    win.journal = jr.Journal(folder)
    win.ctx.journal = win.journal
    win.cfg.return_enabled = True

    def fake_run_phases(ctx, should_stop, on_frame=None):
        ctx.log("Démarré. Appuie sur F12 pour arrêter.")
        ctx.trace("Clic carte [monstre] en (900, 500) : 45 % depuis la gauche")
        ctx.stats["combats"] = 4
        ctx.stats["map_changes"] = 1
        ctx.log("✔ Combat n°4 terminé.")
    old_run = app_mod.run_phases
    app_mod.run_phases = fake_run_phases
    shown = []
    try:
        w = app_mod.Worker(win.ctx, "loop")
        w.log.connect(shown.append)
        w.run()
        win.log("message de l'interface")
    finally:
        app_mod.run_phases = old_run
    t = win.journal.path_for().read_text(encoding="utf-8")
    check(f"DofusAuto {app_mod.VERSION}" in t and "Retour sur la carte d'origine : oui, après 300 s sans monstre" in t
          and "Monstres :" in t and "Détection : seuil" in t, "en-tête de session : version, réglages, monstres chargés")
    check("] Démarré. Appuie sur F12" in t and "] ✔ Combat n°4 terminé." in t and "message de l'interface" in t,
          "les lignes du programme ET celles de l'interface arrivent dans le fichier")
    check("   · Clic carte [monstre] en (900, 500)" in t and not any("Clic carte" in x for x in shown),
          "les clics sont dans le fichier seulement, pas dans la fenêtre")
    check(shown == ["Démarré. Appuie sur F12 pour arrêter.", "✔ Combat n°4 terminé."], "la fenêtre reçoit toujours ses lignes, une seule fois")
    check("==== Fin de session : durée 0:00:0" in t and "4 combat(s) terminé(s)" in t and "1 changement(s) de carte détecté(s)" in t,
          "résumé : durée, combats, changements de carte")
    win.deleteLater()
    print("RÉSULTAT : " + ("tous les tests réussis" if not failures else f"{failures} échec(s)"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
