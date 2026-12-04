"""Le mode automatique : trouver le dernier live terminé d'une chaîne, le télécharger, le clipper, et envoyer
les clips en brouillon sur TikTok.

Fait pour être lancé chaque nuit par le planificateur de tâches de Windows (automatique.bat). Les lives déjà
traités sont notés dans cache/automatique.json : une relance ne refait jamais le même live. Un live encore en
cours est laissé de côté jusqu'à ce qu'il soit fini.

La liste des lives vient de yt-dlp, qui lit la page publique de la chaîne : aucun compte Twitch n'est nécessaire.
"""

import json
import os
import re
import subprocess
import sys
import time

from clippeur_twitch.video import DOSSIER_CACHE

FICHIER_ETAT = DOSSIER_CACHE / "automatique.json"
DUREE_MIN = 20 * 60  # un replay de moins de 20 minutes (coupure, test) n'est pas traité
ECHECS_MAX = 3  # un live qui échoue est retenté les nuits suivantes, trois fois au plus


def _yt_dlp(*arguments: str) -> subprocess.CompletedProcess:
    # Sans PYTHONUTF8, yt-dlp écrit dans l'encodage de la console Windows et les accents des titres sont perdus.
    return subprocess.run([sys.executable, "-m", "yt_dlp", "--no-warnings", *arguments],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
                          env=os.environ | {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})


def derniers_lives(chaine: str, nombre: int = 5) -> list[dict]:
    """Les derniers replays de la chaîne, du plus récent au plus ancien : [{numero, titre, duree}]."""
    resultat = _yt_dlp("--flat-playlist", "--playlist-end", str(nombre), "--print", "%(id)s\t%(duration)s\t%(title)s",
                       f"https://www.twitch.tv/{chaine}/videos?filter=archives&sort=time")
    if resultat.returncode != 0:
        raise RuntimeError(f"Impossible de lister les lives de « {chaine} » : {resultat.stderr.strip()[-300:]}")
    lives = []
    for ligne in resultat.stdout.splitlines():
        morceaux = ligne.split("\t", 2)
        if len(morceaux) == 3 and morceaux[0].lstrip("v").isdigit():
            duree = float(morceaux[1]) if morceaux[1] not in ("NA", "None", "") else 0.0
            lives.append({"numero": morceaux[0].lstrip("v"), "duree": duree, "titre": morceaux[2].strip()})
    return lives


def en_direct(chaine: str) -> bool:
    """Vrai si la chaîne est en direct en ce moment : son dernier replay n'est alors pas encore complet."""
    resultat = _yt_dlp("--print", "%(live_status)s", "--skip-download", f"https://www.twitch.tv/{chaine}")
    return resultat.returncode == 0 and "is_live" in resultat.stdout


FICHIER_CHAINES = DOSSIER_CACHE / "chaines.json"


def nom_de_chaine(texte: str) -> str:
    """« https://www.twitch.tv/Vlad_CKA/videos » ou « @Vlad_CKA » → « vlad_cka »."""
    texte = texte.strip().rstrip("/")
    trouve = re.search(r"twitch\.tv/([A-Za-z0-9_]+)", texte)
    nom = trouve.group(1) if trouve else texte.lstrip("@")
    if not re.fullmatch(r"[A-Za-z0-9_]{3,25}", nom):
        raise ValueError(f"« {texte} » n'est pas un nom de chaîne Twitch (lettres, chiffres et _ seulement).")
    return nom.lower()


def chaines_suivies(donnees: list[str] | None = None) -> list[str]:
    """Les chaînes données, retenues pour la prochaine fois ; sans rien de donné, celles retenues."""
    if donnees:
        chaines = list(dict.fromkeys(nom_de_chaine(c) for c in donnees))
        FICHIER_CHAINES.parent.mkdir(parents=True, exist_ok=True)
        FICHIER_CHAINES.write_text(json.dumps(chaines), encoding="utf-8")
        return chaines
    if FICHIER_CHAINES.is_file():
        return json.loads(FICHIER_CHAINES.read_text(encoding="utf-8"))
    return []


def lire_etat() -> dict:
    if FICHIER_ETAT.is_file():
        return json.loads(FICHIER_ETAT.read_text(encoding="utf-8"))
    return {"traites": {}}


def noter(etat: dict, numero: str, infos: dict) -> None:
    etat["traites"][numero] = infos | {"date": time.strftime("%Y-%m-%d %H:%M")}
    FICHIER_ETAT.parent.mkdir(parents=True, exist_ok=True)
    FICHIER_ETAT.write_text(json.dumps(etat, ensure_ascii=False, indent=2), encoding="utf-8")


def lives_a_traiter(lives: list[dict], etat: dict, live_en_cours: bool, maximum: int = 1) -> list[dict]:
    """Les lives pas encore traités, du plus récent au plus ancien, sans le live en cours ni les replays trop courts.

    Un live réussi n'est jamais refait ; un live en échec est retenté, jusqu'à ECHECS_MAX fois.
    """
    candidats = lives[1:] if live_en_cours else lives

    def deja_fait(numero: str) -> bool:
        infos = etat["traites"].get(numero)
        if infos is None:
            return False
        return infos.get("echecs", 0) == 0 or infos["echecs"] >= ECHECS_MAX

    return [l for l in candidats if not deja_fait(l["numero"]) and l["duree"] >= DUREE_MIN][:maximum]
