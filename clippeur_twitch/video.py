"""Outils communs : cache des analyses, suivi de l'avancement, lecture du son avec FFmpeg."""

import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Callable

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_CACHE = RACINE / "cache"
DOSSIER_SORTIE = RACINE / "output"

FREQUENCE_SON = 16000  # mono 16 kHz : ce qu'attend le modèle de reconnaissance des sons

# Fonction appelée pour signaler l'avancement : (message, pourcentage ou None).
Suivi = Callable[[str, float | None], None]


def afficher_dans_terminal(message: str, pourcentage: float | None) -> None:
    if pourcentage is None:
        print(message)
    else:
        fin = "\n" if pourcentage >= 100 else ""
        print(f"\r  {pourcentage:5.1f} %  {message}".ljust(70), end=fin, flush=True)


def silencieux(message: str, pourcentage: float | None) -> None:
    pass


# --- Cache -------------------------------------------------------------------------------------

def dossier_cache(video: Path) -> Path:
    """Un dossier de cache par vidéo, identifiée par son nom, sa taille et sa date de modification."""
    info = video.stat()
    empreinte = hashlib.sha1(f"{video.name}|{info.st_size}|{info.st_mtime_ns}".encode()).hexdigest()[:10]
    return DOSSIER_CACHE / f"{nom_de_fichier(video.stem, 40)}_{empreinte}"


def lire_cache(video: Path, nom: str):
    chemin = dossier_cache(video) / f"{nom}.json"
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.is_file() else None


def ecrire_cache(video: Path, nom: str, donnees) -> None:
    dossier = dossier_cache(video)
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / f"{nom}.json").write_text(json.dumps(donnees, ensure_ascii=False, indent=2), encoding="utf-8")


def nom_de_fichier(texte: str, longueur_max: int = 40) -> str:
    nom = re.sub(r"[^\w-]+", "_", texte, flags=re.UNICODE).strip("_")
    return nom[:longueur_max].rstrip("_") or "clip"


def format_horodatage(secondes: float) -> str:
    s = int(secondes)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


# --- Vidéo et son ------------------------------------------------------------------------------

def infos_video(video: Path) -> dict:
    """Durée (s), largeur, hauteur et nombre d'images par seconde."""
    resultat = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate:format=duration",
         "-of", "json", str(video)],
        capture_output=True, text=True, errors="replace",
    )
    if resultat.returncode != 0:
        raise ValueError(f"Impossible de lire « {video.name} » : ce n'est pas une vidéo valide.")
    donnees = json.loads(resultat.stdout)
    flux = donnees["streams"][0]
    haut, _, bas = (flux.get("avg_frame_rate") or "0/1").partition("/")
    ips = float(haut) / float(bas) if float(bas or 0) else 0.0
    return {"duree": float(donnees["format"]["duration"]), "largeur": flux["width"], "hauteur": flux["height"],
            "ips": ips}


def mesurer_volume(video: Path) -> list[float]:
    """Volume de chaque seconde, en décibels (0 = le maximum possible). Lu minute par minute."""
    en_cache = lire_cache(video, "volume")
    if en_cache:
        return en_cache

    import numpy

    frequence = 8000  # suffisant pour un volume, et deux fois plus léger
    volume = []
    lecteur = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a:0", "-vn",
         "-ac", "1", "-ar", str(frequence), "-f", "s16le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    while True:
        octets = lecteur.stdout.read(60 * frequence * 2)
        nb = len(octets) // (frequence * 2)
        if nb == 0:
            break
        son = numpy.frombuffer(octets[: nb * frequence * 2], numpy.int16).astype(numpy.float32) / 32768.0
        rms = numpy.sqrt(numpy.mean(son.reshape(nb, frequence) ** 2, axis=1))
        volume += [round(20 * math.log10(max(float(v), 1e-5)), 1) for v in rms]
    if lecteur.wait() != 0 or not volume:
        raise ValueError(f"Impossible de lire le son de « {video.name} ».")
    ecrire_cache(video, "volume", volume)
    return volume
