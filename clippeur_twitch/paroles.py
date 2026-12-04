"""Transcription de tout le live avec Whisper, mot par mot.

Le live est traité par morceaux de cinq minutes, enregistrés au fur et à mesure : une transcription
interrompue reprend là où elle s'était arrêtée, et un live de six heures ne tient jamais en mémoire d'un bloc.
Elle sert deux fois : à repérer les tournures de phrases (phrases.py) et à écrire les sous-titres.
"""

import os
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path

from clippeur_twitch.video import (FREQUENCE_SON, Suivi, ecrire_cache, format_horodatage, infos_video, lire_cache,
                                   silencieux)

MODELE_PAR_DEFAUT = "small"
LANGUE_PAR_DEFAUT = "fr"
MODELES = ["tiny", "base", "small", "medium", "large-v3"]

DUREE_MORCEAU = 300  # secondes
CHEVAUCHEMENT = 6  # lu en plus à la fin de chaque morceau, pour ne pas couper une phrase en deux
LOT = 8  # passages de 30 s traités en même temps

# Phrases que Whisper invente sur de la musique ou du silence (elles viennent de ses données d'entraînement).
INVENTIONS = re.compile(
    r"sous-?titr|amara\.org|merci d'avoir regard|abonnez-vous|n'oubliez pas de vous abonner|"
    r"thanks? for watching|subscribe to|subtitles by|soustitreur|❤️ par", re.IGNORECASE)


@lru_cache(maxsize=1)
def whisper(modele: str):
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from faster_whisper import WhisperModel  # import lent, fait seulement si nécessaire
    return WhisperModel(modele, device="cpu", compute_type="int8")


@lru_cache(maxsize=1)
def _par_lots(modele: str):
    from faster_whisper import BatchedInferencePipeline
    return BatchedInferencePipeline(whisper(modele))


def lire_son(video: Path, debut: float, duree: float):
    """Son d'un passage, en mono 16 kHz."""
    import numpy

    resultat = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(debut), "-t", str(duree), "-i", str(video), "-map", "0:a:0",
         "-vn", "-ac", "1", "-ar", str(FREQUENCE_SON), "-f", "s16le", "-"], capture_output=True, check=True)
    return numpy.frombuffer(resultat.stdout, numpy.int16).astype(numpy.float32) / 32768.0


def transcrire_son(son, langue: str, modele: str, par_lots: bool = True) -> list[dict]:
    """Phrases d'un passage : [{debut, fin, texte, mots: [{debut, fin, texte}]}], instants comptés depuis son début."""
    if len(son) < FREQUENCE_SON // 2:
        return []
    if par_lots:
        # Plusieurs passages de 30 s décodés ensemble : deux à trois fois plus rapide sur un processeur.
        morceaux, _ = _par_lots(modele).transcribe(son, language=langue, word_timestamps=True, batch_size=LOT)
    else:
        morceaux, _ = whisper(modele).transcribe(son, language=langue, word_timestamps=True, vad_filter=True,
                                                 condition_on_previous_text=False)
    mots = [{"debut": round(m.start, 2), "fin": round(m.end, 2), "texte": m.word.strip()}
            for morceau in morceaux for m in (morceau.words or []) if m.word.strip()]
    return [p for p in decouper_en_phrases(mots) if not INVENTIONS.search(p["texte"])]


def recoller(mots: list[dict]) -> list[dict]:
    """Recolle les morceaux que Whisper sépare : « c » + « 'est » → « c'est », « est » + « -ce » → « est-ce »."""
    colles = []
    for mot in mots:
        texte = mot["texte"]
        if colles and not mot.get("coupure") and (
                texte[0] in "'’-" or colles[-1]["texte"][-1] in "'’-" or not any(c.isalnum() for c in texte)):
            colles[-1] = colles[-1] | {"fin": mot["fin"], "texte": colles[-1]["texte"] + texte}
        else:
            colles.append(dict(mot))
    return colles


def sans_boucles(phrases: list[dict]) -> list[dict]:
    """Retire les phrases que Whisper répète en boucle (« Ah ouais ? » vingt fois de suite sur un bruit).

    Une même phrase est gardée deux fois au plus par demi-minute : une vraie répétition reste possible.
    """
    from clippeur_twitch.phrases import simplifier

    gardees, recentes = [], []  # recentes : [(instant, phrase simplifiée)]
    for p in phrases:
        cle = simplifier(p["texte"])
        recentes = [(t, c) for t, c in recentes if p["debut"] - t <= 30]
        if cle and sum(c == cle for _, c in recentes) >= 2:
            continue
        recentes.append((p["debut"], cle))
        gardees.append(p)
    return gardees


def _recoller_phrases(phrases: list[dict]) -> list[dict]:
    """Applique `recoller` et `sans_boucles` à des phrases déjà en cache (sans effet si c'est déjà fait)."""
    propres = []
    for p in phrases:
        mots = recoller(p["mots"])
        propres.append(p | {"mots": mots, "texte": " ".join(m["texte"] for m in mots) if mots else p["texte"]})
    return sans_boucles(propres)


PAUSE_ENTRE_PHRASES = 0.7  # secondes de silence qui terminent une phrase
DUREE_MAX_PHRASE = 10.0


def decouper_en_phrases(mots: list[dict]) -> list[dict]:
    """Regroupe les mots en phrases : coupure à la ponctuation forte, à un silence, ou au bout de dix secondes.

    Whisper, par lots, rend des blocs de trente secondes : trop longs pour dater une expression ou caler une coupe.
    """
    phrases, courante = [], []

    def fermer():
        if courante:
            phrases.append({"debut": courante[0]["debut"], "fin": courante[-1]["fin"],
                            "texte": " ".join(m["texte"] for m in courante), "mots": list(courante)})
            courante.clear()

    for mot in recoller(mots):
        if courante and (mot["debut"] - courante[-1]["fin"] > PAUSE_ENTRE_PHRASES
                         or courante[-1]["texte"][-1] in ".?!…"
                         or mot["fin"] - courante[0]["debut"] > DUREE_MAX_PHRASE):
            fermer()
        courante.append(mot)
    fermer()
    return phrases


def _decaler(phrases: list[dict], decalage: float) -> list[dict]:
    return [{"debut": round(p["debut"] + decalage, 2), "fin": round(p["fin"] + decalage, 2), "texte": p["texte"],
             "mots": [{"debut": round(m["debut"] + decalage, 2), "fin": round(m["fin"] + decalage, 2),
                       "texte": m["texte"]} for m in p["mots"]]} for p in phrases]


def transcrire_live(video: Path, langue: str = LANGUE_PAR_DEFAUT, modele: str = MODELE_PAR_DEFAUT,
                    suivi: Suivi = silencieux) -> list[dict]:
    """Toutes les phrases du live, avec leurs mots. Reprend une transcription interrompue."""
    nom = f"paroles_{langue}_{modele}"
    etat = lire_cache(video, nom) or {"fait": 0, "complet": False, "phrases": []}
    if etat["complet"]:
        return _recoller_phrases(etat["phrases"])

    duree = infos_video(video)["duree"]
    if etat["fait"]:
        suivi(f"Transcription reprise à {format_horodatage(etat['fait'])}.", None)
    else:
        suivi(f"Chargement du modèle Whisper « {modele} » (téléchargé au premier lancement)...", None)
    depart, fait_au_depart = time.monotonic(), etat["fait"]
    while etat["fait"] < duree:
        debut = etat["fait"]
        son = lire_son(video, debut, DUREE_MORCEAU + CHEVAUCHEMENT)
        phrases = _decaler(transcrire_son(son, langue, modele), debut)
        # Une phrase à cheval sur deux morceaux est gardée entière par le premier, puis ignorée par le second.
        limite = etat["phrases"][-1]["fin"] - 0.2 if etat["phrases"] else 0.0
        etat["phrases"] += [p for p in phrases if limite <= p["debut"] < debut + DUREE_MORCEAU]
        etat["fait"] = min(duree, debut + DUREE_MORCEAU)
        etat["complet"] = etat["fait"] >= duree
        ecrire_cache(video, nom, etat)
        ecoule = time.monotonic() - depart
        reste = ecoule / max(etat["fait"] - fait_au_depart, 1) * (duree - etat["fait"])
        suivi(f"Transcription : {format_horodatage(etat['fait'])} sur {format_horodatage(duree)}, "
              f"reste environ {format_horodatage(reste)}", min(99.9, etat["fait"] / duree * 100))
    suivi("Transcription terminée", 100)
    return _recoller_phrases(etat["phrases"])


def transcription_en_cache(video: Path, langue: str, modele: str) -> list[dict] | None:
    etat = lire_cache(video, f"paroles_{langue}_{modele}")
    return _recoller_phrases(etat["phrases"]) if etat and etat["complet"] else None


def mots_entre(phrases: list[dict], debut: float, fin: float) -> list[dict]:
    """Mots prononcés entre deux instants, avec des instants comptés depuis `debut` (pour les sous-titres)."""
    return [{"debut": round(m["debut"] - debut, 2), "fin": round(min(m["fin"], fin) - debut, 2), "texte": m["texte"]}
            for p in phrases if p["fin"] > debut and p["debut"] < fin
            for m in p["mots"] if debut <= m["debut"] < fin]
