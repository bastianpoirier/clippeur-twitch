"""Ce qui se passe dans le jeu : mouvement de l'image, coupures, flashs, et texte affiché à l'écran.

Deux passages sur la vidéo, tous deux sur les images clés seulement (une toutes les deux secondes sur Twitch),
ce qui évite de décoder les 60 images par seconde d'un live de plusieurs heures :

1. images minuscules (96×54) : mouvement d'une seconde à l'autre, coupures nettes, écran noir, blanc ou rouge ;
2. images lisibles (960 px de large, une toutes les cinq secondes) : lecture du texte par OCR, pour repérer
   « VICTOIRE », « VOUS ÊTES MORT », « Lieu découvert », ou un grand titre qui apparaît au milieu de l'écran.

La zone de la webcam est masquée : les gestes du streamer ne comptent pas pour du gameplay.
"""

import logging
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from clippeur_twitch.phrases import simplifier
from clippeur_twitch.video import Suivi, ecrire_cache, infos_video, lire_cache, silencieux

L_PETIT, H_PETIT = 96, 54
PAS_OCR = 5  # secondes entre deux images lues : un texte important reste affiché plus longtemps que cela
LARGEUR_OCR = 768  # assez pour un grand texte, et bien plus rapide à lire que du 1080p
HAUTEUR_MIN_OCR = 360  # en dessous, le texte du jeu est illisible : la lecture est sautée

# --- Texte du jeu ---------------------------------------------------------------------------------
# Motifs cherchés dans le texte simplifié (minuscules, sans accents). Poids : force de l'événement.
TEXTES = {
    "victoire": (1.0, r"\b(victoire|victory|vous avez gagne|you win|winner|champion|top ?1|mission (accomplie|reussie"
                      r"|complete|passed)|niveau termine|level complete|bravo|felicitations|congratulations)\b"),
    "defaite": (1.0, r"\b(defaite|defeat|game over|vous etes mort|you died|you are dead|wasted|elimine|eliminated|"
                     r"mission echouee|mission failed|echec|busted|vous avez perdu|you lose|k\.?o)\b"),
    "progression": (0.8, r"\b(niveau superieur|level up|nouveau niveau|debloque|unlocked|succes deverrouille|"
                         r"achievement|trophee|nouveau record|new record|quete terminee|quest complete|"
                         r"objectif atteint|rang superieur|promotion|recompense)\b"),
    "decouverte": (0.9, r"\b(lieu decouvert|zone decouverte|decouvert|discovered|nouvelle zone|new area|nouveau lieu|"
                        r"new location|chapitre|chapter|acte [0-9ivx]+|bienvenue|welcome to|entering)\b"),
    "combat": (0.8, r"\b(boss|double kill|triple kill|multi ?kill|quadra|penta|headshot|ace|killing spree|"
                    r"first blood|premier sang|round [0-9]+|manche [0-9]+|fight|final round|sudden death|mort subite)\b"),
}
_TEXTES = {nom: (poids, re.compile(motif)) for nom, (poids, motif) in TEXTES.items()}
LIBELLES = {"victoire": "victoire", "defaite": "défaite", "progression": "progression", "decouverte": "découverte",
            "combat": "combat", "titre": "titre à l'écran"}
# Alertes du stream (abonnements, dons...) : du grand texte qui apparaît, mais qui n'a rien à voir avec le jeu.
ALERTES = re.compile(r"\b(abonn|subscri|sub|follow|don|donation|bits|raid|merci|thanks|prime|tier|cheer|subathon|"
                     r"gifted|offert|twitch|youtube|discord|instagram|tiktok)")
HAUTEUR_TITRE = 0.09  # part de la hauteur de l'image à partir de laquelle un texte compte pour un « grand titre »
OUBLI = 60  # secondes sans voir un texte avant qu'il puisse recompter comme un nouvel événement


def intervalle_images_cles(video: Path) -> float:
    """Écart habituel entre deux images clés, mesuré sur la première minute."""
    resultat = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey", "-show_entries", "frame=pts_time",
         "-read_intervals", "%+60", "-of", "csv=p=0", str(video)], capture_output=True, text=True, errors="replace")
    instants = [float(t) for t in re.findall(r"[\d.]+", resultat.stdout)]
    ecarts = np.diff(instants)
    return float(np.median(ecarts)) if len(ecarts) else 99.0


def _lire_images(video: Path, filtre: str, largeur: int, hauteur: int, cles_seulement: bool):
    """Images brutes (BGR) produites par FFmpeg, une à une."""
    entree = (["-skip_frame", "nokey"] if cles_seulement else []) + ["-i", str(video)]
    with tempfile.TemporaryFile("w+", errors="replace") as erreurs:
        lecteur = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostats", *entree, "-an", "-sn", "-vf", filtre,
             "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=erreurs)
        taille = largeur * hauteur * 3
        try:
            while True:
                octets = lecteur.stdout.read(taille)
                if len(octets) < taille:
                    break
                yield np.frombuffer(octets, np.uint8).reshape(hauteur, largeur, 3)
        finally:
            lecteur.stdout.close()
            if lecteur.wait() not in (0, None) and lecteur.returncode > 0:
                erreurs.seek(0)
                message = erreurs.read()[-600:]
                if message.strip():
                    raise RuntimeError("Lecture de l'image impossible : " + message)


def _masque(cadre: dict | None, infos: dict, largeur: int, hauteur: int) -> tuple[int, int, int, int] | None:
    """Zone de la webcam dans une image réduite : (x1, y1, x2, y2)."""
    if not cadre:
        return None
    ex, ey = largeur / infos["largeur"], hauteur / infos["hauteur"]
    return (max(0, int(cadre["x"] * ex)), max(0, int(cadre["y"] * ey)),
            min(largeur, int(np.ceil((cadre["x"] + cadre["l"]) * ex))),
            min(hauteur, int(np.ceil((cadre["y"] + cadre["h"]) * ey))))


def mesurer_images(video: Path, cadre: dict | None = None, suivi: Suivi = silencieux) -> dict:
    """Par seconde : mouvement (0 à 1), luminosité (0 à 1) et dominante rouge (0 à 1) de la zone du jeu."""
    en_cache = lire_cache(video, "gameplay_images")
    if en_cache:
        return en_cache

    infos = infos_video(video)
    intervalle = intervalle_images_cles(video)
    cles = intervalle <= 4.0  # sinon (fichier réencodé avec peu d'images clés) : toutes les images sont décodées
    zone = np.ones((H_PETIT, L_PETIT), bool)
    masque = _masque(cadre, infos, L_PETIT, H_PETIT)
    if masque:
        zone[masque[1]:masque[3], masque[0]:masque[2]] = False

    mouvement, luminosite, rouge, precedente = [], [], [], None
    duree = max(1, int(infos["duree"]))
    for image in _lire_images(video, f"fps=1,scale={L_PETIT}:{H_PETIT}", L_PETIT, H_PETIT, cles):
        pixels = image[zone].astype(np.float32) / 255.0  # (n, 3) en bleu, vert, rouge
        mouvement.append(0.0 if precedente is None else float(np.abs(pixels - precedente).mean()))
        luminosite.append(float(pixels.mean()))
        rouge.append(float(np.clip(pixels[:, 2] - np.maximum(pixels[:, 0], pixels[:, 1]), 0, 1).mean()))
        precedente = pixels
        if len(mouvement) % 30 == 0:
            suivi("Analyse de l'image du jeu", min(99.9, len(mouvement) / duree * 100))
    suivi("Analyse de l'image du jeu", 100)

    # Avec une image clé toutes les deux secondes, une seconde sur deux répète la précédente (mouvement nul) :
    # chaque seconde prend le plus grand mouvement vu sur l'intervalle.
    pas = int(np.ceil(intervalle)) if cles else 1
    if pas > 1 and mouvement:
        m = np.array(mouvement)
        mouvement = [float(m[max(0, i - pas + 1):i + 1].max()) for i in range(len(m))]
    resultat = {"mouvement": [round(v, 4) for v in mouvement], "luminosite": [round(v, 4) for v in luminosite],
                "rouge": [round(v, 4) for v in rouge], "pas": pas}
    ecrire_cache(video, "gameplay_images", resultat)
    return resultat


def evenements_visuels(mesures: dict) -> list[dict]:
    """Coupures nettes et flashs : [{temps, type, poids}]."""
    mouvement = np.array(mesures["mouvement"])
    lum, rouge = np.array(mesures["luminosite"]), np.array(mesures["rouge"])
    pas = mesures.get("pas", 1)
    evenements = []
    n = len(mouvement)
    for s in range(pas, n):
        avant = s - pas
        # Coupure : l'image change d'un coup, bien plus que d'habitude dans la minute autour.
        voisins = mouvement[max(0, s - 30):s + 30]
        if mouvement[s] > max(0.14, 3.5 * float(np.median(voisins))) and mouvement[s] > mouvement[avant] * 1.5:
            evenements.append({"temps": s, "type": "coupure", "poids": 0.6})
        if lum[s] < 0.04 <= 0.12 <= lum[avant]:
            evenements.append({"temps": s, "type": "écran noir", "poids": 0.7})
        elif lum[s] > 0.85 and lum[avant] < 0.65:
            evenements.append({"temps": s, "type": "flash blanc", "poids": 0.8})
        if rouge[s] > 0.22 and rouge[avant] < 0.10:
            evenements.append({"temps": s, "type": "écran rouge", "poids": 0.9})
    # Le même événement se répète sur les secondes qui se suivent (images clés dédoublées) : un seul est gardé.
    uniques = []
    for e in evenements:
        if not any(u["type"] == e["type"] and e["temps"] - u["temps"] <= max(3, pas + 1) for u in uniques[-6:]):
            uniques.append(e)
    return uniques


# --- Lecture du texte -------------------------------------------------------------------------------

def _moteur_ocr():
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    from rapidocr import RapidOCR
    moteur = RapidOCR()
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    return moteur


def lire_textes(video: Path, cadre: dict | None = None, suivi: Suivi = silencieux) -> list[dict] | None:
    """Textes lus à l'écran : [{temps, texte, hauteur, x, y}] (hauteur et position en part de l'image).

    Renvoie None si la vidéo est trop petite pour être lue, ou si le lecteur de texte n'est pas installé.
    """
    en_cache = lire_cache(video, "gameplay_textes")
    if en_cache is not None:
        return en_cache["textes"]
    infos = infos_video(video)
    if infos["hauteur"] < HAUTEUR_MIN_OCR:
        return None
    try:
        moteur = _moteur_ocr()
    except Exception:
        return None

    largeur = min(LARGEUR_OCR, infos["largeur"]) // 2 * 2
    hauteur = int(round(infos["hauteur"] * largeur / infos["largeur"] / 2)) * 2
    masque = _masque(cadre, infos, largeur, hauteur)
    cles = intervalle_images_cles(video) <= 4.0
    nb_images = max(1, int(infos["duree"] / PAS_OCR))
    textes, derniere = [], None
    for i, image in enumerate(_lire_images(video, f"fps=1/{PAS_OCR},scale={largeur}:{hauteur}", largeur, hauteur, cles)):
        temps = i * PAS_OCR
        if i % 10 == 0:
            suivi("Lecture du texte affiché par le jeu", min(99.9, i / nb_images * 100))
        image = image.copy()
        if masque:
            image[masque[1]:masque[3], masque[0]:masque[2]] = 0
        # Image presque identique à la dernière lue (menu, pause) : rien de nouveau à lire.
        petite = image[::8, ::8].astype(np.int16)
        if derniere is not None and np.abs(petite - derniere).mean() < 2.0:
            continue
        derniere = petite
        try:
            resultat = moteur(image, use_cls=False)
        except Exception:
            continue
        if resultat is None or resultat.txts is None:
            continue
        for boite, texte, score in zip(resultat.boxes, resultat.txts, resultat.scores):
            if score < 0.75 or len(texte.strip()) < 3:
                continue
            boite = np.array(boite, float)
            textes.append({"temps": temps, "texte": texte.strip(),
                           "hauteur": round(float(boite[:, 1].max() - boite[:, 1].min()) / hauteur, 3),
                           "x": round(float(boite[:, 0].mean()) / largeur, 3),
                           "y": round(float(boite[:, 1].mean()) / hauteur, 3)})
    suivi("Lecture du texte affiché par le jeu", 100)
    ecrire_cache(video, "gameplay_textes", {"textes": textes})
    return textes


def evenements_texte(textes: list[dict]) -> list[dict]:
    """Événements annoncés par le texte du jeu : [{temps, type, poids, texte}].

    Un texte ne compte qu'à son apparition : « Round 3 » affiché pendant cinq minutes ne fait qu'un événement.
    """
    evenements, dernier_vu, dernier_type = [], {}, {}
    for t in sorted(textes, key=lambda t: t["temps"]):
        simple = simplifier(t["texte"])
        if len(simple) < 3:
            continue
        deja_vu = t["temps"] - dernier_vu.get(simple, -1e9) <= OUBLI
        dernier_vu[simple] = t["temps"]
        if deja_vu:
            continue
        trouve = None
        for nom, (poids, motif) in _TEXTES.items():
            if motif.search(simple):
                trouve = (nom, poids)
                break
        if trouve is None:
            # Grand texte nouveau au milieu de l'écran : nom d'une zone, d'un boss, d'un chapitre...
            lettres = sum(c.isalpha() for c in simple)
            if (t["hauteur"] >= HAUTEUR_TITRE and lettres >= 4 and lettres >= 0.7 * len(simple.replace(" ", ""))
                    and 0.3 <= t["x"] <= 0.7 and 0.15 <= t["y"] <= 0.7 and not ALERTES.search(simple)):
                # Poids modeste : dans un monde ouvert, une enseigne ou un panneau du décor passe aussi par là.
                trouve = ("titre", 0.35)
        if trouve is None:
            continue
        nom, poids = trouve
        if t["temps"] - dernier_type.get(nom, -1e9) <= 20 and nom != "titre":
            dernier_type[nom] = t["temps"]
            continue  # même événement, écrit sur plusieurs lignes ou relu à l'image suivante
        dernier_type[nom] = t["temps"]
        evenements.append({"temps": t["temps"], "type": nom, "poids": poids, "texte": t["texte"]})
    return evenements


# --- Note -------------------------------------------------------------------------------------------

def _bosses(evenements: list[dict], duree: int, avant: int, apres: int) -> np.ndarray:
    """Chaque événement fait monter la note de `avant` secondes avant à `apres` secondes après lui."""
    note = np.zeros(duree)
    for e in evenements:
        debut, fin = max(0, int(e["temps"]) - avant), min(duree, int(e["temps"]) + apres + 1)
        note[debut:fin] = np.maximum(note[debut:fin], e["poids"])
    return note


def note_gameplay(mesures: dict, textes: list[dict] | None, duree: int) -> tuple[np.ndarray, list[dict]]:
    """Note de 0 à 1 par seconde, et la liste des événements repérés (visuels et texte).

    Avec texte : 50 % texte, 30 % mouvement, 20 % coupures et flashs. Sans texte : 60 % mouvement, 40 % le reste.
    """
    mouvement = np.zeros(duree)
    brut = np.array(mesures["mouvement"][:duree])
    mouvement[:len(brut)] = brut
    lisse = np.convolve(mouvement, np.ones(5) / 5, mode="same")
    actif = lisse[lisse > 0.002]
    if len(actif) > 30:
        bas, haut = np.percentile(actif, 50), np.percentile(actif, 97)
        note_mouvement = np.clip((lisse - bas) / max(haut - bas, 0.01), 0, 1)
    else:
        note_mouvement = np.zeros(duree)

    visuels = evenements_visuels(mesures)
    note_visuels = _bosses(visuels, duree, 2, 6)
    if textes is None:
        return np.clip(0.6 * note_mouvement + 0.4 * note_visuels, 0, 1), visuels
    ecrits = evenements_texte(textes)
    # Le texte arrive après l'action (« VICTOIRE » s'affiche une fois le combat fini) : la bosse part huit secondes avant.
    note_texte = _bosses(ecrits, duree, 8, 4)
    note = np.clip(0.5 * note_texte + 0.3 * note_mouvement + 0.2 * note_visuels, 0, 1)
    return note, sorted(visuels + ecrits, key=lambda e: e["temps"])
