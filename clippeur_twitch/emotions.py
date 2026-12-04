"""Les moments d'émotion : quelqu'un s'énerve, est choqué, ou rit aux éclats. Ce sont les meilleurs clips.

Trois émotions, chacune repérée par plusieurs indices qui se renforcent :

| Émotion | Indices |
|---|---|
| rire    | sourire ou éclat de rire sur le visage du streamer, rires entendus, mots (« ha ha ha », « je suis mort ») |
| colère  | ton qui monte pendant un dialogue, mots (« ferme ta gueule », « calme-toi »), cris entendus, visage fermé |
| choc    | visage surpris, mots (« c'est pas possible », « oh mon dieu »), cris entendus |

Le visage est lu dans la webcam, deux fois par seconde, par un petit modèle de reconnaissance des expressions
(FER+, 35 Mo, gratuit, sur le processeur). Chaque indice est rapporté aux habitudes du streamer : quelqu'un
qui sourit tout le temps n'est pas « en fou rire » tout le live.
"""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from clippeur_twitch.video import Suivi, ecrire_cache, infos_video, lire_cache, silencieux

DEPOT_FER, FICHIER_FER = "onnxmodelzoo/emotion-ferplus-8", "emotion-ferplus-8.onnx"
EXPRESSIONS_FER = ["neutre", "joie", "surprise", "tristesse", "colere", "degout", "peur", "mepris"]
IMAGES_PAR_SECONDE = 2
LARGEUR_MAX_WEBCAM = 480  # pixels : la webcam est réduite à cette largeur, le visage reste net

EMOTIONS = ("rire", "colere", "choc")
LIBELLES = {"rire": "fou rire", "colere": "dispute", "choc": "choc"}
# Indices de chaque émotion, avec leur force : 1 indice à fond donne au plus cette note.
INDICES = {
    "rire": {"visage_joie": 0.9, "sons_rires": 0.8, "mots_joie": 0.7},
    "colere": {"voix_forte": 0.85, "mots_colere": 0.8, "sons_cris": 0.6, "visage_colere": 0.6},
    "choc": {"visage_surprise": 0.8, "mots_choc": 0.75, "sons_cris": 0.5},
}
NOMS_INDICES = {"visage_joie": "sourire", "sons_rires": "rires entendus", "mots_joie": "mots",
                "voix_forte": "ton qui monte", "mots_colere": "mots", "sons_cris": "cris",
                "visage_colere": "visage fermé", "visage_surprise": "visage surpris", "mots_choc": "mots"}
DUREE_EFFET_MOTS = 8  # secondes pendant lesquelles une expression d'émotion compte


def _moyenne(valeurs: np.ndarray, fenetre: int) -> np.ndarray:
    if len(valeurs) == 0:
        return valeurs
    return np.convolve(valeurs, np.ones(fenetre) / fenetre, mode="same")


def _maximum(valeurs: np.ndarray, fenetre: int) -> np.ndarray:
    """Maximum glissant centré."""
    n = len(valeurs)
    if n == 0:
        return valeurs
    rembourre = np.pad(valeurs, (fenetre // 2, fenetre - 1 - fenetre // 2), constant_values=-np.inf)
    return np.lib.stride_tricks.sliding_window_view(rembourre, fenetre).max(axis=1)[:n]


def _par_rapport_a_l_habitude(valeurs: np.ndarray, vues: np.ndarray | None = None) -> np.ndarray:
    """0 jusqu'au niveau d'un quart d'heure ordinaire (75e centile), 1 au niveau des moments les plus forts du
    live (99e centile). Un streamer qui sourit souvent ne passe pas pour être en fou rire tout le live."""
    base = valeurs[vues] if vues is not None and vues.any() else valeurs
    if len(base) < 10:
        return np.zeros_like(valeurs)
    bas, haut = np.percentile(base, 75), np.percentile(base, 99)
    return np.clip((valeurs - bas) / max(haut - bas, 0.05), 0, 1)


# --- Visage ------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _modele_fer():
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import onnxruntime
    from huggingface_hub import hf_hub_download

    return onnxruntime.InferenceSession(hf_hub_download(DEPOT_FER, FICHIER_FER), providers=["CPUExecutionProvider"])


def expression(image_bgr: np.ndarray, visage: tuple) -> np.ndarray:
    """Probabilités des huit expressions (ordre de EXPRESSIONS_FER) pour un visage (x, y, l, h) de l'image."""
    import cv2

    x, y, l, h = visage
    cx, cy, cote = x + l / 2, y + h / 2, max(l, h) * 1.15
    x0, y0 = int(max(0, cx - cote / 2)), int(max(0, cy - cote / 2))
    x1, y1 = int(min(image_bgr.shape[1], cx + cote / 2)), int(min(image_bgr.shape[0], cy + cote / 2))
    gris = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    entree = cv2.resize(gris, (64, 64)).astype(np.float32)[None, None]
    modele = _modele_fer()
    scores = modele.run(None, {modele.get_inputs()[0].name: entree})[0][0]
    probabilites = np.exp(scores - scores.max())
    return probabilites / probabilites.sum()


def lire_visage(video: Path, cadre: dict, suivi: Suivi = silencieux) -> dict:
    """Expressions du streamer seconde par seconde : {joie, surprise, colere, vu}, chacune une liste de 0 à 1.

    « colere » réunit colère, dégoût et mépris : le modèle les confond souvent sur un visage qui s'énerve.
    """
    en_cache = lire_cache(video, "visage")
    if en_cache:
        return en_cache
    from clippeur_twitch.gameplay import _lire_images
    from clippeur_twitch.webcam import _detecteur

    duree = int(infos_video(video)["duree"])
    echelle = min(1.0, LARGEUR_MAX_WEBCAM / cadre["l"])
    largeur, hauteur = int(cadre["l"] * echelle) // 2 * 2, int(cadre["h"] * echelle) // 2 * 2
    filtre = (f"fps={IMAGES_PAR_SECONDE},crop={cadre['l']}:{cadre['h']}:{cadre['x']}:{cadre['y']},"
              f"scale={largeur}:{hauteur}")
    detecter = _detecteur()
    resultat = {nom: [0.0] * duree for nom in ("joie", "surprise", "colere", "vu")}
    for i, image in enumerate(_lire_images(video, filtre, largeur, hauteur, False)):
        seconde = i // IMAGES_PAR_SECONDE
        if seconde >= duree:
            break
        visages = detecter(image)
        if visages:
            p = expression(image, max(visages, key=lambda v: v[2] * v[3]))
            for nom, valeur in (("joie", p[1]), ("surprise", p[2]), ("colere", p[4] + p[5] + p[7]), ("vu", 1.0)):
                resultat[nom][seconde] = round(max(resultat[nom][seconde], float(valeur)), 3)
        if i % 60 == 0:
            suivi("Lecture du visage du streamer", min(99.9, seconde / max(duree, 1) * 100))
    suivi("Lecture du visage du streamer", 100)
    ecrire_cache(video, "visage", resultat)
    return resultat


# --- Indices -----------------------------------------------------------------------------------------

def _sur(valeurs, duree: int) -> np.ndarray:
    resultat = np.zeros(duree)
    valeurs = np.asarray(valeurs if valeurs is not None else [], float)[:duree]
    resultat[:len(valeurs)] = valeurs
    return resultat


def indices_visage(visage: dict, duree: int) -> dict:
    vu = _sur(visage["vu"], duree) > 0
    joie = _par_rapport_a_l_habitude(_moyenne(_sur(visage["joie"], duree), 4), vu)
    # Un éclat de rire dure plusieurs secondes ; une surprise peut ne durer qu'un instant.
    surprise = _par_rapport_a_l_habitude(_maximum(_sur(visage["surprise"], duree), 3), vu)
    colere = _par_rapport_a_l_habitude(_moyenne(_sur(visage["colere"], duree), 4), vu)
    return {"visage_joie": joie, "visage_surprise": surprise, "visage_colere": colere}


def indices_mots(expressions: list[dict], duree: int) -> dict:
    """Une expression de colère, de choc ou de joie fait monter son émotion pendant quelques secondes."""
    resultat = {f"mots_{nom}": np.zeros(duree) for nom in ("colere", "choc", "joie")}
    effet = np.linspace(1.0, 0.4, DUREE_EFFET_MOTS)
    for e in expressions:
        cle = f"mots_{e['famille']}"
        s = int(e["temps"]) - 2  # l'émotion se voit souvent juste avant les mots qui la disent
        if cle in resultat and 0 <= s + 2 < duree:
            a, b = max(0, s), min(duree, s + DUREE_EFFET_MOTS)
            resultat[cle][a:b] += e["poids"] * effet[a - s:b - s]
    return {cle: np.clip(v, 0, 1) for cle, v in resultat.items()}


def indice_voix_forte(volume: list[float] | None, phrases: list[dict] | None, dialogue, duree: int) -> np.ndarray:
    """Ton qui monte pendant un dialogue : on parle nettement plus fort que d'habitude, à plusieurs."""
    if not volume or not phrases or dialogue is None:
        return np.zeros(duree)
    v = _sur(volume, duree)
    parle = np.zeros(duree, bool)
    for p in phrases:
        parle[int(p["debut"]):min(duree, int(np.ceil(p["fin"])))] = True
    if parle.sum() < 30:
        return np.zeros(duree)
    bas, haut = np.percentile(v[parle], 50), np.percentile(v[parle], 95)
    fort = np.where(parle, np.clip((v - bas) / max(haut - bas, 1.0), 0, 1), 0.0)
    return np.clip(_moyenne(fort, 6) * 1.5, 0, 1) * _sur(dialogue, duree)


def indices_sons(sons: dict | None, duree: int) -> dict:
    if not sons:
        return {}
    return {"sons_rires": _par_rapport_a_l_habitude(_sur(sons.get("rires"), duree)),
            "sons_cris": _par_rapport_a_l_habitude(_sur(sons.get("cris"), duree))}


# --- Note --------------------------------------------------------------------------------------------

def combiner(indices: dict, duree: int) -> dict:
    """Note d'émotion par seconde (0 à 1), la note de chaque émotion, et les indices utilisés.

    Les indices d'une même émotion se renforcent sans dépasser 1 (« ou » probabiliste) : deux indices moyens
    valent plus qu'un seul, et un indice fort suffit.
    """
    types = {}
    for emotion, forces in INDICES.items():
        reste = np.ones(duree)
        for nom, force in forces.items():
            if nom in indices:
                reste *= 1 - force * np.clip(indices[nom], 0, 1)
        types[emotion] = 1 - reste
    note = np.max(np.stack(list(types.values())), axis=0) if types else np.zeros(duree)
    return {"note": note, "types": types, "indices": indices}


def analyser(duree: int, visage: dict | None = None, expressions: list[dict] | None = None,
             sons: dict | None = None, volume: list[float] | None = None, phrases: list[dict] | None = None,
             dialogue=None) -> dict | None:
    """Tous les indices disponibles, combinés. None s'il n'y en a aucun."""
    indices = {}
    if visage:
        indices |= indices_visage(visage, duree)
    if expressions:
        indices |= indices_mots(expressions, duree)
    indices |= indices_sons(sons, duree)
    if dialogue is not None:
        indices["voix_forte"] = indice_voix_forte(volume, phrases, dialogue, duree)
    return combiner(indices, duree) if indices else None


def emotion_dominante(emotion: dict, debut: int, fin: int) -> tuple[str, float, list[str]]:
    """L'émotion la plus forte d'un passage, sa note, et les indices qui l'ont fait repérer."""
    nom = max(emotion["types"], key=lambda e: float(emotion["types"][e][debut:fin].max(initial=0)))
    force = float(emotion["types"][nom][debut:fin].max(initial=0))
    indices = [NOMS_INDICES[i] for i in INDICES[nom]
               if i in emotion["indices"] and emotion["indices"][i][debut:fin].max(initial=0) >= 0.4]
    return nom, force, list(dict.fromkeys(indices))
