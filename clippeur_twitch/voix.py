"""Qui parle : le streamer, ou une autre voix (un autre joueur, un invité).

Les scènes de dialogue, où le streamer et quelqu'un d'autre se répondent, font les meilleurs clips. Pour les
repérer, chaque phrase de la transcription reçoit une « empreinte de voix » calculée par un petit modèle de
reconnaissance du locuteur (WeSpeaker ResNet34, 26 Mo, gratuit, exécuté sur le processeur).

Le streamer est la voix qu'on entend le plus souvent dans son propre live : on prend l'empreinte moyenne des
phrases qui se ressemblent le plus, puis chaque phrase est comparée à cette moyenne. Le seuil entre « streamer »
et « autre » est choisi sur chaque live, là où les ressemblances se séparent le mieux en deux groupes.
"""

import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from clippeur_twitch.video import FREQUENCE_SON, Suivi, ecrire_cache, infos_video, lire_cache, silencieux

DEPOT_MODELE, FICHIER_MODELE = "Wespeaker/wespeaker-voxceleb-resnet34-LM", "voxceleb_resnet34_LM.onnx"
DUREE_MIN, DUREE_MAX = 0.7, 6.0  # secondes : plus court, l'empreinte n'est pas fiable ; plus long, inutile
DUREE_MORCEAU = 300  # le son est lu par morceaux de cinq minutes
SEUIL_PAR_DEFAUT = 0.45
STREAMER, AUTRE = "streamer", "autre"

# Dialogue : sur une fenêtre de 20 s, des changements de voix rapprochés, et chacun parle un peu.
FENETRE_DIALOGUE = 20
ECART_REPLIQUE = 3.0  # secondes de silence au plus entre deux répliques qui se répondent
REPLIQUES_PLEINES = 5  # nombre de changements de voix qui donne la note maximale
PAROLE_PLEINE = 4.0  # secondes de parole de chacun qui donnent la note maximale


# --- Empreinte de voix ---------------------------------------------------------------------------

_LONGUEUR, _PAS, _FFT, _BANDES = 400, 160, 512, 80


def _filtres_mel() -> np.ndarray:
    mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)  # noqa: E731
    bas, haut = mel(20.0), mel(FREQUENCE_SON / 2)
    pas = (haut - bas) / (_BANDES + 1)
    mels = mel(np.arange(_FFT // 2 + 1) * FREQUENCE_SON / _FFT)
    gauche = bas + np.arange(_BANDES)[:, None] * pas
    return np.maximum(0.0, np.minimum((mels[None, :] - gauche) / pas, (gauche + 2 * pas - mels[None, :]) / pas))


_FILTRES = _filtres_mel()
# Fenêtre « povey » de Kaldi, celle avec laquelle le modèle a été entraîné.
_FENETRE = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_LONGUEUR) / (_LONGUEUR - 1))) ** 0.85


def bandes_de_frequence(son: np.ndarray) -> np.ndarray:
    """Spectre mel en 80 bandes, une ligne toutes les 10 ms, centré : l'entrée attendue par le modèle."""
    son = son.astype(np.float64) * 32768.0  # le modèle a appris sur du son en entiers 16 bits
    nb = 1 + (len(son) - _LONGUEUR) // _PAS
    if nb < 1:
        return np.zeros((0, _BANDES), np.float32)
    trames = son[np.arange(_LONGUEUR)[None, :] + _PAS * np.arange(nb)[:, None]]
    trames -= trames.mean(axis=1, keepdims=True)
    trames[:, 1:] -= 0.97 * trames[:, :-1]
    trames[:, 0] -= 0.97 * trames[:, 0]
    trames *= _FENETRE
    puissance = np.abs(np.fft.rfft(trames, n=_FFT)) ** 2
    bandes = np.log(np.maximum(puissance @ _FILTRES.T, np.finfo(np.float32).eps))
    return (bandes - bandes.mean(axis=0)).astype(np.float32)


@lru_cache(maxsize=1)
def _modele():
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import onnxruntime
    from huggingface_hub import hf_hub_download

    return onnxruntime.InferenceSession(hf_hub_download(DEPOT_MODELE, FICHIER_MODELE),
                                        providers=["CPUExecutionProvider"])


def empreinte(son: np.ndarray) -> np.ndarray | None:
    """Empreinte de voix (256 nombres, de longueur 1) d'un bout de son, ou None s'il est trop court."""
    bandes = bandes_de_frequence(son)
    if len(bandes) < int(DUREE_MIN * 100):
        return None
    modele = _modele()
    resultat = modele.run(None, {modele.get_inputs()[0].name: bandes[None]})[0][0]
    norme = float(np.linalg.norm(resultat))
    return resultat / norme if norme > 0 else None


# --- Qui parle -------------------------------------------------------------------------------------

def voix_principale(empreintes: np.ndarray, tours: int = 5) -> np.ndarray:
    """Empreinte moyenne de la voix la plus présente : on garde à chaque tour la moitié la plus ressemblante."""
    centre = empreintes.mean(axis=0)
    for _ in range(tours):
        centre /= np.linalg.norm(centre)
        ressemblance = empreintes @ centre
        centre = empreintes[ressemblance >= np.median(ressemblance)].mean(axis=0)
    return centre / np.linalg.norm(centre)


def seuil_entre_deux_groupes(valeurs: np.ndarray, defaut: float = SEUIL_PAR_DEFAUT) -> float:
    """Seuil qui sépare le mieux les valeurs en deux groupes (méthode d'Otsu), borné entre 0,25 et 0,6.

    Sans deuxième voix (le streamer parle seul tout le live), les valeurs ne forment qu'un groupe : le seuil
    serait alors absurde, et on garde le seuil par défaut.
    """
    valeurs = np.sort(np.asarray(valeurs, float))
    if len(valeurs) < 10:
        return defaut
    meilleur, seuil = -1.0, defaut
    for i in range(2, len(valeurs) - 2):
        a, b = valeurs[:i], valeurs[i:]
        ecart = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if ecart > meilleur:
            meilleur, seuil = ecart, (valeurs[i - 1] + valeurs[i]) / 2
    # Les deux groupes doivent être bien distincts, sinon il n'y a qu'une voix.
    bas, haut = valeurs[valeurs < seuil], valeurs[valeurs >= seuil]
    if len(bas) < 3 or haut.mean() - bas.mean() < 0.3:
        return defaut
    return float(min(0.6, max(0.25, seuil)))


def _cle(phrase: dict) -> str:
    return f"{phrase['debut']:.2f}"


def reconnaitre(video: Path, phrases: list[dict], suivi: Suivi = silencieux) -> list[dict]:
    """Les phrases, chacune avec un champ « voix » : "streamer", "autre" ou None (trop courte pour juger)."""
    nom = "voix"
    en_cache = lire_cache(video, nom) or {}
    a_calculer = [p for p in phrases if _cle(p) not in en_cache.get("ressemblances", {})
                  and p["fin"] - p["debut"] >= DUREE_MIN]
    empreintes = {}
    if a_calculer:
        from clippeur_twitch.paroles import lire_son

        duree = infos_video(video)["duree"]
        nb_morceaux = max(1, math.ceil(duree / DUREE_MORCEAU))
        for i in range(nb_morceaux):
            debut = i * DUREE_MORCEAU
            du_morceau = [p for p in a_calculer if debut <= p["debut"] < debut + DUREE_MORCEAU]
            if du_morceau:
                son = lire_son(video, debut, DUREE_MORCEAU + DUREE_MAX)
                for p in du_morceau:
                    a = int((p["debut"] - debut) * FREQUENCE_SON)
                    b = int((min(p["fin"], p["debut"] + DUREE_MAX) - debut) * FREQUENCE_SON)
                    e = empreinte(son[a:b])
                    if e is not None:
                        empreintes[_cle(p)] = e
            suivi("Reconnaissance des voix", (i + 1) / nb_morceaux * 100)

    # La voix principale est recalculée sur tout le live, anciennes empreintes comprises.
    toutes = {k: np.asarray(v, np.float32) for k, v in en_cache.get("empreintes", {}).items()} | empreintes
    etiquettes = {}
    seuil = SEUIL_PAR_DEFAUT
    if len(toutes) >= 5:
        cles = list(toutes)
        matrice = np.stack([toutes[k] for k in cles])
        ressemblances = matrice @ voix_principale(matrice)
        seuil = seuil_entre_deux_groupes(ressemblances)
        etiquettes = {k: (STREAMER if r >= seuil else AUTRE) for k, r in zip(cles, ressemblances)}
        ecrire_cache(video, nom, {"seuil": round(seuil, 3),
                                  "ressemblances": {k: round(float(r), 3) for k, r in zip(cles, ressemblances)},
                                  "empreintes": {k: [round(float(x), 4) for x in toutes[k]] for k in cles}})
    return [p | {"voix": etiquettes.get(_cle(p))} for p in phrases]


# --- Dialogue --------------------------------------------------------------------------------------

def repliques(phrases: list[dict], debut: float = 0.0, fin: float = math.inf) -> int:
    """Nombre de fois où la parole passe d'une voix à l'autre, sans long silence entre les deux."""
    nombre, precedente = 0, None
    for p in phrases:
        if p.get("voix") is None or not (debut <= p["debut"] < fin):
            continue
        if precedente and p["voix"] != precedente["voix"] and p["debut"] - precedente["fin"] <= ECART_REPLIQUE:
            nombre += 1
        precedente = p
    return nombre


def note_dialogue(phrases: list[dict], duree: int) -> np.ndarray:
    """Note de 0 à 1 par seconde : des répliques qui s'enchaînent, et les deux voix qui parlent vraiment.

    Une seule phrase d'un autre joueur au milieu d'un monologue ne fait pas un dialogue : la note demande
    plusieurs changements de voix ET du temps de parole des deux côtés.
    """
    changements = np.zeros(duree)
    streamer, autre = np.zeros(duree), np.zeros(duree)
    precedente = None
    for p in phrases:
        if p.get("voix") is None:
            continue
        a, b = int(p["debut"]), min(duree, max(int(p["debut"]) + 1, int(math.ceil(p["fin"]))))
        if 0 <= a < duree:
            (streamer if p["voix"] == STREAMER else autre)[a:b] += 1
            if precedente and p["voix"] != precedente["voix"] and p["debut"] - precedente["fin"] <= ECART_REPLIQUE:
                changements[a] += 1
        precedente = p
    noyau = np.ones(FENETRE_DIALOGUE)
    somme = lambda v: np.convolve(v, noyau, mode="same")  # noqa: E731
    note = (np.clip(somme(changements) / REPLIQUES_PLEINES, 0, 1)
            * np.clip(np.minimum(somme(np.minimum(streamer, 1)), somme(np.minimum(autre, 1))) / PAROLE_PLEINE, 0, 1))
    return np.sqrt(note)  # les deux facteurs se multiplient : la racine rend une échelle comparable aux autres
