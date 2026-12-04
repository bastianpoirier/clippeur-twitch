"""Repérage de la webcam du streamer dans l'image.

La webcam ne bouge pas pendant le live : on la cherche une seule fois, sur une vingtaine d'images
prises tout au long de la vidéo.

1. Un détecteur de visages (YuNet, fourni par OpenCV, 230 Ko) passe sur chaque image. Le visage du
   streamer est celui qui revient au même endroit dans le plus d'images ; ceux du jeu changent de place.
2. Autour de ce visage, on cherche le cadre de la webcam : les lignes droites qui restent identiques
   d'une image à l'autre alors que le jeu, lui, change.
3. Si aucun cadre net n'est trouvé (webcam détourée, sans bordure), on prend une zone 16:9 autour du visage.
"""

import os
import subprocess
from pathlib import Path

import numpy as np

from clippeur_twitch.video import Suivi, ecrire_cache, infos_video, lire_cache, silencieux

NB_IMAGES = 24
LARGEUR_ANALYSE = 1280  # un visage de webcam fait souvent moins de 5 % de la largeur : en dessous, il est raté
DEPOT_YUNET, FICHIER_YUNET = "opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx"
SCORE_VISAGE = 0.7
PART_MINIMALE = 0.25  # le visage doit être retrouvé au même endroit dans au moins un quart des images
SEUIL_BORD = 25.0  # force minimale d'une ligne (gradient de Sobel médian) pour être prise pour un bord


def images_echantillon(video: Path, nombre: int = NB_IMAGES, suivi: Suivi = silencieux) -> list[np.ndarray]:
    """Images réparties entre 5 % et 95 % de la vidéo, réduites à 1280 pixels de large."""
    import cv2

    duree = infos_video(video)["duree"]
    images = []
    for i in range(nombre):
        instant = duree * (0.05 + 0.9 * i / max(1, nombre - 1))
        resultat = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{instant:.2f}", "-i", str(video), "-frames:v", "1",
             "-vf", f"scale={LARGEUR_ANALYSE}:-2", "-f", "image2pipe", "-vcodec", "bmp", "-"],
            capture_output=True,
        )
        image = cv2.imdecode(np.frombuffer(resultat.stdout, np.uint8), cv2.IMREAD_COLOR) if resultat.stdout else None
        if image is not None:
            images.append(image)
        suivi("Lecture des images", (i + 1) / nombre * 100)
    return images


def _detecteur():
    """YuNet si son modèle peut être téléchargé, sinon le détecteur de Haar livré avec OpenCV (moins fiable)."""
    import cv2

    try:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from huggingface_hub import hf_hub_download

        yunet = cv2.FaceDetectorYN.create(hf_hub_download(DEPOT_YUNET, FICHIER_YUNET), "", (320, 320), SCORE_VISAGE)

        def detecter(image):
            yunet.setInputSize((image.shape[1], image.shape[0]))
            _, visages = yunet.detect(image)
            return [tuple(v[:4]) for v in visages] if visages is not None else []
    except Exception:
        haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        def detecter(image):
            return [tuple(v) for v in haar.detectMultiScale(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 1.1, 5)]
    return detecter


def visage_stable(visages_par_image: list[list[tuple]], largeur: int) -> tuple[tuple, float] | None:
    """Le visage qui revient au même endroit dans le plus d'images : (x, y, l, h) médian et part des images."""
    tous = [(i, *v) for i, visages in enumerate(visages_par_image) for v in visages]
    if not tous:
        return None
    meilleur = []
    for _, x, y, l, h in tous:
        proches = {}
        for j, x2, y2, l2, h2 in tous:
            distance = np.hypot((x + l / 2) - (x2 + l2 / 2), (y + h / 2) - (y2 + h2 / 2))
            if distance < 0.08 * largeur and 0.5 < l2 / max(l, 1) < 2:
                proches.setdefault(j, (x2, y2, l2, h2))  # un seul visage par image
        if len(proches) > len(meilleur):
            meilleur = list(proches.values())
    part = len(meilleur) / len(visages_par_image)
    if len(meilleur) < 3 or part < PART_MINIMALE:
        return None
    return tuple(float(v) for v in np.median(np.array(meilleur), axis=0)), part


def _bord(profil: np.ndarray, debut: float, fin: float, seuil: float) -> int | None:
    """Position de la ligne la plus marquée entre deux positions, ou None s'il n'y en a pas."""
    debut, fin = int(max(0, debut)), int(min(len(profil), fin))
    if fin <= debut:
        return None
    position = debut + int(np.argmax(profil[debut:fin]))
    return position if profil[position] >= seuil else None


def cadre_autour(images: list[np.ndarray], visage: tuple) -> tuple[int, int, int, int] | None:
    """Cadre (x, y, l, h) de la webcam autour du visage, trouvé grâce à ses bords fixes ; None sinon.

    Une webcam collée au bord de l'écran n'a pas de ligne de ce côté-là : on prend alors le bord de l'image.
    """
    import cv2

    gris = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in images]
    # Médiane, sur toutes les images, du contraste avec son sens (clair → sombre ou l'inverse) : une ligne
    # fixe garde le même sens partout, alors que les contours du jeu changent de sens et s'annulent.
    gx = np.abs(np.median([cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) for g in gris], axis=0))
    gy = np.abs(np.median([cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) for g in gris], axis=0))
    hauteur, largeur = gx.shape
    x, y, l, h = visage

    def horizontaux(haut: int, bas: int):
        profil = gx[max(0, haut):min(hauteur, bas)].mean(axis=0)
        seuil = max(SEUIL_BORD, 4 * float(np.median(profil)))
        gauche = _bord(profil, x - 3.5 * l, x - 0.05 * l, seuil)
        droite = _bord(profil, x + 1.05 * l, x + 4.5 * l, seuil)
        if gauche is None and x - 2.0 * l <= 0:
            gauche = 0
        if droite is None and x + 3.0 * l >= largeur:
            droite = largeur
        return gauche, droite

    def verticaux(gauche: int, droite: int):
        profil = gy[:, max(0, gauche):min(largeur, droite)].mean(axis=1)
        seuil = max(SEUIL_BORD, 4 * float(np.median(profil)))
        haut = _bord(profil, y - 2.5 * h, y - 0.05 * h, seuil)
        bas = _bord(profil, y + 1.05 * h, y + 5.0 * h, seuil)
        if haut is None and y - 1.5 * h <= 0:
            haut = 0
        if bas is None and y + 3.5 * h >= hauteur:
            bas = hauteur
        return haut, bas

    gauche, droite = horizontaux(int(y - 0.3 * h), int(y + 1.3 * h))
    if gauche is None or droite is None:
        return None
    haut, bas = verticaux(gauche, droite)
    if haut is None or bas is None:
        return None
    gauche2, droite2 = horizontaux(haut, bas)  # second passage, sur toute la hauteur trouvée : plus précis
    if gauche2 is not None and droite2 is not None:
        gauche, droite = gauche2, droite2

    lc, hc = droite - gauche, bas - haut
    if not (1.3 * l <= lc <= 8 * l and 0.7 <= lc / max(hc, 1) <= 2.4):
        return None
    return gauche, haut, lc, hc


def cadre_fixe(images: list[np.ndarray], visage: tuple) -> tuple[int, int, int, int] | None:
    """Cadre (x, y, l, h) du panneau de la webcam : la zone autour du visage qui ne change presque pas.

    Le décor derrière le streamer et l'habillage de sa caméra restent identiques pendant tout le live, alors
    que le jeu change sans arrêt. On part du visage et on élargit de chaque côté tant que la colonne (ou la
    ligne) suivante est en majorité fixe. Cela donne le panneau entier, là où la recherche de bords s'arrête
    parfois sur une bordure intérieure (un cadre lumineux autour du streamer, par exemple).
    """
    import cv2

    gris = np.stack([cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in images]).astype(np.float32)
    variation = gris.std(axis=0)
    hauteur, largeur = variation.shape
    # Fixe = varie bien moins que l'image en général, qui est surtout du jeu.
    fixe = variation < max(5.0, 0.45 * float(np.median(variation)))
    x, y, l, h = visage
    # Le streamer bouge autant que le jeu : il fait un trou dans la zone fixe. Ce trou est comblé quand il est
    # moins large que trois visages et demi (une silhouette), ce que le jeu, lui, n'est jamais.
    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(3.5 * l)), max(3, int(0.2 * h))))
    # L'image est d'abord entourée d'une marge « qui change » : sans elle, une bande de jeu coincée entre le
    # panneau et le bord de l'écran serait comblée elle aussi.
    ml, mh = noyau.shape[1], noyau.shape[0]
    entoure = cv2.copyMakeBorder(fixe.astype(np.uint8), mh, mh, ml, ml, cv2.BORDER_CONSTANT, value=0)
    comble = cv2.morphologyEx(entoure, cv2.MORPH_CLOSE, noyau)[mh:-mh, ml:-ml].astype(bool)
    gauche, droite = int(max(0, x)), int(min(largeur, x + l))
    haut, bas = int(max(0, y)), int(min(hauteur, y + h))
    trou = max(2, int(0.004 * largeur))  # une bordure animée de quelques pixels n'arrête pas l'élargissement

    def pousser(position: int, pas: int, limite: int, part) -> int:
        dernier, i = position, position + pas
        while (i >= limite if pas < 0 else i < limite) and abs(i - dernier) <= trou:
            if part(i) >= 0.55:
                dernier = i
            i += pas
        return dernier

    for _ in range(3):  # les bornes d'un sens changent ce que mesure l'autre : on répète jusqu'à stabilité
        avant = (gauche, droite, haut, bas)
        gauche = pousser(gauche, -1, max(0, int(x - 4 * l)), lambda i: comble[haut:bas, i].mean())
        droite = pousser(droite - 1, 1, min(largeur, int(x + 5 * l)), lambda i: comble[haut:bas, i].mean()) + 1
        haut = pousser(haut, -1, max(0, int(y - 3 * h)), lambda i: comble[i, gauche:droite].mean())
        bas = pousser(bas - 1, 1, min(hauteur, int(y + 6 * h)), lambda i: comble[i, gauche:droite].mean()) + 1
        if (gauche, droite, haut, bas) == avant:
            break
    lc, hc = droite - gauche, bas - haut
    if not (1.5 * l <= lc <= 8 * l and 0.7 <= lc / max(hc, 1) <= 2.6 and lc * hc <= 0.35 * largeur * hauteur):
        return None
    return gauche, haut, lc, hc


def rogner_bandeaux(images: list[np.ndarray], cadre: tuple, visage: tuple) -> tuple[int, int, int, int]:
    """Retire un bandeau collé en haut ou en bas du panneau (objectif d'abonnements, barre de dons...).

    Un tel bandeau est fixe lui aussi, donc pris avec le panneau, mais une ligne nette le sépare de l'image
    de la caméra sur toute la largeur. On coupe à cette ligne si elle est dans le quart haut ou bas du cadre.
    """
    import cv2

    x, y, l, h = cadre
    gris = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in images]
    gy = np.abs(np.median([cv2.Sobel(g[y:y + h, x:x + l], cv2.CV_32F, 0, 1, ksize=3) for g in gris], axis=0))
    marge = max(1, l // 20)
    profil = gy[:, marge:l - marge].mean(axis=1)
    seuil = max(SEUIL_BORD, 4 * float(np.median(profil)))
    quart, bord = h // 4, max(3, h // 40)  # les lignes du bord du cadre lui-même ne comptent pas
    haut, bas = 0, h
    zone = profil[h - quart:h - bord]
    if len(zone) and zone.max() >= seuil:
        bas = h - quart + int(np.argmax(zone))
    zone = profil[bord:quart]
    if len(zone) and zone.max() >= seuil:
        haut = bord + int(np.argmax(zone))
    # Le décor derrière le streamer a ses propres lignes fixes (étagère, bord d'un mur) : une coupe n'est
    # acceptée que loin du visage, avec la place d'une casquette au-dessus et des épaules en dessous.
    if y + haut > visage[1] - 0.8 * visage[3]:
        haut = 0
    if y + bas < visage[1] + 1.9 * visage[3]:
        bas = h
    return x, y + haut, l, bas - haut


def _contient(grand: tuple, petit: tuple, marge: int) -> bool:
    return (grand[0] <= petit[0] + marge and grand[1] <= petit[1] + marge
            and grand[0] + grand[2] >= petit[0] + petit[2] - marge
            and grand[1] + grand[3] >= petit[1] + petit[3] - marge)


def cadre_par_defaut(visage: tuple, largeur: int, hauteur: int) -> tuple[int, int, int, int]:
    """Zone 16:9 autour du visage, qui se retrouve un peu au-dessus du milieu."""
    x, y, l, h = visage
    lc = min(largeur, 3.2 * l)
    hc = min(hauteur, lc * 9 / 16)
    gauche = float(np.clip(x + l / 2 - lc / 2, 0, largeur - lc))
    haut = float(np.clip(y + h / 2 - 0.42 * hc, 0, hauteur - hc))
    return int(gauche), int(haut), int(lc), int(hc)


def detecter_webcam(video: Path, suivi: Suivi = silencieux, forcer: bool = False) -> dict | None:
    """Cadre de la webcam en pixels de la vidéo : {x, y, l, h, visage, methode, confiance}, ou None."""
    if not forcer:
        en_cache = lire_cache(video, "webcam")
        if en_cache is not None:
            return en_cache or None

    images = images_echantillon(video, suivi=suivi)
    if not images:
        return None
    detecter = _detecteur()
    visages = [detecter(image) for image in images]
    hauteur, largeur = images[0].shape[:2]
    trouve = visage_stable(visages, largeur)
    if trouve is None:
        ecrire_cache(video, "webcam", {})
        return None
    visage, confiance = trouve

    cadre = cadre_autour(images, visage)
    methode = "bords du cadre"
    panneau = cadre_fixe(images, visage)
    # Le panneau entier est préféré quand il englobe le cadre trouvé par ses bords (ou quand il n'y en a pas) :
    # une bordure intérieure donnerait un gros plan trop serré une fois agrandi.
    if panneau and (cadre is None or _contient(panneau, cadre, int(0.02 * largeur))):
        cadre, methode = rogner_bandeaux(images, panneau, visage), "zone fixe autour du visage"
    if cadre is None:
        cadre, methode = cadre_par_defaut(visage, largeur, hauteur), "zone autour du visage"

    echelle = infos_video(video)["largeur"] / largeur
    x, y, l, h = (int(round(v * echelle / 2)) * 2 for v in cadre)  # dimensions paires, exigées par l'encodeur
    resultat = {"x": x, "y": y, "l": l, "h": h, "methode": methode, "confiance": round(confiance, 2),
                "visage": {n: int(round(v * echelle)) for n, v in zip("xylh", visage)}}
    ecrire_cache(video, "webcam", resultat)
    return resultat


def lire_cadre_manuel(texte: str) -> dict:
    """« x,y,largeur,hauteur » donné à la main, quand la détection se trompe."""
    try:
        x, y, l, h = (int(v) for v in texte.replace(" ", "").split(","))
    except ValueError:
        raise ValueError("Cadre attendu sous la forme x,y,largeur,hauteur (en pixels), par exemple 0,720,480,360")
    return {"x": x, "y": y, "l": l, "h": h, "methode": "donné à la main", "confiance": 1.0, "visage": None}


def enregistrer_apercu(video: Path, cadre: dict, destination: Path) -> None:
    """Image du milieu de la vidéo avec le cadre de la webcam dessiné, pour vérifier d'un coup d'œil."""
    import cv2

    instant = infos_video(video)["duree"] / 2
    resultat = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{instant:.2f}", "-i", str(video), "-frames:v", "1",
         "-f", "image2pipe", "-vcodec", "bmp", "-"], capture_output=True, check=True)
    image = cv2.imdecode(np.frombuffer(resultat.stdout, np.uint8), cv2.IMREAD_COLOR)
    epaisseur = max(2, image.shape[1] // 400)
    cv2.rectangle(image, (cadre["x"], cadre["y"]), (cadre["x"] + cadre["l"], cadre["y"] + cadre["h"]),
                  (0, 255, 0), epaisseur)
    if cadre.get("visage"):
        v = cadre["visage"]
        cv2.rectangle(image, (v["x"], v["y"]), (v["x"] + v["l"], v["y"] + v["h"]), (0, 200, 255), epaisseur)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # imencode + écriture Python : cv2.imwrite ne gère pas les accents dans les chemins Windows.
    destination.write_bytes(cv2.imencode(".jpg", image)[1].tobytes())
