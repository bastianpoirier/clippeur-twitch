"""Coupes dans un clip : les blancs et les redescentes sont retirés, le clip garde son rythme.

Un passage est gardé quand quelqu'un parle, ou quand le son est fort sans parole (un rire, un cri, une
fusillade : Whisper ne les écrit pas, mais ce ne sont pas des temps morts). Tout le reste, dès que cela dure,
est coupé, en laissant une courte respiration de chaque côté pour que les phrases ne se collent pas.

Le clip est ensuite prolongé d'autant, jusqu'à une fin de phrase : il garde sa durée, sans ses longueurs.
"""

from pathlib import Path

import numpy as np

BLANC_MIN = 0.45  # secondes sans parole ni son fort à partir desquelles on coupe
RESPIRATION_APRES = 0.1  # gardé après le dernier mot
RESPIRATION_AVANT = 0.15  # gardé avant le mot suivant
PLAN_MIN = 0.6  # un passage gardé plus court que cela est avalé par la coupe (image qui saute)
DUREE_MAX_MOT = 1.2  # Whisper étire parfois un mot sur un silence
PAS = 0.05  # secondes, finesse de la mesure du son
SON_FORT = 1.0  # part du niveau des paroles au-dessus de laquelle un son sans parole est gardé
PROLONGATION_MAX = 45.0  # secondes de live ajoutées au plus pour compenser les coupes
FIN_DE_PHRASE = 0.45  # silence qui marque une fin de phrase, pour arrêter le clip proprement


def niveaux(son, frequence: int) -> np.ndarray:
    """Volume du son par tranches de PAS secondes."""
    taille = int(frequence * PAS)
    n = len(son) // taille
    if n == 0:
        return np.zeros(0)
    return np.sqrt((np.asarray(son[:n * taille], np.float64).reshape(n, taille) ** 2).mean(axis=1))


def passages_vivants(mots: list[dict], duree: float, volume: np.ndarray | None = None) -> np.ndarray:
    """Pour chaque tranche de PAS secondes : quelqu'un parle, ou le son est fort."""
    n = int(round(duree / PAS))
    vivant = np.zeros(n, bool)
    for mot in mots:
        fin = min(mot["fin"], mot["debut"] + DUREE_MAX_MOT)
        vivant[max(0, int(mot["debut"] / PAS)):max(0, int(np.ceil(fin / PAS)))] = True
    if volume is not None and len(volume) and vivant.any():
        volume = np.pad(volume[:n], (0, max(0, n - len(volume))))
        reference = float(np.median(volume[vivant]))  # niveau habituel des paroles de ce clip
        if reference > 0:
            # Lissé sur un quart de seconde : un claquement isolé ne compte pas comme un moment vivant.
            lisse = np.convolve(volume, np.ones(5) / 5, mode="same")
            vivant |= lisse >= SON_FORT * reference
    return vivant


def plans_gardes(mots: list[dict], duree: float, volume: np.ndarray | None = None) -> list[tuple[float, float]]:
    """Passages gardés d'un clip, en secondes depuis son début : [(debut, fin), ...].

    Sans parole du tout, rien n'est coupé : on ne sait pas juger un clip muet.
    """
    if not mots:
        return [(0.0, duree)]
    vivant = passages_vivants(mots, duree, volume)
    plans, debut_plan, i, n = [], 0.0, 0, len(vivant)
    while i < n:
        if vivant[i]:
            i += 1
            continue
        j = i
        while j < n and not vivant[j]:
            j += 1
        a, b = i * PAS, j * PAS  # un blanc de a à b
        # Au tout début et à la toute fin, pas de respiration à garder : le clip démarre et finit sur la parole.
        coupe_de = a + RESPIRATION_APRES if i > 0 else 0.0
        coupe_a = b - RESPIRATION_AVANT if j < n else duree
        if b - a >= BLANC_MIN and coupe_a - coupe_de >= 0.2:
            if coupe_de > debut_plan:
                plans.append((debut_plan, coupe_de))
            debut_plan = coupe_a
        i = j
    if duree > debut_plan:
        plans.append((debut_plan, duree))
    # Un plan trop court entre deux coupes fait sauter l'image : il part avec les blancs qui l'entourent.
    plans = [p for p in plans if p[1] - p[0] >= PLAN_MIN] or plans
    return [(round(a, 2), round(b, 2)) for a, b in plans]


def duree_gardee(plans: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in plans)


def raccourcir(plans: list[tuple[float, float]], mots: list[dict], duree_voulue: float,
               duree_min: float) -> list[tuple[float, float]]:
    """Arrête les plans à la première fin de phrase une fois la durée voulue atteinte."""
    total, gardes = 0.0, []
    for a, b in plans:
        if total + (b - a) < duree_voulue:
            gardes.append((a, b))
            total += b - a
            continue
        # Dans ce plan : la première fin de phrase après la durée voulue, sinon la fin du plan (c'est un blanc).
        fin = b
        dedans = [m for m in mots if a <= m["debut"] < b]
        for mot, suivant in zip(dedans, dedans[1:]):
            fin_mot = min(mot["fin"], mot["debut"] + DUREE_MAX_MOT)
            if (total + fin_mot - a >= duree_voulue
                    and (suivant["debut"] - fin_mot >= FIN_DE_PHRASE or mot["texte"].strip()[-1:] in ".?!…")):
                fin = min(b, fin_mot + RESPIRATION_APRES)
                break
        gardes.append((a, round(fin, 2)))
        break
    return gardes if duree_gardee(gardes) >= duree_min else plans


def preparer(video: Path, clip: dict, limite: float, transcrire, lire_son=None,
             frequence: int = 16000) -> dict:
    """Plans gardés d'un clip, prolongé pour retrouver sa durée d'origine.

    `limite` : instant du live à ne pas dépasser (fin de la vidéo, début d'un autre clip).
    `transcrire(debut, fin)` : mots du passage, instants comptés depuis `debut`.
    Renvoie {fin, plans (instants du live), mots (instants depuis le début du clip), retire}.
    """
    debut, duree_voulue = clip["debut"], clip["fin"] - clip["debut"]
    fin_max = max(clip["fin"], min(clip["fin"] + PROLONGATION_MAX, limite))
    mots = transcrire(debut, fin_max)
    volume = niveaux(lire_son(video, debut, fin_max - debut), frequence) if lire_son else None
    # Les coupes sont d'abord cherchées dans le clip tel qu'il a été choisi...
    dans_le_clip = [m for m in mots if m["debut"] < duree_voulue]
    plans = plans_gardes(dans_le_clip, duree_voulue, None if volume is None else volume[:int(duree_voulue / PAS)])
    fin = clip["fin"]
    if duree_gardee(plans) < duree_voulue - 1.0 and fin_max > clip["fin"]:
        # ... puis, s'il a raccourci, dans le clip prolongé, arrêté à une fin de phrase.
        tous = plans_gardes(mots, fin_max - debut, volume)
        plans = raccourcir(tous, mots, duree_voulue, duree_gardee(plans))
        fin = debut + plans[-1][1]
    mots = [m for m in mots if m["debut"] < fin - debut]
    return {"fin": round(fin, 2), "mots": mots, "retire": round((fin - debut) - duree_gardee(plans), 1),
            "plans": [(round(debut + a, 2), round(debut + b, 2)) for a, b in plans]}


def mots_montes(mots: list[dict], plans: list[tuple[float, float]]) -> list[dict]:
    """Mots replacés sur le montage : `plans` sont joués bout à bout, dans l'ordre donné.

    `mots` et `plans` comptent depuis le même instant. Le premier mot de chaque plan porte « coupure » :
    aucun sous-titre ne déborde sur un changement de plan.
    """
    montes, depart = [], 0.0
    for rang, (a, b) in enumerate(plans):
        premier = True
        for mot in mots:
            fin_mot = min(mot["fin"], mot["debut"] + DUREE_MAX_MOT)
            if not a <= (mot["debut"] + fin_mot) / 2 < b:
                continue
            place = mot | {"debut": round(depart + max(mot["debut"], a) - a, 2),
                           "fin": round(depart + min(fin_mot, b) - a, 2)}
            if premier and rang > 0:
                place["coupure"] = True
            premier = False
            montes.append(place)
        depart += b - a
    return montes


# --- Accroche d'ouverture -------------------------------------------------------------------------------

ACCROCHE_MIN, ACCROCHE_MAX = 1.5, 5.0  # secondes
MARGE_AVANT_ACCROCHE, MARGE_APRES_ACCROCHE = 0.12, 0.3


def morceaux_de_phrase(mots: list[dict]) -> list[list[dict]]:
    """Mots regroupés en morceaux de phrase : coupés aux silences et à la ponctuation forte.

    Les mots répétés au même instant (Whisper qui boucle sur un rire) ne comptent qu'une fois.
    """
    morceaux, vus = [], set()
    for mot in sorted(mots, key=lambda m: m["debut"]):
        cle = (round(mot["debut"], 1), mot["texte"].strip().lower())
        if cle in vus:
            continue
        vus.add(cle)
        precedent = morceaux[-1][-1] if morceaux else None
        if (precedent is None or mot["debut"] - min(precedent["fin"], precedent["debut"] + DUREE_MAX_MOT) >= FIN_DE_PHRASE
                or precedent["texte"].strip()[-1:] in ".?!…"):
            morceaux.append([])
        morceaux[-1].append(mot)
    return morceaux


def caler_accroche(accroche: dict, mots: list[dict], pic: float | None = None) -> dict:
    """Accroche recalée sur des morceaux de phrase entiers : elle ne démarre ni ne finit au milieu d'une phrase.

    `mots` : instants du live. `pic` : le moment le plus fort (par défaut, une seconde après le début de l'accroche).
    Sans parole autour du pic (un fou rire, une explosion), l'accroche est laissée telle quelle.
    """
    pic = accroche["debut"] + 1.0 if pic is None else pic
    morceaux = [m for m in morceaux_de_phrase(mots) if m]
    if not morceaux:
        return accroche

    def bornes(i: int, j: int) -> tuple[float, float]:
        return morceaux[i][0]["debut"], min(morceaux[j][-1]["fin"], morceaux[j][-1]["debut"] + DUREE_MAX_MOT)

    # Le morceau qui contient le pic, sinon le plus proche, à moins de deux secondes.
    distance = [max(bornes(k, k)[0] - pic, pic - bornes(k, k)[1], 0) for k in range(len(morceaux))]
    i = j = int(np.argmin(distance))
    if distance[i] > 2.0:
        return accroche
    # Agrandi d'un morceau à la fois, d'abord vers la suite (la réaction), tant que c'est trop court.
    while bornes(i, j)[1] - bornes(i, j)[0] < ACCROCHE_MIN:
        if j + 1 < len(morceaux) and bornes(i, j + 1)[1] - bornes(i, j + 1)[0] <= ACCROCHE_MAX:
            j += 1
        elif i > 0 and bornes(i - 1, j)[1] - bornes(i - 1, j)[0] <= ACCROCHE_MAX:
            i -= 1
        else:
            break
    debut, fin = bornes(i, j)
    if fin - debut > ACCROCHE_MAX:
        # Une seule longue phrase : on garde ses mots autour du pic, en coupant à la plus grande pause.
        dedans = [m for k in range(i, j + 1) for m in morceaux[k]]
        debut = max(debut, min((m["debut"] for m in dedans if m["debut"] >= pic - 1.5), default=debut))
        fins = [min(m["fin"], m["debut"] + DUREE_MAX_MOT) for m in dedans if debut < m["fin"] <= debut + ACCROCHE_MAX]
        fin = max(fins, default=debut + ACCROCHE_MAX)
    # Un peu d'air de chaque côté, sans mordre sur le mot d'avant ni sur celui d'après.
    avant = [min(m["fin"], m["debut"] + DUREE_MAX_MOT) for m in mots if m["debut"] < debut - 0.01]
    apres = [m["debut"] for m in mots if m["debut"] > fin - 0.01]
    # (Whisper fait souvent finir un mot à l'instant exact où le suivant commence : le premier et le dernier
    # mot de l'accroche restent entiers quoi qu'il arrive.)
    debut = min(debut, max(debut - MARGE_AVANT_ACCROCHE, max(avant, default=-1.0) + 0.02))
    fin = max(fin, min(fin + MARGE_APRES_ACCROCHE, min(apres, default=fin + 1.0) - 0.02))
    return {"debut": round(debut, 2), "fin": round(fin, 2)}


RECUL_MAX = 4.0  # secondes qu'on accepte de reculer pour prendre une phrase depuis son début


def caler_debut(debut: float, mots: list[dict]) -> float:
    """Début du clip déplacé au début d'une phrase, s'il tombait au milieu d'une réplique.

    `mots` : instants du live. On recule jusqu'au début de la phrase si elle a commencé il y a peu ; sinon on
    avance jusqu'à la phrase suivante, pour ne pas ouvrir sur une fin de phrase incompréhensible.
    """
    morceaux = [m for m in morceaux_de_phrase(mots) if m]
    for k, morceau in enumerate(morceaux):
        a = morceau[0]["debut"]
        b = min(morceau[-1]["fin"], morceau[-1]["debut"] + DUREE_MAX_MOT)
        if not (a < debut - 0.05 and b > debut + 0.05):
            continue
        if debut - a <= RECUL_MAX:
            nouveau = a
            precedent = morceaux[k - 1][-1] if k > 0 else None
        elif k + 1 < len(morceaux):
            nouveau = morceaux[k + 1][0]["debut"]
            precedent = morceau[-1]
        else:
            return debut
        fin_precedent = min(precedent["fin"], precedent["debut"] + DUREE_MAX_MOT) if precedent else -1.0
        return round(min(nouveau, max(nouveau - MARGE_AVANT_ACCROCHE, fin_precedent + 0.02)), 2)
    return debut
