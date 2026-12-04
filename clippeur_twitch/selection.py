"""Choix des moments forts : une note par seconde, faite de sept signaux, puis les meilleurs pics.

    note = 0,35 × émotion + 0,20 × dialogue + 0,20 × chat + 0,10 × paroles
         + 0,05 × gameplay + 0,05 × sons + 0,05 × volume

- émotion  : quelqu'un s'énerve, est choqué ou rit aux éclats (visage, voix, mots ; emotions.py) ;
- dialogue : le streamer et une autre voix qui se répondent (voix.py) ;
- chat     : personnes qui écrivent, comparé aux dix minutes autour, et émotes de réaction ;
- paroles  : tournures de phrases du streamer (découverte, présentation, explication, réaction) ;
- gameplay : texte affiché par le jeu, mouvement de l'image, coupures et flashs ;
- sons     : rires et cris, et dans une moindre mesure explosions et coups de feu ;
- volume   : passages nettement plus forts que le reste du live.

Un signal absent (pas de chat, pas de webcam...) laisse sa part aux autres.
Quand plusieurs signaux montent en même temps, la note est augmentée : un moment confirmé par deux ou
trois sources vaut plus qu'un seul signal très fort.
"""

import numpy as np

from clippeur_twitch import phrases as tournures
from clippeur_twitch import emotions, voix
from clippeur_twitch.chat import Message, activite_par_seconde, emotes_frequentes
from clippeur_twitch.gameplay import LIBELLES as LIBELLES_JEU
from clippeur_twitch.video import format_horodatage

# --- Réglages : tout ce qui se règle sur un vrai live est ici ---------------------------------------
# Les meilleurs clips : quelqu'un s'énerve, est choqué ou rit aux éclats (émotion), de préférence pendant un
# échange entre le streamer et une autre personne (dialogue).
POIDS = {"emotion": 0.35, "dialogue": 0.20, "chat": 0.20, "paroles": 0.10, "gameplay": 0.05, "sons": 0.05,
         "volume": 0.05}
SIGNAUX_D_ACCORD = ("emotion", "chat", "dialogue", "paroles", "gameplay", "sons")  # le volume fait doublon
SEUIL_FORT = 0.45  # note à partir de laquelle un signal « monte »
BONUS_DEUX, BONUS_TROIS = 1.10, 1.25

DUREES = (20, 30, 45, 60, 75, 90, 120, 180)
DUREE_PAR_DEFAUT = 60  # durée minimale d'un clip : il peut s'allonger un peu pour finir sur une phrase entière

DECALAGE_CHAT = 5  # secondes : le chat réagit après l'action (délai du direct + temps d'écrire)
FENETRE_DEBIT = 8  # secondes sur lesquelles on compte les personnes qui écrivent
FENETRE_REFERENCE = 600  # le débit est comparé à sa moyenne sur dix minutes
LISSAGE_NOTE = 10
PLACE_DU_PIC = 0.65  # sans phrase d'accroche, le pic tombe aux deux tiers du clip
PORTEE_ACCROCHE = 0.8  # une phrase d'accroche peut précéder le pic de 80 % de la durée du clip au plus
POIDS_ACCROCHE = 0.6  # force minimale d'une expression pour servir de début
AVANT_DECOUVERTE = 12.0  # secondes gardées avant une phrase de découverte
NOTE_MINIMALE = 0.12
MARGE_DEBUT, MARGE_FIN = 4.0, 8.0  # secondes dont le début peut reculer et la fin avancer pour ne couper aucune phrase
POIDS_EXPLOSIONS = 0.6
ECART_ENTRE_CLIPS = 20  # secondes au moins entre deux clips : sinon, c'est la même scène coupée en deux
SEUIL_EMOTION = 0.45
# Accroche : les secondes les plus fortes du clip, montrées en ouverture.
AVANT_ACCROCHE, APRES_ACCROCHE = 1.0, 2.0  # secondes gardées avant et après le moment fort
DUREE_MIN_ACCROCHE, DUREE_MAX_ACCROCHE = 2.0, 4.0
DEBUT_MIN_ACCROCHE = 8  # un moment fort dans les 8 premières secondes est déjà une accroche  # note d'émotion à partir de laquelle elle donne son nom au clip


def _moyenne_glissante(valeurs: np.ndarray, fenetre: int) -> np.ndarray:
    """Moyenne centrée ; près des bords, seule la partie existante est comptée."""
    if len(valeurs) == 0:
        return valeurs
    cumul = np.concatenate([[0.0], np.cumsum(valeurs)])
    i = np.arange(len(valeurs))
    debut, fin = np.maximum(0, i - fenetre // 2), np.minimum(len(valeurs), i + (fenetre + 1) // 2)
    return (cumul[fin] - cumul[debut]) / np.maximum(1, fin - debut)


def _avancer(valeurs: np.ndarray, secondes: int) -> np.ndarray:
    """Décale la courbe vers le début de la vidéo."""
    return np.concatenate([valeurs[secondes:], np.zeros(min(secondes, len(valeurs)))])


def _sur_la_duree(valeurs, duree: int) -> np.ndarray:
    resultat = np.zeros(duree)
    valeurs = np.asarray(valeurs, float)[:duree]
    resultat[:len(valeurs)] = valeurs
    return resultat


# --- Les cinq signaux ------------------------------------------------------------------------------

def note_chat(activite: dict) -> tuple[np.ndarray, np.ndarray]:
    """Note du chat (0 à 1) et rapport « débit / débit habituel », seconde par seconde."""
    personnes = np.asarray(activite["personnes"], float)
    debit = _moyenne_glissante(personnes, FENETRE_DEBIT) * FENETRE_DEBIT
    reference = _moyenne_glissante(debit, FENETRE_REFERENCE)
    # « + 1 » : dans un petit chat, deux messages d'un coup ne sont pas un pic.
    rapport = debit / (reference + 1.0)
    note_debit = np.clip((rapport - 1.0) / 3.0, 0, 1)

    reactions = sum(np.asarray(v, float) for v in activite["reactions"].values())
    reactions = reactions + np.asarray(activite["reactions"]["clip"], float)  # « clip » compte double
    messages = np.asarray(activite["messages"], float)
    part = (_moyenne_glissante(reactions, FENETRE_DEBIT) * FENETRE_DEBIT
            / (_moyenne_glissante(messages, FENETRE_DEBIT) * FENETRE_DEBIT + 3.0))
    note_reactions = np.clip(part * 1.5, 0, 1)

    note = 0.7 * note_debit + 0.3 * note_reactions
    return _avancer(note, DECALAGE_CHAT), _avancer(rapport, DECALAGE_CHAT)


def note_volume(volume: list[float], duree: int) -> np.ndarray:
    """0 au volume médian de la vidéo, 1 à partir de son niveau le plus fort (95e centile)."""
    v = np.full(duree, -100.0)
    v[: min(duree, len(volume))] = volume[:duree]
    bas, haut = np.percentile(v, 50), np.percentile(v, 95)
    return np.clip((v - bas) / max(haut - bas, 1.0), 0, 1)


def note_sons(sons: dict, duree: int) -> np.ndarray:
    """Rires et cris du streamer ; les explosions et coups de feu du jeu comptent un peu moins."""
    note = np.maximum(_sur_la_duree(sons.get("rires", []), duree), _sur_la_duree(sons.get("cris", []), duree))
    return np.maximum(note, POIDS_EXPLOSIONS * _sur_la_duree(sons.get("explosions", []), duree))


def combiner(notes: dict) -> tuple[np.ndarray, np.ndarray]:
    """Note globale et nombre de signaux qui montent ensemble, seconde par seconde."""
    total = sum(POIDS[n] for n in notes)
    globale = sum(POIDS[n] / total * v for n, v in notes.items())
    forts = sum((_moyenne_glissante(notes[n], 8) >= SEUIL_FORT).astype(int) for n in SIGNAUX_D_ACCORD if n in notes)
    forts = forts if isinstance(forts, np.ndarray) else np.zeros(len(globale), int)
    bonus = np.where(forts >= 3, BONUS_TROIS, np.where(forts == 2, BONUS_DEUX, 1.0))
    return np.clip(globale * bonus, 0, 1), forts


# --- Construction d'un clip --------------------------------------------------------------------------

def caler_sur_un_creux(instant: int, volume: list[float] | None, avant: int, apres: int) -> int:
    """Seconde la plus calme autour d'un instant : la coupe tombe entre deux phrases plutôt qu'au milieu d'un mot."""
    if not volume:
        return instant
    debut, fin = max(0, instant - avant), min(len(volume), instant + apres + 1)
    if fin <= debut:
        return instant
    return debut + int(np.argmin(volume[debut:fin]))


def _caler_debut(debut: float, paroles: list[dict] | None, volume) -> float:
    """Recule le début jusqu'au commencement de la phrase en cours (jamais plus tard : on ne perd rien)."""
    if paroles:
        for p in paroles:
            if p["debut"] <= debut < p["fin"]:  # le début tombe au milieu d'une phrase
                return max(0.0, p["debut"] - 0.3) if debut - p["debut"] <= MARGE_DEBUT else debut
            if p["debut"] > debut:
                break
        return debut
    return float(caler_sur_un_creux(int(debut), volume, 3, 0))


def _caler_fin(fin: float, paroles: list[dict] | None, volume, duree: float) -> float:
    """Avance la fin jusqu'au bout de la phrase en cours (jamais plus tôt : la durée demandée est un minimum)."""
    if paroles:
        for p in paroles:
            if p["debut"] < fin <= p["fin"] + 0.4:
                return min(duree, p["fin"] + 0.4) if p["fin"] - fin <= MARGE_FIN else fin
            if p["debut"] >= fin:
                break
        return fin
    return float(min(duree, caler_sur_un_creux(int(fin) - 1, volume, 0, 3) + 1))


def _accroche(expressions: list[dict], pic: int, duree_clip: int) -> dict | None:
    """Première phrase de découverte, de présentation ou d'explication avant le pic : c'est là que le clip commence."""
    candidates = [e for e in expressions
                  if e["role"] == tournures.DEBUT and e["poids"] >= POIDS_ACCROCHE
                  and pic - PORTEE_ACCROCHE * duree_clip <= e["temps"] <= pic + 3]
    return min(candidates, key=lambda e: e["temps"]) if candidates else None


def _type_du_clip(notes: dict, pic: int, dans_le_clip: list[dict], evenements: list[dict], activite: dict | None,
                  debut: int, fin: int, accroche: dict | None, emotion: dict | None = None) -> str:
    """Étiquette du clip : son émotion si elle est nette, sinon le signal qui pèse le plus autour du pic."""
    if emotion is not None:
        nom, force, _ = emotions.emotion_dominante(emotion, debut, fin)
        if force >= SEUIL_EMOTION:
            return emotions.LIBELLES[nom]
    if accroche:
        return tournures.FAMILLES[accroche["famille"]]["libelle"]
    autour = slice(max(0, pic - 8), pic + 9)
    poids = {n: POIDS[n] * float(v[autour].max()) for n, v in notes.items()}
    dominant = max(poids, key=poids.get)
    if dominant == "paroles" and dans_le_clip:
        sommes = {}
        for e in dans_le_clip:
            sommes[e["famille"]] = sommes.get(e["famille"], 0) + e["poids"]
        return tournures.FAMILLES[max(sommes, key=sommes.get)]["libelle"]
    if dominant == "gameplay":
        proches = [e for e in evenements if pic - 12 <= e["temps"] <= pic + 12]
        if proches:
            plus_fort = max(proches, key=lambda e: e["poids"])
            return LIBELLES_JEU.get(plus_fort["type"], "action")
        return "action"
    if dominant == "chat" and activite:
        reactions = {n: sum(v[debut:fin + DECALAGE_CHAT]) for n, v in activite["reactions"].items()}
        nom = max(reactions, key=reactions.get)
        if reactions[nom] >= 3:
            return {"rire": "moment drôle", "hype": "exploit", "choc": "choc", "clip": "clippé par le chat",
                    "echo": "repris par le chat"}[nom]
        return "pic du chat"
    return {"sons": "rires ou cris", "volume": "moment bruyant", "paroles": "discussion animée",
            "dialogue": "dialogue"}.get(dominant, "moment fort")


def _raison(notes: dict, rapport, debut: int, fin: int, pic: int, emotes: list, dans_le_clip: list[dict],
            evenements: list[dict], forts: int, repliques: int = 0, emotion: dict | None = None) -> str:
    morceaux = []
    if emotion is not None:
        nom, force, indices = emotions.emotion_dominante(emotion, debut, fin)
        if force >= SEUIL_EMOTION:
            morceaux.append(emotions.LIBELLES[nom] + (f" ({', '.join(indices)})" if indices else ""))
    marquantes = sorted((e for e in dans_le_clip if e["poids"] >= 0.5), key=lambda e: -e["poids"])[:2]
    if marquantes:
        morceaux.append("paroles : " + ", ".join(f"« {e['expression']} »" for e in marquantes))
    if rapport is not None and rapport[debut:fin].max() >= 1.5:
        texte = f"chat ×{rapport[debut:fin].max():.1f}".replace(".", ",")
        if emotes:
            texte += " (" + ", ".join(mot for mot, _ in emotes) + ")"
        morceaux.append(texte)
    ecrits = [e for e in evenements if debut <= e["temps"] < fin and e.get("texte")]
    if ecrits:
        morceaux.append("à l'écran : " + ", ".join(f"« {e['texte'][:30]} »" for e in ecrits[:2]))
    else:
        visuels = sorted({e["type"] for e in evenements if debut <= e["temps"] < fin})
        if visuels and "gameplay" in notes and notes["gameplay"][debut:fin].max() >= 0.4:
            morceaux.append("image : " + ", ".join(visuels[:2]))
        elif "gameplay" in notes and notes["gameplay"][max(debut, pic - 8):pic + 8].mean() >= 0.45:
            morceaux.append("beaucoup de mouvement")
    if "dialogue" in notes and notes["dialogue"][debut:fin].max() >= 0.4:
        morceaux.insert(1 if morceaux and emotion is not None else 0,
                        f"dialogue ({repliques} répliques)" if repliques else "dialogue")
    if "sons" in notes and notes["sons"][debut:fin].max() >= 0.3:
        morceaux.append("rires ou cris")
    if "volume" in notes and notes["volume"][max(debut, pic - 5):pic + 5].mean() >= 0.6:
        morceaux.append("son fort")
    texte = ", ".join(morceaux) or "moment plus animé que le reste"
    return texte + (f" [{forts} signaux d'accord]" if forts >= 2 else "")


def moment_fort(notes: dict, globale: np.ndarray, debut: float, fin: float,
                paroles: list[dict] | None = None) -> dict | None:
    """Les deux ou trois secondes les plus fortes du clip, montrées en ouverture avant de revenir au début.

    C'est l'accroche : le spectateur voit tout de suite le cri, le fou rire ou la réplique, et reste pour savoir
    comment on en est arrivé là. L'émotion décide en priorité ; à défaut, la note globale. Le passage est calé
    sur les mots prononcés, pour ne couper personne au milieu d'un mot. None si le moment fort tombe déjà dans
    les premières secondes du clip : l'ouverture serait alors une répétition inutile.
    """
    courbe = notes.get("emotion")
    if courbe is None or courbe[int(debut):int(fin)].max(initial=0) < 0.3:
        courbe = globale
    lisse = _moyenne_glissante(np.asarray(courbe, float), 3)
    a, b = int(debut), int(fin - 1)
    if b <= a or lisse[a:b].max() <= 0:
        return None
    pic = a + int(np.argmax(lisse[a:b]))
    if pic < debut + DEBUT_MIN_ACCROCHE:
        return None
    ouverture, fermeture = pic - AVANT_ACCROCHE, pic + APRES_ACCROCHE
    mots = [m for p in (paroles or []) for m in p.get("mots") or [] if fin > m["debut"] and m["fin"] > debut]
    for m in mots:
        if m["debut"] < ouverture < m["fin"]:  # un mot coupé au début : on le prend en entier
            ouverture = m["debut"]
        if m["debut"] < fermeture < m["fin"]:  # un mot coupé à la fin : on le finit
            fermeture = m["fin"]
    ouverture = max(debut, ouverture)
    fermeture = min(fin, max(fermeture, ouverture + DUREE_MIN_ACCROCHE), ouverture + DUREE_MAX_ACCROCHE)
    return {"debut": round(ouverture, 2), "fin": round(fermeture, 2)}


def _court(texte: str, longueur: int = 90) -> str:
    texte = " ".join(texte.split())
    return texte if len(texte) <= longueur else texte[:longueur - 1].rsplit(" ", 1)[0] + "…"


# --- Analyse complète ----------------------------------------------------------------------------------

def analyser(duree_video: float, activite: dict | None = None, volume: list[float] | None = None,
             sons: dict | None = None, messages: list[Message] | None = None, paroles: list[dict] | None = None,
             gameplay: tuple | None = None, nombre: int = 10, duree_clip: int = DUREE_PAR_DEFAUT,
             dialogue=None, emotion: dict | None = None) -> dict:
    """Notes seconde par seconde et clips proposés.

    `paroles` : phrases de paroles.transcrire_live ; `gameplay` : (note, événements) de gameplay.note_gameplay.
    Renvoie {"clips", "notes", "globale", "accord", "expressions", "evenements"}.
    """
    duree = int(duree_video)
    duree_clip = min(duree_clip, duree)
    notes, rapport, expressions, evenements = {}, None, [], []
    if activite:
        notes["chat"], rapport = note_chat(activite)
    if paroles is not None:
        expressions = tournures.reperer(paroles)
        notes["paroles"] = tournures.note_phrases(expressions, paroles, duree)
    if dialogue is not None:
        notes["dialogue"] = _sur_la_duree(dialogue, duree)
    if emotion is not None:
        notes["emotion"] = _sur_la_duree(emotion["note"], duree)
    if gameplay is not None:
        notes["gameplay"], evenements = _sur_la_duree(gameplay[0], duree), gameplay[1]
    if sons:
        notes["sons"] = note_sons(sons, duree)
    if volume:
        notes["volume"] = note_volume(volume, duree)
    if not notes:
        raise ValueError("Rien à analyser : ni chat, ni son, ni image.")
    globale, accord = combiner(notes)
    lisse = _moyenne_glissante(globale, LISSAGE_NOTE)

    # On retient trois fois plus de candidats que demandé, puis on garde les mieux notés : la note d'un clip
    # (son pic et sa moyenne) ne suit pas exactement la hauteur du pic, et demander 3 ou 10 clips doit donner
    # le même trio de tête.
    clips, pris = [], np.zeros(duree + 1, bool)
    for pic in np.argsort(-lisse):
        pic = int(pic)
        if len(clips) >= 3 * nombre or lisse[pic] < NOTE_MINIMALE:
            break
        if pris[pic]:
            continue
        accroche = _accroche(expressions, pic, duree_clip)
        if accroche:
            # Une présentation ou une explication ouvre le clip. Une découverte (« c'est quoi ça ? ») réagit à
            # quelque chose : on garde les secondes qui la précèdent, pour voir ce qui l'a provoquée.
            recul = AVANT_DECOUVERTE if accroche["famille"] == "decouverte" else 0.0
            debut = max(0.0, accroche["debut_phrase"] - 0.3 - recul)
            if recul:
                debut = _caler_debut(debut, paroles, volume)
        else:
            debut = float(np.clip(pic - PLACE_DU_PIC * duree_clip, 0, duree - duree_clip))
            debut = _caler_debut(debut, paroles, volume)
        fin = _caler_fin(min(duree_video, debut + duree_clip), paroles, volume, duree_video)
        if fin - debut < duree_clip:  # fin de la vidéo atteinte : on reprend le temps manquant au début
            debut = _caler_debut(max(0.0, fin - duree_clip), paroles, volume)
        d, f = int(debut), min(duree, int(np.ceil(fin)))
        if pris[max(0, d - ECART_ENTRE_CLIPS):f + ECART_ENTRE_CLIPS].any():
            continue
        pris[d:f] = True

        # Les expressions faibles (un simple « ! ») comptent dans la note, mais ne décrivent pas le clip.
        dans_le_clip = [e for e in expressions if debut <= e["temps"] < fin and e["poids"] >= 0.5]
        # Le chat réagit après l'action : ses mots sont cherchés à partir du pic, jusqu'un peu après le clip.
        emotes = emotes_frequentes(messages, pic, f + DECALAGE_CHAT) if messages else []
        forts = int(accord[max(0, pic - 5):pic + 6].max())
        type_ = _type_du_clip(notes, pic, dans_le_clip, evenements, activite, d, f, accroche, emotion)
        phrase_forte = accroche or (max(dans_le_clip, key=lambda e: e["poids"]) if dans_le_clip else None)
        clips.append({
            "debut": round(debut, 2), "fin": round(fin, 2), "pic": float(pic),
            "note": round(0.5 * float(lisse[pic]) + 0.5 * float(globale[d:f].mean()), 3),
            "type": type_,
            "titre": f"{type_} {format_horodatage(pic).replace(':', 'h', 1).replace(':', 'm')}s",
            "accroche": _court(phrase_forte["phrase"]) if phrase_forte else "",
            "raison": _raison(notes, rapport, d, f, pic, emotes, dans_le_clip, evenements, forts,
                             voix.repliques(paroles, debut, fin) if paroles else 0, emotion),
            "accroche_visuelle": moment_fort(notes, globale, debut, fin, paroles),
            "detail": {n: round(float(v[d:f].max()), 2) for n, v in notes.items()},
            "expressions": [{"temps": e["temps"], "famille": e["famille"], "expression": e["expression"]}
                            for e in dans_le_clip],
        })
    clips.sort(key=lambda c: -c["note"])
    clips = clips[:nombre]
    for numero, clip in enumerate(clips, 1):
        clip["numero"] = numero
    return {"clips": clips, "notes": notes, "globale": globale, "accord": accord,
            "expressions": expressions, "evenements": evenements, "emotion": emotion}


def proposer_clips(duree_video: float, activite: dict | None = None, volume: list[float] | None = None,
                   sons: dict | None = None, messages: list[Message] | None = None,
                   nombre: int = 10, duree_clip: int = DUREE_PAR_DEFAUT, paroles: list[dict] | None = None,
                   gameplay: tuple | None = None, dialogue=None, emotion: dict | None = None) -> list[dict]:
    """Les meilleurs clips, sans chevauchement, rangés du mieux noté au moins bien noté."""
    return analyser(duree_video, activite, volume, sons, messages, paroles, gameplay, nombre, duree_clip,
                    dialogue, emotion)["clips"]


def analyser_chat(messages: list[Message], duree_video: float) -> dict:
    return activite_par_seconde(messages, int(duree_video))
