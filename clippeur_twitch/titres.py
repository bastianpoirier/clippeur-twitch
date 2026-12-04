"""Tri final et titre d'accroche des clips, par un modèle de langage qui tourne sur le PC.

Les cinq signaux repèrent les moments où « il se passe quelque chose », mais ne savent pas si le passage est
drôle, compréhensible hors contexte, ou sans intérêt. Cette étape le demande à un modèle de langage, qui lit
pour chaque candidat ce que dit le streamer et ce qu'écrit le chat, puis rend :

- une note d'intérêt de 0 à 10 (les passages sans intérêt sont écartés) ;
- le titre affiché au début du clip : « Vlad_CKA se fait recadrer par son chef » : qui, et ce qu'il fait.

Tout est gratuit et local : le modèle (Qwen 2.5, 7 milliards de paramètres, 4,7 Go) est téléchargé une fois,
comme Whisper, puis tourne sur le processeur avec llama.cpp. Compter une demi-minute par candidat.
Sans lui (`--sans-ia`), les clips gardent leur classement par signaux et reçoivent un titre simple, fait du
nom du streamer et de sa phrase marquante.
"""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from clippeur_twitch.chat import Message
from clippeur_twitch.video import Suivi, ecrire_cache, format_horodatage, lire_cache, silencieux

DEPOT_MODELE, FICHIER_MODELE = "bartowski/Qwen2.5-7B-Instruct-GGUF", "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
CONTEXTE = 6144  # jetons : consignes, paroles d'un clip de trois minutes et messages du chat y tiennent
INTERET_MINIMUM = 5  # sur 10 : en dessous, le clip est écarté même s'il en reste moins que demandé
LONGUEUR_TITRE = 60
MESSAGES_DE_CHAT = 15  # messages du chat montrés par candidat
MOTS_MAXIMUM = 900  # d'un passage ; au-delà (clip très long et très bavard), on garde le début et la fin

CRITERES = {
    "dialogue": "le streamer a un vrai échange avec une autre personne : des répliques qui se répondent",
    "evenement": "il se passe un événement précis (pas seulement une discussion qui continue)",
    "colere": "quelqu'un s'énerve : dispute, engueulade, le ton monte",
    "choc": "quelqu'un est choqué ou très surpris",
    "rire": "quelqu'un rit aux éclats ou explose de joie",
    "autonome": "on comprend la scène sans avoir vu le reste du live",
    "chute": "le passage a une chute ou une réplique marquante",
    "chat": "le chat réagit fortement (rires, phrase reprise par plusieurs personnes)",
}

# Les émotions (colère, choc, rire) comptent triple et le dialogue double : ce sont les scènes qui fonctionnent
# le mieux en clip.
POIDS_CRITERES = {"dialogue": 2, "colere": 3, "choc": 3, "rire": 3}
EMOTIONS_REPEREES = ("dispute", "choc", "fou rire")

CONSIGNES = """Tu sélectionnes des extraits de lives Twitch pour en faire des clips TikTok, et tu écris le titre \
affiché au début du clip.

On te donne un passage d'un live : ce que dit le streamer (transcription automatique, avec des fautes : devine le \
sens), ce que le chat a écrit pendant et juste après, et les signaux qui l'ont fait repérer. Quand c'est connu, \
chaque réplique dit qui parle : « Streamer » ou « Autre voix ». Tu ne vois pas l'image.

Réponds uniquement par un objet JSON, avec ces champs dans cet ordre :
- "resume" : une phrase qui dit ce qui se passe réellement dans le passage.
""" + "".join(f'- "{nom}" : "oui" ou "non" : {question} ?\n' for nom, question in CRITERES.items()) + f"""\
- "titre" : le titre du clip.

Pour les questions, sois sévère : réponds "oui" seulement si c'est net. La plupart des passages d'un live sont \
des conversations ordinaires, où presque tout est "non".

Le titre, en français, {LONGUEUR_TITRE} caractères au plus :
- il commence par le nom du streamer donné en tête du passage, suivi d'un verbe au présent ; si le \
streamer est « inconnu », il commence par « Le streamer » ;
- il dit concrètement ce qui se passe dans CE passage, pas le thème général du live ;
- il donne envie sans mentir : rien qui ne soit pas dans le passage ;
- pas d'émoji, pas de guillemets, pas de hashtag, pas de point final ;
- s'il y a une « Émotion repérée » (dispute, choc, fou rire) et que les paroles la confirment, le titre la \
nomme ; si les paroles la contredisent, fie-toi aux paroles et réponds "non" à la question de cette émotion.
Bons titres (NOM est le nom du streamer) : « NOM se fait recadrer par son chef », « NOM découvre qu'on lui \
a volé sa voiture », « NOM explose de rire devant le suspect ». Mauvais titres : « NOM joue à GTA » (trop \
vague), « Moment incroyable » (ne dit rien). N'écris jamais NOM : remplace-le par le vrai nom."""

CONSIGNES_CLASSEMENT = """Voici des passages d'un live Twitch, résumés en une ligne chacun. On veut en faire des \
clips TikTok. Classe-les du plus intéressant au moins intéressant pour quelqu'un qui ne connaît pas le streamer : \
d'abord les moments d'émotion : quelqu'un s'énerve (dispute, engueulade), est choqué, ou rit aux éclats, \
surtout pendant un échange entre le streamer et quelqu'un d'autre. Ensuite les autres dialogues, en dernier \
les passages calmes où il ne se passe rien. Réponds uniquement par les numéros, dans l'ordre, séparés par des virgules."""


def contexte_du_live(fichier_chat: Path | None, streamer: str | None = None) -> dict:
    """Nom du streamer, titre du live et jeu, lus dans le fichier de chat de TwitchDownloader."""
    contexte = {"streamer": streamer or "", "login": "", "titre": "", "jeu": ""}
    if fichier_chat and fichier_chat.is_file():
        try:
            donnees = json.loads(fichier_chat.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError:
            donnees = None
        if isinstance(donnees, dict):
            video = donnees.get("video") or {}
            contexte["streamer"] = streamer or (donnees.get("streamer") or {}).get("name") or ""
            contexte["login"] = (donnees.get("streamer") or {}).get("login") or ""
            contexte["titre"] = video.get("title") or ""
            contexte["jeu"] = video.get("game") or ""
    return contexte


def ia_disponible() -> bool:
    """Vrai si le moteur llama.cpp est installé (le modèle, lui, se télécharge au premier usage)."""
    try:
        import llama_cpp  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def _modele():
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama

    # Un fil par cœur physique : au-delà, llama.cpp ralentit au lieu d'accélérer.
    return Llama(model_path=hf_hub_download(DEPOT_MODELE, FICHIER_MODELE), n_ctx=CONTEXTE,
                 n_threads=max(1, (os.cpu_count() or 2) // 2), verbose=False)


def paroles_du_clip(clip: dict, paroles: list[dict] | None) -> str:
    if not paroles:
        return ""
    du_clip = [p for p in paroles if p["fin"] > clip["debut"] and p["debut"] < clip["fin"]]
    if any(p.get("voix") for p in du_clip):
        # Une ligne par réplique, avec qui parle : le modèle voit tout de suite s'il y a un échange.
        lignes, courant, texte_courant = [], None, []
        for p in du_clip:
            qui = {"streamer": "Streamer", "autre": "Autre voix"}.get(p.get("voix"), courant or "Streamer")
            if qui != courant and texte_courant:
                lignes.append(f"{courant} : {' '.join(texte_courant)}")
                texte_courant = []
            courant = qui
            texte_courant.append(p["texte"])
        if texte_courant:
            lignes.append(f"{courant} : {' '.join(texte_courant)}")
        texte = "\n".join(lignes)
    else:
        texte = " ".join(p["texte"] for p in du_clip)
    mots = texte.split()
    if len(mots) > MOTS_MAXIMUM:
        moitie = MOTS_MAXIMUM // 2
        texte = " ".join(mots[:moitie]) + " [...] " + " ".join(mots[-moitie:])
    return texte


def construire_demande(clip: dict, contexte: dict, paroles: list[dict] | None,
                       messages: list[Message] | None) -> str:
    """Texte soumis au modèle pour un candidat : le live, ce que dit le streamer, ce qu'écrit le chat."""
    lignes = [f"Streamer : {contexte.get('streamer') or 'inconnu'}"]
    if contexte.get("titre"):
        lignes.append(f"Titre du live : {contexte['titre']}")
    if contexte.get("jeu"):
        lignes.append(f"Jeu : {contexte['jeu']}")
    lignes += ["", f"Passage de {format_horodatage(clip['debut'])} à {format_horodatage(clip['fin'])}.",
               f"Signaux : {clip['raison']}"]
    if clip.get("type") in EMOTIONS_REPEREES:
        lignes.append(f"Émotion repérée (visage, voix, mots) : {clip['type']}")
    lignes += ["", "Ce qui se dit (« Autre voix » : un autre joueur ou un invité) :",
               paroles_du_clip(clip, paroles) or "(rien de transcrit)", ""]
    if messages is not None:
        # Le chat réagit avec retard : on regarde jusqu'à dix secondes après la fin du clip.
        du_clip = [m for m in messages if clip["debut"] <= m.temps <= clip["fin"] + 10]
        if du_clip:
            pas = max(1, len(du_clip) // MESSAGES_DE_CHAT)
            lignes.append(f"Le chat écrit ({len(du_clip)} messages) :")
            lignes += [f"- {m.texte[:120]}" for m in du_clip[::pas][:MESSAGES_DE_CHAT]]
        else:
            lignes.append("Le chat n'écrit rien pendant ce passage.")
    return "\n".join(lignes)


def lire_reponse(texte: str) -> dict:
    """{criteres (0 à 5), titre, pourquoi} à partir de la réponse du modèle (du JSON, parfois entouré de texte)."""
    debut, fin = texte.find("{"), texte.rfind("}")
    entree = json.loads(texte[debut:fin + 1])
    oui = [nom for nom in CRITERES if str(entree.get(nom, "")).strip().lower().startswith("oui")]
    return {"criteres": len(oui), "oui": oui, "titre": nettoyer_titre(entree["titre"]),
            "pourquoi": " ".join(str(entree["resume"]).split())}


def lire_classement(texte: str, numeros: list[int]) -> list[int]:
    """Ordre rendu par le modèle ; les numéros oubliés ou inventés sont remis à la fin, dans leur ordre d'origine."""
    ordre = []
    for trouve in re.findall(r"\d+", texte):
        if int(trouve) in numeros and int(trouve) not in ordre:
            ordre.append(int(trouve))
    return ordre + [n for n in numeros if n not in ordre]


def interets(avis: dict, ordre: list[int]) -> dict:
    """Note d'intérêt de 0 à 10 par candidat : moitié critères (2 points par « oui »), moitié rang au classement.

    Un petit modèle note tout « 6 sur 10 » quand on lui demande une note. Il répond mieux à des questions
    fermées, et compare mieux qu'il ne note : le classement force l'écart entre les candidats.
    """
    n = len(ordre)
    notes = {}
    for rang, numero in enumerate(ordre):
        du_rang = 10.0 if n == 1 else 10.0 * (1 - rang / (n - 1))
        oui = avis[numero].get("oui", [])
        points = sum(POIDS_CRITERES.get(nom, 1) for nom in oui)
        notes[numero] = round(0.5 * 10 * points / sum(POIDS_CRITERES.get(n, 1) for n in CRITERES) + 0.5 * du_rang)
    return notes


def _demander(modele, consignes: str, demande: str, jetons: int) -> str:
    reponse = modele.create_chat_completion(
        messages=[{"role": "system", "content": consignes}, {"role": "user", "content": demande}],
        temperature=0.0, max_tokens=jetons)  # 0 : le même passage reçoit toujours le même avis
    return reponse["choices"][0]["message"]["content"]


def juger(video: Path, clips: list[dict], contexte: dict, paroles: list[dict] | None,
          messages: list[Message] | None, suivi: Suivi = silencieux) -> dict | None:
    """Intérêt et titre de chaque candidat : {numéro: {interet, titre, pourquoi}}.

    Deux temps : chaque candidat est lu seul (résumé, cinq questions fermées, titre), puis tous les résumés sont
    classés ensemble. Les lectures sont gardées en cache : relancer ne relit pas les mêmes passages.
    Renvoie None si le modèle n'a pas pu être chargé : l'appelant garde alors le classement par signaux.
    """
    cache = lire_cache(video, "avis_ia_v5") or {}
    try:
        modele = _modele()
    except Exception as erreur:  # pas de réseau au premier téléchargement, mémoire insuffisante...
        print(f"IA : modèle indisponible ({type(erreur).__name__} : {erreur}).")
        return None
    avis = {}
    for rang, clip in enumerate(clips):
        cle = _cle(clip)
        if cle not in cache:
            try:
                cache[cle] = lire_reponse(_demander(
                    modele, CONSIGNES, construire_demande(clip, contexte, paroles, messages), 300))
                ecrire_cache(video, "avis_ia_v5", cache)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as erreur:
                print(f"IA : avis illisible pour le candidat {clip['numero']} ({type(erreur).__name__}).")
                continue
        avis[clip["numero"]] = cache[cle]
        suivi("Lecture des candidats par l'IA", (rang + 1) / len(clips) * 100)
    if not avis:
        return None
    numeros = list(avis)
    ordre = numeros
    if len(numeros) > 1:
        liste = "\n".join(f"{n}. {avis[n]['pourquoi']}" for n in numeros)
        ordre = lire_classement(_demander(modele, CONSIGNES_CLASSEMENT, liste, 120), numeros)
    notes = interets(avis, ordre)
    return {n: {"interet": notes[n], "titre": avis[n]["titre"], "pourquoi": avis[n]["pourquoi"]} for n in numeros}


def _cle(clip: dict) -> str:
    return f"{clip['debut']:.1f}-{clip['fin']:.1f}"


def nettoyer_titre(titre: str, longueur: int = LONGUEUR_TITRE + 15) -> str:
    """Une ligne, sans guillemets ni point final, coupée à un mot entier si elle est vraiment trop longue.

    Un mot répété (« ah ah ah ah ah ah », transcription d'un éclat de rire) est ramené à trois fois.
    """
    titre = " ".join(str(titre).replace("\\", " ").split()).strip(" \"«».")
    titre = re.sub(r"\b(\w+)((?:[ ,]+\1\b){2})(?:[ ,]+\1\b)+", r"\1\2", titre, flags=re.IGNORECASE)
    if len(titre) > longueur:
        titre = titre[:longueur].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
    return titre


def titre_par_defaut(clip: dict, contexte: dict) -> str:
    """Titre sans IA : le nom du streamer et sa phrase marquante, ou à défaut le type du clip."""
    streamer = contexte.get("streamer") or ""
    accroche = (clip.get("accroche") or "").strip(" .!?…")
    if accroche:
        phrase = accroche if len(accroche) <= 48 else accroche[:48].rsplit(" ", 1)[0] + "…"
        return nettoyer_titre(f"{streamer} : {phrase}" if streamer else phrase)
    return nettoyer_titre(f"{streamer} : {clip['type']}" if streamer else clip["type"].capitalize())


def appliquer(clips: list[dict], jugements: dict | None, contexte: dict, nombre: int,
              interet_minimum: int = INTERET_MINIMUM) -> list[dict]:
    """Classe les candidats, écarte les moins intéressants, et donne à chacun son titre affiché.

    Avec jugements : note finale = 60 % intérêt jugé + 40 % signaux (ramenés au meilleur candidat).
    Sans : le classement par signaux est gardé tel quel.
    """
    if jugements:
        meilleure = max((c["note"] for c in clips), default=0) or 1.0
        juges = []
        for clip in clips:
            j = jugements.get(clip["numero"])
            if j is None or j["interet"] < interet_minimum:
                continue
            juges.append(clip | {"interet": j["interet"], "pourquoi": j["pourquoi"],
                                 "titre_affiche": j["titre"] or titre_par_defaut(clip, contexte),
                                 "note_signaux": clip["note"],
                                 "note": round(0.6 * j["interet"] / 10 + 0.4 * clip["note"] / meilleure, 3)})
        juges.sort(key=lambda c: -c["note"])
        retenus = juges[:nombre]
    else:
        retenus = [c | {"titre_affiche": titre_par_defaut(c, contexte)} for c in clips[:nombre]]
    for numero, clip in enumerate(retenus, 1):
        clip["numero"] = numero
    return retenus
