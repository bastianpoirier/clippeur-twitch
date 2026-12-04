"""Lecture du chat d'un replay Twitch et mesure de son activité seconde par seconde.

Formats acceptés :
- JSON de TwitchDownloader (`TwitchDownloaderCLI chatdownload`), le plus courant ;
- JSON ou JSONL de chat-downloader (une liste de messages avec `time_in_seconds`) ;
- une liste simple de `{"temps": secondes, "auteur": ..., "message": ...}`.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from clippeur_twitch.phrases import simplifier


@dataclass
class Message:
    temps: float  # secondes depuis le début de la vidéo
    auteur: str
    texte: str


# Réactions repérées dans le chat. Les émotes sont comparées mot à mot, sans tenir compte des majuscules.
REACTIONS = {
    "rire": {
        "emotes": {"kekw", "lul", "lulw", "omegalul", "icant", "pepelaugh", "kekl", "kekwait", "xd", "lmao",
                   "lmfao", "lol", "mdr", "ptdr", "jpp", "😂", "🤣", "💀"},
        "motifs": [r"^(?:ha){2,}h?$", r"^(?:hi){2,}$", r"^x+d+$", r"^m+d+r+$", r"^p+t+d+r+$", r"^(?:jaja){1,}$"],
    },
    "hype": {
        "emotes": {"pog", "pogchamp", "pogu", "poggers", "poggies", "pogo", "ez", "gg", "goat", "clap", "ezclap",
                   "letsgo", "insane", "🔥", "🐐", "w", "monkahype", "pagman", "pagchomp", "catjam"},
        "motifs": [r"^let'?s+\s*go+$", r"^go+$", r"^incroyable$", r"^masterclass$", r"^chef$"],
    },
    "choc": {
        "emotes": {"monkas", "monkaw", "wtf", "d:", "omg", "sadge", "notlikethis", "biblethump", "pausechamp",
                   "😱", "😳", "susge", "rip"},
        "motifs": [r"^\?+$", r"^n+o+n*$", r"^no+$", r"^nan+$", r"^oh+\s*(?:non|no)+$", r"^wh?a+t+$"],
    },
    "clip": {
        "emotes": set(),
        "motifs": [r"\bclip+(?:ez|e|ed|it|pez)?\b", r"\bclip\s*(?:it|ça|ca)\b"],
    },
}
_MOTIFS = {nom: [re.compile(m, re.IGNORECASE) for m in r["motifs"]] for nom, r in REACTIONS.items()}


def _texte_twitchdownloader(commentaire: dict) -> str:
    message = commentaire.get("message") or {}
    if message.get("body"):
        return message["body"]
    return "".join(f.get("text", "") for f in message.get("fragments") or [])


def lire_chat(chemin: Path, decalage: float = 0.0) -> list[Message]:
    """Lit un fichier de chat ; `decalage` (s) est retranché aux horodatages si la vidéo commence plus tard."""
    texte = chemin.read_text(encoding="utf-8-sig")
    try:
        donnees = json.loads(texte)
    except json.JSONDecodeError:  # JSONL : un message par ligne
        donnees = [json.loads(l) for l in texte.splitlines() if l.strip()]

    messages = []
    if isinstance(donnees, dict) and "comments" in donnees:  # TwitchDownloader
        # Si le replay a été téléchargé à partir d'un instant donné, les horodatages du chat restent comptés
        # depuis le début du live : on retire ce début.
        debut = float((donnees.get("video") or {}).get("start") or 0)
        for c in donnees["comments"]:
            auteur = (c.get("commenter") or {}).get("name") or (c.get("commenter") or {}).get("display_name") or "?"
            messages.append(Message(float(c["content_offset_seconds"]) - debut, auteur, _texte_twitchdownloader(c)))
    elif isinstance(donnees, list):
        for m in donnees:
            temps = m.get("time_in_seconds", m.get("temps", m.get("offset")))
            if temps is None:
                continue
            auteur = m.get("auteur") or (m.get("author") or {}).get("name") or "?"
            messages.append(Message(float(temps), str(auteur), str(m.get("message") or "")))
    else:
        raise ValueError(f"Format de chat non reconnu : {chemin.name}")

    messages = [Message(m.temps - decalage, m.auteur, m.texte) for m in messages if m.temps - decalage >= 0]
    messages.sort(key=lambda m: m.temps)
    return messages


# Émotes propres à une chaîne : un préfixe en minuscules puis un nom (« julietteRire », « vckaLol »).
EMOTE_DE_CHAINE = re.compile(r"^[a-z0-9]{2,}[A-Z][A-Za-z0-9]*$")
FINS_D_EMOTES = {
    "rire": ("rire", "lol", "lul", "kek", "mdr", "laugh", "haha", "xd", "ptdr", "joy", "rofl"),
    "hype": ("pog", "hype", "gg", "clap", "win", "love", "fire", "goat", "wow"),
    "choc": ("wtf", "cry", "sad", "rip", "peur", "choc", "what", "scared", "shock", "omg", "palm"),
}
DUREE_ECHO = 60  # secondes pendant lesquelles une phrase recopiée par d'autres compte comme reprise
LONGUEUR_ECHO = 8  # une phrase plus courte (« gg », « salut ») n'est pas une reprise


def reactions_du_message(texte: str) -> set[str]:
    """Familles de réactions présentes dans un message (rire, hype, choc, clip)."""
    mots = [m.strip(".,!;:") for m in texte.lower().split()]
    trouvees = set()
    for nom, reaction in REACTIONS.items():
        if any(m in reaction["emotes"] for m in mots) or any(p.search(texte.strip()) for p in _MOTIFS[nom]):
            trouvees.add(nom)
    for mot in texte.split():
        if EMOTE_DE_CHAINE.match(mot):
            fin = mot.lower()
            trouvees.update(nom for nom, fins in FINS_D_EMOTES.items() if any(f in fin for f in fins))
    return trouvees


def _cle_echo(texte: str) -> str | None:
    """Forme simplifiée d'un message, pour reconnaître la même phrase écrite par plusieurs personnes."""
    cle = simplifier(re.sub(r"@\w+", "", texte)).strip(" !?")
    return cle if len(cle) >= LONGUEUR_ECHO and " " in cle else None


def activite_par_seconde(messages: list[Message], duree: int) -> dict:
    """Pour chaque seconde : nombre de messages, de personnes différentes, et de chaque réaction.

    Compter les personnes différentes évite qu'un seul spammeur fasse passer un moment calme pour un moment fort.
    La réaction « echo » compte les personnes qui recopient la phrase d'un autre : quand le chat répète en
    chœur ce que le streamer vient de dire, c'est qu'il s'est passé quelque chose.
    """
    messages_s = [0] * duree
    auteurs = [set() for _ in range(duree)]
    reactions = {nom: [0] * duree for nom in REACTIONS}
    reactions["echo"] = [0] * duree
    vus = {}  # phrase -> [(instant, auteur)]
    for m in messages:
        s = int(m.temps)
        if not 0 <= s < duree:
            continue
        messages_s[s] += 1
        auteurs[s].add(m.auteur)
        for r in reactions_du_message(m.texte):
            reactions[r][s] += 1
        cle = _cle_echo(m.texte)
        if cle:
            recents = [(t, a) for t, a in vus.get(cle, []) if m.temps - t <= DUREE_ECHO]
            if any(a != m.auteur for _, a in recents):
                reactions["echo"][s] += 1
            vus[cle] = recents + [(m.temps, m.auteur)]
    return {"messages": messages_s, "personnes": [len(a) for a in auteurs], "reactions": reactions}


def _ressemble_a_une_emote(mot: str) -> bool:
    return bool(reactions_du_message(mot) or EMOTE_DE_CHAINE.match(mot)
                or (len(mot) >= 3 and mot.isalpha() and mot.isupper())
                or any(ord(c) > 0x2000 for c in mot))


def emotes_frequentes(messages: list[Message], debut: float, fin: float, nombre: int = 3) -> list[tuple[str, int]]:
    """Ce que le chat répète entre deux instants : la phrase reprise en chœur, puis les émotes (KEKW, POG...).

    Les mots ordinaires (« est », « pas », un chiffre) ne sont jamais cités : ils n'expliquent rien.
    """
    compteur, phrases, exemples, nb_messages = Counter(), {}, {}, 0
    for m in messages:
        if debut <= m.temps < fin:
            nb_messages += 1
            # Un mot compte une fois par message : « KEKW KEKW KEKW » ne vaut pas trois réactions.
            compteur.update({mot for mot in m.texte.split() if _ressemble_a_une_emote(mot)})
            cle = _cle_echo(m.texte)
            if cle:
                phrases.setdefault(cle, set()).add(m.auteur)
                exemples.setdefault(cle, re.sub(r"@\w+", "", m.texte).strip())
    cites = []
    if phrases:
        cle = max(phrases, key=lambda c: len(phrases[c]))
        if len(phrases[cle]) >= 3:
            cites.append((f"« {exemples[cle][:60]} » ×{len(phrases[cle])}", len(phrases[cle])))
    # Une émote n'est citée que si une bonne part du chat l'a écrite.
    seuil = max(3, 0.15 * nb_messages)
    return cites + [(mot, n) for mot, n in compteur.most_common(nombre) if n >= seuil]
