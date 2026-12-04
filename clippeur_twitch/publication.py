"""Préparation et envoi des clips sur TikTok.

- `legende` : la description et les hashtags d'un clip, écrits par l'IA locale (ou, à défaut, à partir du titre).
  La chaîne du streamer est toujours créditée : c'est honnête, et TikTok pénalise le contenu repris sans source.
- `envoyer_dossier` : envoie tous les clips d'un live qui ne l'ont pas encore été, en notant chaque envoi dans
  clips.json, pour qu'une relance ne renvoie jamais deux fois le même clip.

Attention : en brouillon (le mode par défaut, le seul public-compatible sans validation de l'application par
TikTok), l'API ne transmet que la vidéo. La légende est écrite à côté du clip, dans un fichier .txt, pour être
collée dans l'application TikTok au moment de publier.
"""

import json
import re
import time
import unicodedata
from pathlib import Path

from clippeur_twitch.video import Suivi, ecrire_cache, lire_cache, silencieux

LONGUEUR_DESCRIPTION = 150
HASHTAGS_MAX = 5

CONSIGNES_LEGENDE = f"""Tu écris la légende TikTok d'un extrait de live Twitch. On te donne le titre affiché \
dans la vidéo, un résumé de ce qui s'y passe, le streamer et le jeu.

Réponds uniquement par un objet JSON avec deux champs :
- "description" : une phrase en français, {LONGUEUR_DESCRIPTION} caractères au plus, qui donne envie de \
regarder jusqu'au bout : une question au spectateur, ou le début de l'histoire sans la fin. Rien qui ne soit pas \
dans le passage. Pas de hashtag, pas d'émoji, pas de guillemets.
- "hashtags" : deux ou trois mots-clés en minuscules, sans le signe #, sans espace, propres à CE passage \
(la situation, le personnage, le type de scène). Pas « fyp », pas « viral », pas le nom du jeu ni du streamer."""


def _mot_cle(texte: str) -> str:
    """« Grand Theft Auto V » → « grandtheftautov » : minuscules, sans accents ni espaces."""
    texte = unicodedata.normalize("NFD", texte.lower())
    return re.sub(r"[^a-z0-9_]", "", "".join(c for c in texte if unicodedata.category(c) != "Mn"))


def hashtags_fixes(contexte: dict) -> list[str]:
    """Hashtags toujours présents : le streamer, le jeu, Twitch."""
    fixes = []
    if contexte.get("login") or contexte.get("streamer"):
        fixes.append(_mot_cle(contexte.get("login") or contexte["streamer"]))
    jeu, titre = contexte.get("jeu") or "", contexte.get("titre") or ""
    if re.search(r"grand theft auto|gta", jeu, re.IGNORECASE):
        fixes.append("gtarp" if re.search(r"\bRP\b", titre) else "gta5")
    elif jeu:
        fixes.append(_mot_cle(jeu))
    fixes.append("twitch")
    return [h for h in dict.fromkeys(fixes) if h]


def assembler(description: str, hashtags: list[str], contexte: dict) -> dict:
    """Légende finale : description, crédit de la chaîne, hashtags (5 au plus, sans doublon)."""
    description = " ".join(description.split()).strip(" \"«»")
    if len(description) > LONGUEUR_DESCRIPTION + 30:
        description = description[:LONGUEUR_DESCRIPTION].rsplit(" ", 1)[0] + "…"
    fixes = hashtags_fixes(contexte)
    nom = _mot_cle(contexte.get("login") or contexte.get("streamer") or "").replace("_", "")
    # Les hashtags inventés qui recollent le nom du streamer (« vladckarap ») ou forment une phrase entière
    # ne seront jamais cherchés par personne : ils sont écartés.
    proposes = [h for h in (_mot_cle(h) for h in hashtags) if 3 <= len(h) <= 20 and not (nom and nom in h)]
    tags = list(dict.fromkeys(fixes + proposes))[:HASHTAGS_MAX]
    lignes = [description]
    if contexte.get("login"):
        lignes.append(f"Live : twitch.tv/{contexte['login']}")
    lignes.append(" ".join(f"#{h}" for h in tags))
    return {"description": description, "hashtags": tags, "texte": "\n".join(l for l in lignes if l)}


def lire_reponse(reponse: dict) -> dict:
    """Description et hashtags rendus par le modèle, remis en forme.

    Le modèle rend parfois les hashtags en une seule chaîne (« #rp #fourire ») au lieu d'une liste, ou les glisse
    dans la description : on les récupère dans les deux cas.
    """
    description = str(reponse.get("description", ""))
    hashtags = reponse.get("hashtags", [])
    if isinstance(hashtags, str):
        hashtags = re.split(r"[\s,;#]+", hashtags)
    hashtags = [str(h).lstrip("#") for h in hashtags] + re.findall(r"#(\w+)", description)
    description = re.sub(r"\s*#\w+", "", description).strip()
    return {"description": description, "hashtags": [h for h in hashtags if len(_mot_cle(h)) >= 3][:3]}


def legende(video: Path, clip: dict, contexte: dict, avec_ia: bool = True) -> dict:
    """Légende d'un clip ; l'avis de l'IA est gardé en cache, comme les titres."""
    cle = f"{clip['debut']:.1f}-{clip['fin']:.1f}"
    cache = lire_cache(video, "legendes_v2") or {}
    brut = cache.get(cle)
    if brut is None and avec_ia:
        from clippeur_twitch import titres
        try:
            demande = (f"Streamer : {contexte.get('streamer') or 'inconnu'}\nJeu : {contexte.get('jeu') or 'inconnu'}\n"
                       f"Titre affiché : {clip.get('titre_affiche', '')}\nCe qui se passe : {clip.get('pourquoi', '')}\n"
                       f"Type de scène : {clip.get('type', '')}")
            texte = titres._demander(titres._modele(), CONSIGNES_LEGENDE, demande, 200)
            debut, fin = texte.find("{"), texte.rfind("}")
            reponse = json.loads(texte[debut:fin + 1])
            brut = lire_reponse(reponse)
            cache[cle] = brut
            ecrire_cache(video, "legendes_v2", cache)
        except Exception:  # modèle absent, réponse illisible : la légende simple ci-dessous suffit
            brut = None
    if brut is None:
        brut = {"description": clip.get("titre_affiche") or clip.get("titre", ""), "hashtags": []}
    return assembler(brut["description"], brut["hashtags"], contexte)


# --- Envoi ----------------------------------------------------------------------------------------------

def lire_recapitulatif(dossier: Path) -> dict:
    chemin = dossier / "clips.json"
    if not chemin.is_file():
        raise ValueError(f"Pas de clips.json dans {dossier} : lancer d'abord « clipper ».")
    return json.loads(chemin.read_text(encoding="utf-8"))


def a_envoyer(recapitulatif: dict) -> list[dict]:
    """Clips pas encore envoyés, dans l'ordre du classement."""
    return [c for c in recapitulatif["clips"] if not c.get("envoi")]


def envoyer_dossier(dossier: Path, direct: bool = False, confidentialite: str = "SELF_ONLY", maximum: int | None = None,
                    suivi: Suivi = silencieux, envoyer=None) -> list[dict]:
    """Envoie les clips pas encore envoyés ; chaque envoi réussi est noté tout de suite dans clips.json.

    `envoyer` : la fonction d'envoi (tiktok.envoyer par défaut ; remplaçable pour les tests).
    """
    if envoyer is None:
        from clippeur_twitch.tiktok import envoyer
    recapitulatif = lire_recapitulatif(dossier)
    faits = []
    for clip in a_envoyer(recapitulatif)[:maximum]:
        fichier = dossier / clip["fichier"]
        if not fichier.is_file():
            print(f"Clip introuvable, passé : {fichier.name}")
            continue
        texte = (clip.get("legende") or {}).get("texte") or clip.get("titre_affiche", "")
        suivi(f"Envoi de {fichier.name}", None)
        identifiant = envoyer(fichier, texte, direct, confidentialite, suivi)
        clip["envoi"] = {"identifiant": identifiant, "mode": "direct" if direct else "brouillon",
                         "date": time.strftime("%Y-%m-%d %H:%M")}
        (dossier / "clips.json").write_text(json.dumps(recapitulatif, ensure_ascii=False, indent=2), encoding="utf-8")
        faits.append(clip)
    return faits
