"""Sous-titres incrustés : les paroles du clip, par groupes de quelques mots, le mot prononcé en jaune.

Seul le clip est transcrit (pas les heures de live) : Whisper tourne sur le processeur, environ
une demi-minute par clip avec le modèle « small ».
"""

from pathlib import Path

from clippeur_twitch import paroles
from clippeur_twitch.video import ecrire_cache, lire_cache

MODELE_PAR_DEFAUT = "small"
LANGUE_PAR_DEFAUT = "fr"

MOTS_PAR_GROUPE = 3
LETTRES_PAR_GROUPE = 16  # au-delà, le texte en capitales déborde de l'écran
PAUSE_ENTRE_GROUPES = 0.5  # un silence plus long ferme le groupe en cours
DUREE_MAX_MOT = 1.2  # Whisper étire parfois un mot sur un silence
POLICE, TAILLE_POLICE = "Arial Black", 88
TAILLE_TITRE = 58
JAUNE, BLANC = "&H0000E6FF", "&H00FFFFFF"  # couleurs ASS, en bleu-vert-rouge


def transcrire_clip(video: Path, debut: float, fin: float, langue: str = LANGUE_PAR_DEFAUT,
                    modele: str = MODELE_PAR_DEFAUT) -> list[dict]:
    """Mots du clip avec leurs instants, comptés depuis le début du clip : [{debut, fin, texte}].

    Si tout le live a déjà été transcrit, ses mots sont repris : rien n'est recalculé.
    """
    du_live = paroles.transcription_en_cache(video, langue, modele)
    if du_live is not None:
        return paroles.mots_entre(du_live, debut, fin)
    nom = f"mots_{debut:.2f}_{fin:.2f}_{langue}_{modele}"
    en_cache = lire_cache(video, nom)
    if en_cache is not None:
        return en_cache
    son = paroles.lire_son(video, debut, fin - debut)
    mots = [m for p in paroles.transcrire_son(son, langue, modele, par_lots=False) for m in p["mots"]]
    ecrire_cache(video, nom, mots)
    return mots


def grouper(mots: list[dict]) -> list[list[dict]]:
    """Groupes de mots affichés ensemble : trois mots au plus, coupés aux silences et à la ponctuation forte."""
    groupes, courant = [], []
    for mot in paroles.recoller(mots):
        mot = mot | {"fin": min(mot["fin"], mot["debut"] + DUREE_MAX_MOT)}
        if courant and (len(courant) >= MOTS_PAR_GROUPE
                        or sum(len(m["texte"]) for m in courant) + len(mot["texte"]) > LETTRES_PAR_GROUPE
                        or mot["debut"] - courant[-1]["fin"] > PAUSE_ENTRE_GROUPES
                        or courant[-1]["texte"][-1] in ".?!…"
                        or mot.get("coupure")):
            groupes.append(courant)
            courant = []
        courant.append(mot)
    if courant:
        groupes.append(courant)
    return groupes


def _instant(secondes: float) -> str:
    c = max(0, round(secondes * 100))
    return f"{c // 360000}:{c // 6000 % 60:02d}:{c // 100 % 60:02d}.{c % 100:02d}"


def _propre(texte: str) -> str:
    # Les accolades et l'antislash sont des commandes dans un fichier ASS.
    return texte.replace("\\", "").replace("{", "(").replace("}", ")").strip(" ,;:").upper()


def _texte_ass(texte: str) -> str:
    # Les accolades et l'antislash sont des commandes dans un fichier ASS.
    return " ".join(texte.replace("\\", " ").replace("{", "(").replace("}", ")").split())


def ecrire_ass(mots: list[dict], destination: Path, largeur: int, hauteur: int, y: int,
               titre: str | None = None, duree_titre: float = 5.0, y_titre: int | None = None,
               duree_clip: float = 0.0) -> int:
    """Écrit le fichier des textes incrustés ; renvoie le nombre d'éléments écrits (titre et groupes de mots).

    `titre` : texte affiché au début du clip, en noir sur un cartouche blanc, pendant `duree_titre` secondes
    (0 = pendant tout le clip). Son bord bas est posé à la hauteur `y_titre`.
    """
    lignes = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {largeur}", f"PlayResY: {hauteur}",
        "WrapStyle: 2", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        f"Style: Mots,{POLICE},{round(TAILLE_POLICE * largeur / 1080)},{BLANC},{BLANC},&H00000000,&H96000000,"
        f"0,0,0,0,100,100,0,0,1,{round(7 * largeur / 1080)},{round(3 * largeur / 1080)},5,40,40,0,1",
        # Cartouche : BorderStyle 3 dessine un fond plein derrière chaque ligne, de la couleur du contour.
        f"Style: Titre,{POLICE},{round(TAILLE_TITRE * largeur / 1080)},&H00000000,&H00000000,{BLANC},{BLANC},"
        f"0,0,0,0,100,100,0,0,3,{round(16 * largeur / 1080)},0,2,{round(70 * largeur / 1080)},"
        f"{round(70 * largeur / 1080)},0,1", "",
        "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    ecrits = 0
    if titre and _texte_ass(titre):
        fin_titre = duree_titre if duree_titre > 0 else max(duree_clip, 1.0)
        if duree_clip > 0:
            fin_titre = min(fin_titre, duree_clip)
        # \q0 : retour à la ligne automatique, lignes équilibrées ; \fad : apparition et disparition en fondu.
        lignes.append(f"Dialogue: 1,{_instant(0)},{_instant(fin_titre)},Titre,,0,0,0,,"
                      f"{{\\q0\\an2\\pos({largeur // 2},{y_titre if y_titre is not None else hauteur // 3})"
                      f"\\fad(150,300)}}{_texte_ass(titre)}")
        ecrits += 1
    groupes = grouper(mots)
    for g, groupe in enumerate(groupes):
        # Le groupe reste à l'écran jusqu'au suivant s'il arrive vite, pour que le texte ne clignote pas.
        fin_groupe = groupe[-1]["fin"] + 0.15
        if g + 1 < len(groupes):
            suivant = groupes[g + 1][0]["debut"]
            fin_groupe = suivant if suivant - groupe[-1]["fin"] < PAUSE_ENTRE_GROUPES else min(fin_groupe, suivant)
            if groupes[g + 1][0].get("coupure"):  # changement de plan : le texte part avec l'image
                fin_groupe = min(groupe[-1]["fin"] + 0.1, suivant)
        for i, mot in enumerate(groupe):
            debut = mot["debut"]
            fin = groupe[i + 1]["debut"] if i + 1 < len(groupe) else fin_groupe
            if fin <= debut:
                continue
            texte = " ".join(
                f"{{\\c{JAUNE}}}{_propre(m['texte'])}{{\\c{BLANC}}}" if j == i else _propre(m["texte"])
                for j, m in enumerate(groupe))
            lignes.append(f"Dialogue: 0,{_instant(debut)},{_instant(fin)},Mots,,0,0,0,,"
                          f"{{\\pos({largeur // 2},{y})}}{texte}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lignes) + "\n", encoding="utf-8-sig")
    return ecrits + len(groupes)
