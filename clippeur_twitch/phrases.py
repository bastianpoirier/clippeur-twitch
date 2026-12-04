"""Tournures de phrases du streamer qui annoncent un bon passage, en français surtout, et en anglais.

Quatre familles :
- découverte   (« c'est quoi ça », « j'avais jamais vu », « nouvelle zone », « on a trouvé »...)
- présentation (« je vous présente », « je vous montre », « aujourd'hui on va »...)
- explication  (« je vous explique », « le truc c'est que », « pour ceux qui savent pas »...)
- réaction     (« non non non », « c'est pas possible », « quelle dinguerie », « let's go »...)

Les trois premières marquent le DÉBUT d'un passage : le clip part de la phrase.
La réaction marque un SOMMET : le clip garde ce qui la précède.

Les expressions sont cherchées dans un texte simplifié (minuscules, sans accents, tirets remplacés par des
espaces) : « Qu'est-ce que c'est ? » devient « qu'est ce que c'est ? ». Les motifs s'écrivent donc sans accents.
"""

import re
import unicodedata

import numpy as np

DEBUT, SOMMET = "debut", "sommet"

FAMILLES = {
    "decouverte": {"libelle": "découverte", "role": DEBUT, "motifs": [
        (1.0, r"\bc'est quoi (ca|ce truc|cet endroit|cette chose|ce machin|ce bordel|ce delire|cette histoire)\b"),
        (0.8, r"\bqu'est ce que c'est\b"),
        (0.5, r"\bc'est quoi\b"),
        (1.0, r"\bj'a(i|vais) jamais vu\b"),
        (0.9, r"\b(jamais vu ca|du jamais vu)\b"),
        (0.9, r"\b(la |ma |notre )?(toute )?premiere fois\b"),
        (1.0, r"\bnouvel(le)?s? (zone|endroit|map|carte|region|ville|salle|arme|mise a jour|maj|saison|quete|ile|"
              r"planete|voiture|mission|maison|base|planque|piste|affaire|enquete|recrue|tenue|info|information)s?\b"),
        (1.0, r"\bnouve(au|aux) (lieu|boss|niveau|monde|biome|perso|personnage|mode|donjon|jeu|chapitre|pays|"
              r"vehicule|batiment|quartier|suspect|indice|collegue|serveur|skin|objet|item|truc|temoin)s?\b"),
        (0.7, r"\bon (arrive|debarque|rentre|entre) (a|au|aux|dans|en|sur|chez)\b"),
        (0.7, r"\b(on est|je suis|on vient d'|je viens d')\s?arrives?\b"),
        (1.0, r"\b(on a|on vient de|j'ai|je viens de|ils ont|il a) (trouve|decouvert|debloque|deniche|repere)\b"),
        (0.9, r"\b(on|je) decouvre\b|\ba decouvrir\b|\b(belle|grosse|super|nouvelle|quelle|petite) decouverte\b"),
        (0.4, r"\bdecouverte\b"),
        (0.8, r"\bregarde[zs]? (moi )?(ca|ce|cet|cette|la|le|les|un peu)\b"),
        (0.7, r"\boh (il )?y a (un|une|des|quelqu'un|quelque chose)\b"),
        (0.7, r"\battend[sz]? (c'est quoi|il y a|y a|regarde|mais)\b"),
        (0.9, r"\b(passage|zone|salle|endroit|piece|porte|niveau|boss|planque|base)s? (secret|cache)e?s?\b"),
        (0.8, r"\bje (connaissais|savais) (meme )?pas\b"),
        (0.8, r"\b(ca vient de sortir|c'est (tout )?(nouveau|neuf))\b"),
        (0.7, r"\bje sais pas (ou on est|ce que c'est|c'est quoi)\b"),
        (0.9, r"\bwhat (is|was|the hell is|the fuck is) (that|this)\b"),
        (0.9, r"\b(never seen|first time)\b"),
        (1.0, r"\bnew (area|zone|map|place|boss|weapon|biome|level|world|update|character|season|item|location|car|"
              r"mission)\b"),
        (1.0, r"\b(we|i) (just )?(found|discovered|unlocked)\b"),
        (0.8, r"\b(look at (this|that)|check (this|that|it) out)\b"),
        (0.9, r"\b(secret|hidden) (room|area|passage|door|boss|level)\b"),
    ]},
    "presentation": {"libelle": "présentation", "role": DEBUT, "motifs": [
        (1.0, r"\bje (vais )?(vous|te) present(e|er)\b|\blaisse[zr]? moi (vous|te) presenter\b|\bpresentation d[eu]s?\b"),
        (0.9, r"\bje (vais )?(vous|te) (montre|montrer|fais voir|faire voir)\b"),
        (0.8, r"\baujourd'hui (on|je|nous)\b"),
        (0.8, r"\bbienvenue\b"),
        (0.7, r"\b(alors|donc|bon|voila) (la|ici) (on a|on est|c'est|vous avez|il y a|y a|vous voyez)\b"),
        (0.5, r"\b(voici|voila) (le|la|les|l'|un|une|mon|ma|mes|notre|nos)\b"),
        (0.6, r"\b(ca|il|elle) s'appelle\b|\bca c'est (le|la|les|l'|un|une|mon|ma)\b"),
        (0.9, r"\ble (principe|but|concept|objectif) (c'est|du jeu|de la|du|est)\b"),
        (0.5, r"\b(on commence|pour commencer|on va commencer|on demarre|c'est parti)\b"),
        (0.7, r"\b(on va|je vais) (tester|essayer|decouvrir|visiter|faire un tour)\b|\b(on|je) teste\b"),
        (0.4, r"\b(on va|je vais) (voir|regarder)\b"),
        (0.8, r"\bpeti(t|te) (recap|recapitulatif|resume|rappel|point|tour|visite)\b|\bpour (resumer|recapituler)\b"),
        (0.7, r"\bpour (ceux|les gens) qui (viennent d'arriver|arrivent|debarquent)\b"),
        (1.0, r"\b(let me|i'll|i will|i wanna|i want to|i'm gonna) show you\b"),
        (0.8, r"\btoday (we|i)\b"),
        (0.8, r"\bwelcome (to|back)\b"),
        (0.6, r"\b(this is|here is|here we have|here's) (the|a|an|my|our)\b"),
        (0.9, r"\b(introducing|the goal is|the point is)\b"),
        (0.7, r"\b(we're|we are|i'm|i am) (gonna|going to) (try|test|check|play|see)\b"),
    ]},
    "explication": {"libelle": "explication", "role": DEBUT, "motifs": [
        (1.0, r"\bje (vais )?(vous |te |t')?expliqu|\bj'expliqu|\blaisse[zr]? moi (vous |t')?expliqu"),
        (0.8, r"\ble (truc|probleme|souci|delire) c'est (que|qu')|\bce qu'il faut (savoir|comprendre)\b"
              r"|\bil faut savoir (que|qu')"),
        (0.5, r"\ben gros\b"),
        (0.9, r"\bpour ceux qui (ne )?(savent|connaissent|suivent) pas\b"),
        (0.9, r"\b(petite )?astuce\b|\ble secret c'est\b|\bpetit conseil\b|\bfun fact\b|\banecdote\b"
              r"|\bpetite histoire\b|\bje (vais )?(vous|te) racont"),
        (0.8, r"\b(vous saviez|saviez vous|tu savais|savais tu) (que|qu'|pourquoi|comment)\b"),
        (0.8, r"\b(le plan|la strat|la strategie|l'idee|le projet) c'est\b|\bvoila (le|mon) plan\b"
              r"|\bce qu'on va faire\b"),
        (1.0, r"\blet me explain\b|\bi'll explain\b"),
        (0.8, r"\bthe thing is\b|\bfor those who (don't|do not) know\b"),
        (0.5, r"\bbasically\b"),
        (0.9, r"\b(fun fact|pro tip|did you know|story time|the plan is)\b"),
    ]},
    "reaction": {"libelle": "réaction", "role": SOMMET, "motifs": [
        (0.9, r"\bnon non non( non)*\b"),
        (0.5, r"\bnon non\b"),
        (0.9, r"\b(c'est |mais c'est )?pas possible\b|\bimpossible\b"),
        (1.0, r"\bj'y crois pas\b|\bj'hallucine\b|\bje reve\b|\bc'est une blague\b|\btu te (fous|moques) de moi\b"
              r"|\bvous vous foutez de moi\b|\bje (le )?crois pas\b"),
        (0.8, r"\boh+ (la la|lala|la vache|mon dieu|putain|merde|non|puree|bordel|le con)\b"),
        (1.0, r"\bquelle? (dinguerie|folie|masterclass|horreur|action|scene|dingue|banger|histoire)\b"),
        (0.8, r"\bc'est (une |un |vraiment |trop |completement )?(dinguerie|incroyable|enorme|n'importe quoi|abuse|ouf|"
              r"truc de (ouf|fou|malade)|fou|malade|insane|magnifique|la folie|genial|horrible|terrible|dingue|"
              r"catastrophe|catastrophique|exceptionnel|legendaire|lunaire)\b"),
        (0.7, r"\bmais (non|quoi|what|c'est quoi|il est fou|t'es fou|t'es serieux|comment|qu'est ce qu|il fait quoi|"
              r"ils font quoi)\b"),
        (0.8, r"\blet'?s go+\b|\bon l'a fait\b|\b(on a|j'ai) (reussi|gagne)\b|\bbien joue\b"
              r"|(?<!pas )\b(trop|tellement) (fort|bien|beau|drole)\b"),
        (0.6, r"\b(incroyable|enorme|magnifique|excellent|genial|horrible|catastrophe|n'importe quoi|la honte|"
              r"je suis choque|c'est chaud|c'est grave|oula+|wow+|waouh|aie aie|attends attends|oh la la)\b"),
        (0.8, r"\b(je suis|on est|il est|t'es|ils sont) (mort|foutu|cuit|grille|repere)s?\b"
              r"|\b(on a|j'ai) (perdu|rate|foire)\b"),
        (0.5, r"\b(putain|bordel|merde|wesh|sa mere)\b"),
        (0.8, r"\b(t'es|tu es|vous etes|il est|ils sont) (serieux|serieuse|malade|fou|fous|con|cons|debile)\b"),
        (0.5, r"\bserieu(x|sement)\b"),
        (0.9, r"\b(j'ai (eu )?peur|ca fait peur|il m'a fait peur|jumpscare|j'ai sursaute)\b"),
        (0.8, r"\b(il|elle|ils) (m'a|nous a|m'ont|nous ont) (tue|eu|vu|repere|grille|trahi|vole|tire dessus|defonce)\b"),
        (0.6, r"\b(a l'aide|au secours|courez|fonce[zs]?|vite vite|go go|tirez|planque[zs]? vous)\b"),
        (0.9, r"\b(ha ){2,}ha\b|\b(ah ){2,}ah\b|\b(hahaha|ahahah)\w*\b"),
        (0.5, r"\?!|!\?|!!"),
        (0.25, r"!"),
        (0.9, r"\b(no way|oh my god|omg|what the (hell|fuck|heck)|are you (kidding|serious)|holy (shit|crap|moly)|"
              r"i can't believe|we did it|that's (insane|crazy|nuts))\b"),
        (0.5, r"\b(wtf|damn)\b"),
    ]},
}
# Familles d'émotion : elles nourrissent le signal « émotion » (emotions.py) et non la note des paroles.
FAMILLES |= {
    "colere": {"libelle": "dispute", "role": SOMMET, "motifs": [
        (1.0, r"\b(ferme|fermez) (ta|la|ta grande|vos) (gueule|bouche|gueules)\b|\bta gueule\b|\bvos gueules\b"),
        (1.0, r"\b(tu|vous) (te|vous) (fous|foutez|moques|moquez) de (ma gueule|moi|nous)\b"),
        (0.9, r"\b(calme|calmez) (toi|vous)\b|\bdu calme\b|\bon se calme\b|\bcalme toi\b"),
        (0.9, r"\b(connard|connasse|enfoire|encule|batard|abruti|cretin|imbecile|fils de pute|sale con|"
              r"tocard|bouffon|clown)s?\b"),
        (0.8, r"\b(degage|degagez|casse toi|cassez vous|barre toi|va te faire|allez vous faire)\b"),
        (0.8, r"\b(arrete|arretez) (de|ca|tout de suite|maintenant|ton cinema)\b|\b(stop|arrete) arrete\b"),
        (0.8, r"\b(tu|vous) (me|nous) parle[sz]? (pas|autrement|mieux|comme ca)\b|\bparle moi (mieux|autrement)\b"),
        (0.8, r"\b(j'en ai marre|ras le bol|ca me saoule|ca me soule|tu me saoules|tu me soules|tu m'enerves|"
              r"vous m'enervez|ca m'enerve|je suis enerve|je suis vener|tu me casses les)\b"),
        (0.8, r"\b(c'est (de )?ta faute|c'est (de )?votre faute|t'as tout gache|t'as tout casse|t'es nul|"
              r"vous etes nuls|t'es un incapable)\b"),
        (0.8, r"\b(je vais|on va) (te|vous) (tuer|defoncer|niquer|frapper|buter|arreter|coffrer|exploser)\b"),
        (0.7, r"\b(ecoute moi bien|regarde moi (bien|dans les yeux)|tu (te )?tais|taisez vous|silence)\b"),
        (0.6, r"\b(c'est inadmissible|c'est une honte|scandale|t'abuses|vous abusez|c'est abuse)\b"),
        (0.8, r"\b(shut up|fuck you|calm down|what's wrong with you|are you stupid|get out)\b"),
    ]},
    "choc": {"libelle": "choc", "role": SOMMET, "motifs": [
        (1.0, r"\b(c'est pas vrai|c'est pas possible|pas possible|j'y crois pas|je (le )?crois pas|j'hallucine|"
              r"je reve|c'est une blague)\b"),
        (0.9, r"\boh+ (mon dieu|la vache|putain|merde|puree|bordel|non|la la|lala)\b|\bmon dieu\b"),
        (0.9, r"\b(quoi|hein|what|comment) ?\?+ ?!|\b(quoi|hein|what) ?!+"),
        (0.8, r"\b(attends?|attendez|wait) (attends?|attendez|wait)\b"),
        (0.8, r"\b(comment c'est possible|qu'est ce qui (se passe|s'est passe)|il se passe quoi|"
              r"mais qu'est ce que)\b"),
        (0.8, r"\b(t'es|vous etes|il est|elle est) (serieux|serieuse|serieusement|malade|fou|folle|fous)\b"),
        (0.7, r"\b(j'ai (eu )?peur|ca fait peur|il m'a fait peur|j'ai sursaute|jumpscare)\b"),
        (0.6, r"\b(non non non|nan nan nan|impossible)\b"),
        (0.9, r"\b(no way|oh my god|what the (hell|fuck|heck)|are you serious|holy (shit|crap))\b"),
    ]},
    "joie": {"libelle": "fou rire", "role": SOMMET, "motifs": [
        (1.0, r"\b(ha ){2,}ha\b|\b(ah ){2,}ah\b|\b(hahaha|ahahah|hihihi|hahah)\w*\b|\bmdr\b|\bptdr\b"),
        (0.9, r"\b(je suis mort de rire|mort de rire|j'en peux plus|je pleure|c'est trop drole|trop drole|"
              r"(il|elle|t') ?es? trop drole|tu me tues|je suis plie)\b"),
        (0.8, r"\b(je suis (trop |tellement )?(content|heureux|heureuse|ravi|fier)|trop content|trop heureux|"
              r"trop bien|c'est genial|genial|magnifique|parfait|trop beau)\b"),
        (0.9, r"\b(let'?s go+|on l'a fait|on a (reussi|gagne)|j'ai (reussi|gagne)|victoire|bien joue|bravo)\b"),
        (0.6, r"\b(merci (beaucoup|mille fois|infiniment)|je t'aime|t'es (le|la) meilleure?|t'es un boss|"
              r"la classe)\b"),
        (0.8, r"\b(yes+|youpi|yeah+|wow+|waouh|oh yes)\b"),
    ]},
}
FAMILLES_EMOTION = ("colere", "choc", "joie")

_MOTIFS = {nom: [(poids, re.compile(motif)) for poids, motif in f["motifs"]] for nom, f in FAMILLES.items()}

DUREE_EFFET = 10  # secondes pendant lesquelles une expression fait monter la note
FENETRE_DEBIT = 8  # secondes sur lesquelles on mesure la vitesse de parole


def simplifier(texte: str) -> str:
    """Minuscules, sans accents ; ne restent que lettres, chiffres, apostrophes, « ! » et « ? »."""
    texte = texte.lower().replace("’", "'").replace("œ", "oe")
    texte = "".join(c for c in unicodedata.normalize("NFD", texte) if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'!?]+", " ", texte)).strip()


def _abreger(expression: str, longueur: int = 28) -> str:
    """Un long éclat de rire transcrit (« ah ah ah ah... ») tient en quelques mots."""
    return expression if len(expression) <= longueur else expression[:longueur].rsplit(" ", 1)[0] + "…"


def reperer(phrases: list[dict]) -> list[dict]:
    """Expressions trouvées : [{temps, famille, role, poids, expression, phrase, debut_phrase}].

    Une seule par famille et par phrase (la plus forte) : deux motifs qui se recouvrent ne comptent pas double.
    """
    trouvees = []
    for phrase in phrases:
        # Texte reconstruit mot à mot, pour savoir à quel instant chaque caractère est prononcé.
        morceaux, positions, longueur = [], [], 0
        for mot in phrase.get("mots") or [{"debut": phrase["debut"], "texte": phrase["texte"]}]:
            simple = simplifier(mot["texte"])
            if simple:
                positions.append((longueur, mot["debut"]))
                morceaux.append(simple)
                longueur += len(simple) + 1
        texte = " ".join(morceaux)
        for famille, motifs in _MOTIFS.items():
            meilleure = None
            for poids, motif in motifs:
                trouve = motif.search(texte)
                if trouve and (meilleure is None or poids > meilleure[0]):
                    meilleure = (poids, trouve)
            if meilleure:
                poids, trouve = meilleure
                temps = max((t for position, t in positions if position <= trouve.start()), default=phrase["debut"])
                trouvees.append({"temps": temps, "famille": famille, "role": FAMILLES[famille]["role"],
                                 "poids": poids, "expression": _abreger(trouve.group(0).strip()),
                                 "phrase": phrase["texte"], "debut_phrase": phrase["debut"]})
    trouvees.sort(key=lambda e: e["temps"])
    return trouvees


def debit_de_parole(phrases: list[dict], duree: int) -> np.ndarray:
    """Mots par seconde, lissés sur huit secondes."""
    mots = np.zeros(duree)
    for phrase in phrases:
        for mot in phrase.get("mots") or []:
            if 0 <= int(mot["debut"]) < duree:
                mots[int(mot["debut"])] += 1
    return np.convolve(mots, np.ones(FENETRE_DEBIT) / FENETRE_DEBIT, mode="same")


def note_phrases(expressions: list[dict], phrases: list[dict], duree: int) -> np.ndarray:
    """Note de 0 à 1 par seconde : 80 % expressions, 20 % vitesse de parole.

    Une expression forte seule vaut 0,8 ; deux ou trois rapprochées atteignent 1. Son effet dure dix secondes
    en s'atténuant, car ce qu'elle annonce se passe juste après.
    """
    somme = np.zeros(duree)
    effet = np.linspace(1.0, 0.3, DUREE_EFFET)
    for e in (e for e in expressions if e["famille"] not in FAMILLES_EMOTION):
        s = int(e["temps"])
        if 0 <= s < duree:
            n = min(DUREE_EFFET, duree - s)
            somme[s:s + n] += e["poids"] * effet[:n]
    note_expressions = np.clip(0.8 * somme, 0, 1)

    # Un streamer qui parle nettement plus vite que d'habitude est en train de vivre quelque chose.
    debit = debit_de_parole(phrases, duree)
    parle = debit[debit > 0.5]
    if len(parle) > 30:
        bas, haut = np.percentile(parle, 60), np.percentile(parle, 97)
        note_debit = np.clip((debit - bas) / max(haut - bas, 0.3), 0, 1)
    else:
        note_debit = np.zeros(duree)
    return np.clip(0.8 * note_expressions + 0.2 * note_debit, 0, 1)
