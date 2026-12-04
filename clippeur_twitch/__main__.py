"""Ligne de commande : python -m clippeur_twitch <commande>."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from clippeur_twitch import montage, paroles, selection, titres, webcam
from clippeur_twitch.chat import lire_chat
from clippeur_twitch.video import (RACINE, afficher_dans_terminal, format_horodatage, infos_video,
                                   mesurer_volume)


def _trouver_chat(video: Path, donne: str | None) -> Path | None:
    """Le chat donné, sinon un fichier .json du même nom que la vidéo, posé à côté d'elle."""
    if donne:
        chemin = Path(donne)
        if not chemin.is_file():
            sys.exit(f"Fichier de chat introuvable : {chemin}")
        return chemin
    for candidat in (video.with_suffix(".json"), video.with_name(video.stem + "_chat.json")):
        if candidat.is_file():
            return candidat
    return None


def _video(chemin: str) -> Path:
    video = Path(chemin)
    if not video.is_file():
        sys.exit(f"Vidéo introuvable : {video}")
    return video


def _cadre(video: Path, args) -> dict | None:
    choix = getattr(args, "webcam", None)
    if choix == "aucune":
        return None
    if choix:
        return webcam.lire_cadre_manuel(choix)
    cadre = webcam.detecter_webcam(video, afficher_dans_terminal)
    if cadre:
        print(f"Webcam : {cadre['l']}×{cadre['h']} en ({cadre['x']}, {cadre['y']}), {cadre['methode']}, "
              f"visage vu dans {cadre['confiance']:.0%} des images.")
        if cadre["l"] < 200:
            conseil = (" Un replay en 720p ou 1080p donnera un bien meilleur résultat."
                       if infos_video(video)["hauteur"] < 720 else "")
            print(f"  Attention : la webcam ne fait que {cadre['l']} pixels de large. Agrandie à 1080, elle sera "
                  f"un peu floue.{conseil}")
    else:
        print("Aucune webcam trouvée : les clips seront en plein écran sur fond flou.")
    return cadre


def _analyser(video: Path, args, cadre: dict | None) -> dict:
    """Mesure les cinq signaux (ceux qui sont disponibles et demandés) et propose les clips."""
    infos = infos_video(video)
    duree = infos["duree"]
    if infos["hauteur"] < 480:
        print(f"Attention : la vidéo est en {infos['largeur']}×{infos['hauteur']}. L'analyse fonctionne, mais les "
              "clips seront flous : il faut au moins du 720p pour un rendu propre.")
    fichier_chat = _trouver_chat(video, args.chat)
    messages = activite = None
    if fichier_chat:
        messages = lire_chat(fichier_chat, args.decalage_chat)
        activite = selection.analyser_chat(messages, duree)
        print(f"Chat : {len(messages)} messages lus dans {fichier_chat.name}.")
    else:
        print("Pas de chat : sa part de la note est répartie sur les autres signaux.")

    depart = time.monotonic()

    def etape(nom: str) -> None:
        """Affiche le temps pris par l'étape qui vient de finir (rien si elle sortait du cache)."""
        nonlocal depart
        ecoule = time.monotonic() - depart
        if ecoule >= 2:
            print(f"  {nom} : {format_horodatage(ecoule)[3:]}")
        depart = time.monotonic()

    print("Mesure du volume...")
    volume = mesurer_volume(video)
    etape("volume")
    sons = None
    if not args.sans_sons:
        from clippeur_twitch.sons import reconnaitre_sons
        sons = reconnaitre_sons(video, afficher_dans_terminal)
        etape("sons")

    phrases = None
    if not args.sans_paroles:
        phrases = paroles.transcrire_live(video, args.langue, args.modele, afficher_dans_terminal)
        print(f"Paroles : {len(phrases)} phrases transcrites.")
        etape("transcription")
    dialogue = None
    if phrases and not args.sans_dialogue:
        from clippeur_twitch import voix
        phrases = voix.reconnaitre(video, phrases, afficher_dans_terminal)
        autres = sum(p["voix"] == voix.AUTRE for p in phrases)
        reconnues = sum(p["voix"] is not None for p in phrases)
        print(f"Voix : {reconnues - autres} phrases du streamer, {autres} d'autres voix, "
              f"{voix.repliques(phrases)} échanges de répliques.")
        dialogue = voix.note_dialogue(phrases, int(duree))
        etape("voix")

    jeu = None
    if not args.sans_gameplay:
        from clippeur_twitch import gameplay
        mesures = gameplay.mesurer_images(video, cadre, afficher_dans_terminal)
        etape("image du jeu")
        textes = None if args.sans_ocr else gameplay.lire_textes(video, cadre, afficher_dans_terminal)
        etape("texte du jeu")
        if textes is None and not args.sans_ocr:
            print("Texte du jeu non lu (image trop petite ou lecteur de texte absent) : le gameplay est jugé sur "
                  "le mouvement, les coupures et les flashs.")
        jeu = gameplay.note_gameplay(mesures, textes, int(duree))

    # Avec l'IA, on lui soumet deux fois plus de candidats que demandé : c'est elle qui fait le tri final.
    contexte = titres.contexte_du_live(fichier_chat, args.streamer)
    avec_ia = not args.sans_ia and titres.ia_disponible()
    emotion = None
    if not args.sans_emotions:
        from clippeur_twitch import emotions, phrases as tournures
        visage = None
        if cadre and not args.sans_visage:
            visage = emotions.lire_visage(video, cadre, afficher_dans_terminal)
            etape("visage")
        emotion = emotions.analyser(int(duree), visage, tournures.reperer(phrases) if phrases else None, sons,
                                    volume, phrases, dialogue)
        if emotion is not None:
            forts = {nom: int((v >= 0.6).sum()) for nom, v in emotion["types"].items()}
            print("Émotions : " + ", ".join(f"{emotions.LIBELLES[n]} {s} s" for n, s in forts.items())
                  + f" (indices : {', '.join(sorted({emotions.NOMS_INDICES[i] for i in emotion['indices']}))}).")
    analyse = selection.analyser(duree, activite, volume, sons, messages, phrases, jeu,
                                 args.nombre * 2 if avec_ia else args.nombre, args.duree, dialogue, emotion)
    jugements = None
    if avec_ia and analyse["clips"]:
        print(f"Tri et titres par l'IA locale ({len(analyse['clips'])} candidats ; le modèle de 4,7 Go est "
              "téléchargé au premier lancement)...")
        jugements = titres.juger(video, analyse["clips"], contexte, phrases, messages, afficher_dans_terminal)
        etape("tri par l'IA")
        if jugements is None:
            print("  Tri par l'IA impossible : classement par signaux gardé.")
    elif not args.sans_ia:
        print("llama-cpp-python n'est pas installé : pas de tri par l'IA, titres simples.")
    analyse["contexte"], analyse["avec_ia"] = contexte, jugements is not None
    avant = len(analyse["clips"])
    analyse["clips"] = titres.appliquer(analyse["clips"], jugements, contexte, args.nombre, args.interet_minimum)
    if jugements:
        print(f"  {len(analyse['clips'])} clips gardés sur {avant} candidats "
              f"(intérêt minimum {args.interet_minimum}/10).")
    total = sum(selection.POIDS[n] for n in analyse["notes"])
    signaux = ", ".join(f"{nom} {selection.POIDS[nom] / total:.0%}" for nom in analyse["notes"])
    print(f"Signaux utilisés : {signaux}. {len(analyse['expressions'])} tournures de phrases, "
          f"{len(analyse['evenements'])} événements dans le jeu.")
    return analyse


def _afficher(clips: list[dict]) -> None:
    if not clips:
        print("Aucun moment ne ressort assez du reste.")
    for c in clips:
        interet = f"  intérêt {c['interet']}/10" if "interet" in c else ""
        print(f"  {c['numero']:2d}. {format_horodatage(c['debut'])} → {format_horodatage(c['fin'])}  "
              f"note {c['note']:.2f}{interet}  [{c['type']}]  {c['raison']}")
        print(f"      Titre : {c['titre_affiche']}")
        if c.get("pourquoi"):
            print(f"      Avis de l'IA : {c['pourquoi']}")
        if c["accroche"]:
            print(f"      « {c['accroche']} »")


def _rapport(video: Path, analyse: dict, fichiers: list[dict] | None = None) -> None:
    from clippeur_twitch import rapport
    chemin = rapport.ecrire(video, analyse, montage.dossier_de_sortie(video) / "rapport.html", fichiers)
    print(f"Rapport des signaux : {chemin}")


def commande_webcam(args) -> None:
    video = _video(args.video)
    cadre = webcam.lire_cadre_manuel(args.webcam) if args.webcam else webcam.detecter_webcam(
        video, afficher_dans_terminal, forcer=True)
    if not cadre:
        sys.exit("Aucune webcam trouvée. Le cadre peut être donné à la main : --webcam x,y,largeur,hauteur")
    print(f"Webcam : --webcam {cadre['x']},{cadre['y']},{cadre['l']},{cadre['h']}  ({cadre['methode']})")
    apercu = montage.dossier_de_sortie(video) / "webcam.jpg"
    webcam.enregistrer_apercu(video, cadre, apercu)
    print(f"Image de contrôle : {apercu}")


def commande_analyser(args) -> None:
    video = _video(args.video)
    analyse = _analyser(video, args, _cadre(video, args))
    _afficher(analyse["clips"])
    _rapport(video, analyse)


def commande_clipper(args) -> list[dict] | None:
    video = _video(args.video)
    cadre = _cadre(video, args)
    analyse = _analyser(video, args, cadre)
    _afficher(analyse["clips"])
    fichiers = None
    if analyse["clips"]:
        from clippeur_twitch import publication
        for clip in analyse["clips"]:
            clip["legende"] = publication.legende(video, clip, analyse["contexte"], analyse["avec_ia"])
        sous_titres = None if args.sans_sous_titres else {"langue": args.langue, "modele": args.modele}
        fichiers = montage.exporter(video, analyse["clips"], cadre, afficher_dans_terminal, args.part_webcam,
                                    args.centre_jeu, sous_titres, None if args.sans_titre else args.duree_titre,
                                    not args.sans_accroche, not args.sans_coupes)
        # La légende à côté de chaque clip : en brouillon, TikTok ne la reçoit pas, il faut la coller.
        dossier = montage.dossier_de_sortie(video)
        for fait in fichiers:
            (dossier / fait["fichier"]).with_suffix(".txt").write_text(fait["legende"]["texte"] + "\n", encoding="utf-8")
    _rapport(video, analyse, fichiers)
    return fichiers


def _twitchdownloader() -> str:
    """Chemin de TwitchDownloaderCLI : dans le PATH, à la racine du projet, ou dans outils/TwitchDownloaderCLI/."""
    candidats = [RACINE / "outils" / "TwitchDownloaderCLI" / "TwitchDownloaderCLI.exe", RACINE / "TwitchDownloaderCLI.exe"]
    trouve = shutil.which("TwitchDownloaderCLI") or next((str(c) for c in candidats if c.is_file()), None)
    if not trouve:
        sys.exit("TwitchDownloaderCLI est introuvable. Le télécharger sur "
                 "https://github.com/lay295/TwitchDownloader/releases et le décompresser dans "
                 "outils\\TwitchDownloaderCLI\\.")
    return trouve


def commande_telecharger(args) -> None:
    video, chat = telecharger(args.id, args.debut, args.fin, args.qualite)
    print(f"Replay : {video}\nChat : {chat}")


def telecharger(identifiant: str, debut: str | None = None, fin: str | None = None,
                qualite: str | None = None) -> tuple[Path, Path]:
    """Télécharge le chat puis la vidéo d'un replay dans replays/ ; renvoie leurs chemins."""
    outil = _twitchdownloader()
    numero = re.search(r"(\d{6,})", identifiant)
    if not numero:
        raise ValueError("Numéro de replay attendu : twitch.tv/videos/<numéro>, ou l'adresse complète.")
    numero = numero.group(1)
    dossier = RACINE / "replays"
    dossier.mkdir(exist_ok=True)
    # Un passage seulement : le nom du fichier le dit, pour ne pas le confondre avec le replay entier.
    def court(instant: str | None, defaut: str) -> str:
        return re.sub(r"[^\w]", "", (instant or defaut).replace(":", "h", 1).replace(":", "m"))

    suffixe = f"_{court(debut, 'debut')}-{court(fin, 'fin')}" if (debut or fin) else ""
    video, chat = dossier / f"{numero}{suffixe}.mp4", dossier / f"{numero}{suffixe}.json"
    passage = (["-b", debut] if debut else []) + (["-e", fin] if fin else [])
    qualite = ["-q", qualite] if qualite else []  # sans précision : la meilleure qualité disponible
    commun = ["--collision", "Overwrite", "--banner", "false"]
    # Le chat d'abord : il est petit, et un replay sans chat se remarque tout de suite.
    subprocess.run([outil, "chatdownload", "--id", numero, *passage, "-o", str(chat), *commun], check=True)
    subprocess.run([outil, "videodownload", "--id", numero, *passage, *qualite, "-o", str(video), *commun], check=True)
    return video, chat


def commande_tiktok_connexion(args) -> None:
    from clippeur_twitch import tiktok
    tiktok.connecter()


def commande_publier(args) -> None:
    from clippeur_twitch import tiktok
    fichier = Path(args.fichier)
    if not fichier.is_file():
        sys.exit(f"Fichier introuvable : {fichier}")
    mode = (f"publication directe ({args.confidentialite})" if args.direct
            else "brouillon dans la boîte de réception TikTok")
    if not args.oui and input(f"Envoyer {fichier.name} sur TikTok, {mode} ? [o/N] ").strip().lower() != "o":
        sys.exit("Annulé.")
    identifiant = tiktok.envoyer(fichier, args.titre, args.direct, args.confidentialite, afficher_dans_terminal)
    print(f"Envoyé. Identifiant : {identifiant}\nÉtat : {json.dumps(tiktok.etat(identifiant), ensure_ascii=False)}")


def _dossier_des_clips(cible: str) -> Path:
    """Le dossier des clips : donné tel quel, ou celui d'une vidéo déjà clippée."""
    chemin = Path(cible)
    if chemin.is_dir():
        return chemin
    if chemin.is_file():
        return montage.dossier_de_sortie(chemin)
    sys.exit(f"Ni dossier ni vidéo : {chemin}")


def commande_envoyer(args) -> None:
    from clippeur_twitch import publication, tiktok
    if not tiktok.FICHIER_JETONS.is_file():
        sys.exit("Aucun compte TikTok connecté : lancer d'abord « python -m clippeur_twitch tiktok-connexion ».")
    dossier = _dossier_des_clips(args.cible)
    restants = publication.a_envoyer(publication.lire_recapitulatif(dossier))[:args.max]
    if not restants:
        print("Tous les clips de ce dossier ont déjà été envoyés.")
        return
    mode = (f"publication directe ({args.confidentialite})" if args.direct
            else "brouillons dans la boîte de réception TikTok")
    print(f"{len(restants)} clips à envoyer en {mode} :")
    for clip in restants:
        print(f"  - {clip['fichier']}  ({clip.get('titre_affiche', '')})")
    if not args.oui and input("Envoyer ? [o/N] ").strip().lower() != "o":
        sys.exit("Annulé.")
    faits = publication.envoyer_dossier(dossier, args.direct, args.confidentialite, args.max, afficher_dans_terminal)
    print(f"{len(faits)} clips envoyés.")
    if not args.direct and faits:
        print("Dans l'application TikTok : ouvrir la boîte de réception, puis coller la légende du fichier .txt "
              f"posé à côté de chaque clip, dans {dossier}.")
    if faits:
        print(f"État du dernier envoi : {json.dumps(tiktok.etat(faits[-1]['envoi']['identifiant']), ensure_ascii=False)}")


def commande_automatique(args) -> None:
    from clippeur_twitch import automatique
    chaines = automatique.chaines_suivies(args.chaines)
    if not chaines:
        sys.exit("Donner le nom d'une chaîne Twitch, par exemple : automatique vlad_cka")
    for chaine in chaines:
        _traiter_chaine(chaine, args)


def _traiter_chaine(chaine: str, args) -> None:
    from clippeur_twitch import automatique, publication, tiktok
    print(f"=== {time.strftime('%Y-%m-%d %H:%M')} : chaîne {chaine}")
    try:
        lives = automatique.derniers_lives(chaine)
    except RuntimeError as erreur:  # chaîne inconnue, pas de réseau : on passe à la suivante
        print(erreur)
        return
    if not lives:
        print("Aucun replay sur cette chaîne (ou replays réservés aux abonnés).")
        return
    en_cours = automatique.en_direct(chaine)
    etat = automatique.lire_etat()
    a_faire = automatique.lives_a_traiter(lives, etat, en_cours, args.lives)
    if en_cours:
        print("La chaîne est en direct : son dernier replay sera traité une fois le live fini.")
    if not a_faire:
        print("Aucun nouveau live à traiter.")
        return
    envoi_possible = args.envoyer and tiktok.FICHIER_JETONS.is_file()
    if args.envoyer and not envoi_possible:
        print("Aucun compte TikTok connecté (« tiktok-connexion ») : les clips sont faits, mais pas envoyés.")
    for live in a_faire:
        print(f"--- Live {live['numero']} : {live['titre']} ({format_horodatage(live['duree'])})")
        try:
            video, _ = telecharger(live["numero"], qualite=args.qualite)
            options = ["clipper", str(video), "--nombre", str(args.nombre), "--duree", str(args.duree)]
            fichiers = construire_parseur().parse_args(options + ([] if args.avec_ocr else ["--sans-ocr"]))
            fichiers = commande_clipper(fichiers) or []
            envoyes = []
            if envoi_possible and fichiers:
                envoyes = publication.envoyer_dossier(montage.dossier_de_sortie(video), suivi=afficher_dans_terminal)
                print(f"{len(envoyes)} clips envoyés en brouillon sur TikTok.")
            print(f"Clips : {montage.dossier_de_sortie(video)}")
            if args.supprimer_replay:
                video.unlink(missing_ok=True)
            automatique.noter(etat, live["numero"], {"titre": live["titre"], "clips": len(fichiers),
                                                    "envoyes": len(envoyes)})
        except Exception as erreur:  # un live raté ne doit pas empêcher les suivants, ni les nuits suivantes
            precedent = etat["traites"].get(live["numero"], {})
            automatique.noter(etat, live["numero"], {"titre": live["titre"], "echecs": precedent.get("echecs", 0) + 1,
                                                    "erreur": f"{type(erreur).__name__} : {erreur}"[:300]})
            print(f"Échec sur ce live ({type(erreur).__name__} : {erreur}) : il sera retenté la prochaine fois.")


def main() -> None:
    # Le terminal Windows n'est pas en UTF-8 par défaut : sans cela, « → » ou une émote arrêtent le programme.
    for flux in (sys.stdout, sys.stderr):
        flux.reconfigure(encoding="utf-8", errors="replace")
    args = construire_parseur().parse_args()
    try:
        args.fonction(args)
    except (ValueError, RuntimeError) as erreur:
        sys.exit(str(erreur))
    except Exception as erreur:
        if type(erreur).__name__ == "ErreurTikTok":
            sys.exit(str(erreur))
        raise


def construire_parseur() -> argparse.ArgumentParser:
    parseur = argparse.ArgumentParser(prog="clippeur_twitch", description=__doc__)
    commandes = parseur.add_subparsers(dest="commande", required=True)

    def options_analyse(p):
        p.add_argument("video")
        p.add_argument("--chat", help="fichier du chat (par défaut : le .json du même nom que la vidéo)")
        p.add_argument("--decalage-chat", type=float, default=0.0,
                       help="secondes à retirer aux horodatages du chat si la vidéo commence après le début du live")
        p.add_argument("--nombre", type=int, default=10, help="nombre de clips (10 par défaut)")
        p.add_argument("--duree", type=int, default=selection.DUREE_PAR_DEFAUT, choices=selection.DUREES,
                       help="durée minimale d'un clip en secondes (60 par défaut)")
        p.add_argument("--langue", default=paroles.LANGUE_PAR_DEFAUT, help="langue parlée dans le live (fr par défaut)")
        p.add_argument("--modele", default=paroles.MODELE_PAR_DEFAUT, choices=paroles.MODELES,
                       help="modèle Whisper : plus gros = moins de fautes, mais plus lent")
        p.add_argument("--webcam", help="x,y,largeur,hauteur, ou « aucune » pour un plein écran sur fond flou")
        p.add_argument("--streamer", help="nom du streamer (par défaut : lu dans le fichier du chat)")
        p.add_argument("--sans-ia", action="store_true", help="ne pas faire trier et titrer les clips par l'IA")
        p.add_argument("--interet-minimum", type=int, default=titres.INTERET_MINIMUM,
                       help="note d'intérêt sur 10 en dessous de laquelle l'IA écarte un clip (5 par défaut)")
        p.add_argument("--sans-emotions", action="store_true",
                       help="ne pas chercher les disputes, chocs et fous rires")
        p.add_argument("--sans-visage", action="store_true",
                       help="ne pas lire l'expression du visage dans la webcam (plus rapide)")
        p.add_argument("--sans-dialogue", action="store_true",
                       help="ne pas reconnaître les voix (pas de repérage des scènes de dialogue)")
        p.add_argument("--sans-paroles", action="store_true", help="ne pas transcrire le live (pas de tournures de phrases)")
        p.add_argument("--sans-gameplay", action="store_true", help="ne pas analyser l'image du jeu")
        p.add_argument("--sans-ocr", action="store_true", help="ne pas lire le texte affiché par le jeu (plus rapide)")
        p.add_argument("--sans-sons", action="store_true", help="ne pas reconnaître les rires et les cris (plus rapide)")

    p = commandes.add_parser("telecharger", help="télécharger un replay et son chat (TwitchDownloaderCLI)")
    p.add_argument("id", help="numéro ou adresse du replay : twitch.tv/videos/<numéro>")
    p.add_argument("--qualite", help="par exemple 720p60 (par défaut : la meilleure disponible)")
    p.add_argument("--debut", help="ne télécharger qu'à partir de cet instant, par exemple 01:30:00")
    p.add_argument("--fin", help="ne télécharger que jusqu'à cet instant, par exemple 02:00:00")
    p.set_defaults(fonction=commande_telecharger)

    p = commandes.add_parser("webcam", help="repérer la webcam et enregistrer une image de contrôle")
    p.add_argument("video")
    p.add_argument("--webcam", help="x,y,largeur,hauteur pour vérifier un cadre donné à la main")
    p.set_defaults(fonction=commande_webcam)

    p = commandes.add_parser("analyser", help="lister les moments forts sans rien exporter")
    options_analyse(p)
    p.set_defaults(fonction=commande_analyser)

    p = commandes.add_parser("clipper", help="exporter les clips verticaux")
    options_analyse(p)
    p.add_argument("--part-webcam", type=float, default=montage.PART_WEBCAM, help="part de la hauteur (0,33 par défaut)")
    p.add_argument("--centre-jeu", type=float, default=0.5, help="partie du jeu gardée : 0 = gauche, 1 = droite")
    p.add_argument("--sans-sous-titres", action="store_true", help="ne pas incruster les paroles")
    p.add_argument("--sans-titre", action="store_true", help="ne pas afficher le titre au début du clip")
    p.add_argument("--sans-coupes", action="store_true",
                   help="ne pas retirer les blancs des clips")
    p.add_argument("--sans-accroche", action="store_true",
                   help="ne pas ouvrir le clip sur ses deux ou trois secondes les plus fortes")
    p.add_argument("--duree-titre", type=float, default=5.0,
                   help="secondes d'affichage du titre (5 par défaut ; 0 = pendant tout le clip)")
    p.set_defaults(fonction=commande_clipper)

    p = commandes.add_parser("tiktok-connexion", help="autoriser l'application sur son compte TikTok")
    p.set_defaults(fonction=commande_tiktok_connexion)

    p = commandes.add_parser("publier", help="envoyer un clip sur TikTok")
    p.add_argument("fichier")
    p.add_argument("--titre", default="", help="description et hashtags (publication directe)")
    p.add_argument("--direct", action="store_true", help="publier tout de suite au lieu d'envoyer un brouillon")
    p.add_argument("--confidentialite", default="SELF_ONLY", help="SELF_ONLY (privé, par défaut) ou PUBLIC_TO_EVERYONE...")
    p.add_argument("--oui", action="store_true", help="ne pas demander de confirmation")
    p.set_defaults(fonction=commande_publier)

    p = commandes.add_parser("envoyer", help="envoyer sur TikTok tous les clips d'un live pas encore envoyés")
    p.add_argument("cible", help="la vidéo du live, ou son dossier dans output\\")
    p.add_argument("--direct", action="store_true",
                   help="publier tout de suite au lieu d'envoyer en brouillon (privé tant que l'application "
                        "n'est pas validée par TikTok)")
    p.add_argument("--confidentialite", default="SELF_ONLY", help="avec --direct : SELF_ONLY (privé, par défaut)...")
    p.add_argument("--max", type=int, help="nombre de clips au plus")
    p.add_argument("--oui", action="store_true", help="ne pas demander de confirmation")
    p.set_defaults(fonction=commande_envoyer)

    p = commandes.add_parser("automatique",
                             help="dernier live terminé d'une chaîne : téléchargement, clips, envoi en brouillon")
    p.add_argument("chaines", nargs="*",
                   help="nom d'une ou plusieurs chaînes Twitch (par exemple vlad_cka) ; sans nom : celles de la "
                        "dernière fois")
    p.add_argument("--envoyer", action="store_true", help="envoyer les clips en brouillon sur TikTok")
    p.add_argument("--lives", type=int, default=1, help="nombre de lives traités au plus par lancement (1)")
    p.add_argument("--nombre", type=int, default=5, help="clips par live (5)")
    p.add_argument("--duree", type=int, default=selection.DUREE_PAR_DEFAUT, choices=selection.DUREES,
                   help="durée minimale d'un clip en secondes (60)")
    p.add_argument("--qualite", default="1080p60", help="qualité du téléchargement (1080p60)")
    p.add_argument("--avec-ocr", action="store_true",
                   help="lire le texte du jeu (une demi-heure de plus par live de trois heures)")
    p.add_argument("--supprimer-replay", action="store_true",
                   help="effacer la vidéo du live une fois clippée (environ 3 Go par heure en 1080p60)")
    p.set_defaults(fonction=commande_automatique)
    return parseur


if __name__ == "__main__":
    main()
