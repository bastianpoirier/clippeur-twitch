"""Montage vertical 1080×1920 : la webcam en haut, le jeu en dessous, puis export en MP4."""

import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

from clippeur_twitch.video import DOSSIER_SORTIE, Suivi, format_horodatage, infos_video, nom_de_fichier

LARGEUR, HAUTEUR = 1080, 1920
PART_WEBCAM = 1 / 3  # part de la hauteur donnée à la webcam
CIBLE_SON = -14.0  # LUFS, niveau visé par TikTok
CRETE_MAXIMALE = -2.0  # dBFS, sous le −1,5 dBTP habituel : marge pour l'encodage AAC
GAIN_MAXIMUM = 20.0  # dB : un clip presque muet n'est pas poussé jusqu'au souffle
NORMALISATION_SON = f"loudnorm=I={CIBLE_SON:g}:TP=-1.5:LRA=11"  # sert seulement à mesurer
FONDU_SON = 0.08  # secondes
FONDU_COUPE = 0.03  # secondes, à chaque raccord entre deux plans
ECHELLE = "flags=lanczos"
NETTETE = "unsharp=5:5:0.5:5:5:0.0"


def _pair(valeur: float) -> int:
    return max(2, int(round(valeur / 2)) * 2)


def hauteur_webcam(part_webcam: float = PART_WEBCAM) -> int:
    return _pair(HAUTEUR * min(max(part_webcam, 0.2), 0.6))


def recadrer_webcam(cadre: dict, rapport: float) -> tuple[int, int, int, int]:
    """Plus grande zone du cadre de la webcam qui a le bon rapport largeur/hauteur, centrée sur le visage.

    L'image n'est jamais déformée : on coupe ce qui dépasse, à gauche et à droite ou en haut et en bas.
    """
    # Marge de 1,5 % : la bordure dessinée autour de la webcam reste en dehors de l'image.
    marge = max(2, round(cadre["l"] * 0.015))
    x, y, l, h = cadre["x"] + marge, cadre["y"] + marge, cadre["l"] - 2 * marge, cadre["h"] - 2 * marge
    visage = cadre.get("visage")
    cx = visage["x"] + visage["l"] / 2 if visage else x + l / 2
    cy = visage["y"] + visage["h"] / 2 if visage else y + h * 0.45
    if l / h > rapport:  # trop large
        nl = h * rapport
        x = min(max(x, cx - nl / 2), x + l - nl)
        l = nl
    else:  # trop haute : le visage reste un peu au-dessus du milieu
        nh = l / rapport
        y = min(max(y, cy - 0.45 * nh), y + h - nh)
        h = nh
    # Arrondi au nombre pair inférieur : la zone ne dépasse jamais du cadre.
    return int(x), int(y), max(2, int(l) // 2 * 2), max(2, int(h) // 2 * 2)


def recadrer_jeu(largeur: int, hauteur: int, rapport: float, centre: float = 0.5) -> tuple[int, int, int, int]:
    """Bande du jeu au bon rapport, sur toute la hauteur de l'image. `centre` : 0 = à gauche, 1 = à droite."""
    if largeur / hauteur > rapport:
        l, h = _pair(hauteur * rapport), hauteur
    else:
        l, h = largeur, _pair(largeur / rapport)
    l, h = min(l, largeur // 2 * 2), min(h, hauteur // 2 * 2)
    return int((largeur - l) * min(max(centre, 0), 1)), int((hauteur - h) / 2), l, h


def filtre_video(largeur: int, hauteur: int, cadre: dict | None, part_webcam: float = PART_WEBCAM,
                 centre_jeu: float = 0.5) -> str:
    """Filtre FFmpeg de l'image. Sans webcam : la vidéo entière posée sur un fond flou."""
    L, H = LARGEUR, HAUTEUR
    if cadre is None:
        pl, ph = _pair(L / 8), _pair(H / 8)
        return (f"split=2[fond][avant];"
                f"[fond]scale={pl}:{ph}:force_original_aspect_ratio=increase,crop={pl}:{ph},boxblur=6:2,"
                f"scale={L}:{H}[flou];"
                f"[avant]scale={L}:-2:{ECHELLE}[net];[flou][net]overlay=(W-w)/2:(H-h)/2")
    h_cam = hauteur_webcam(part_webcam)
    h_jeu = H - h_cam
    cx, cy, cl, ch = recadrer_webcam(cadre, L / h_cam)
    jx, jy, jl, jh = recadrer_jeu(largeur, hauteur, L / h_jeu, centre_jeu)
    # Une webcam occupe souvent un quart de l'écran : agrandie deux à trois fois, elle devient molle.
    # Un renforcement de la netteté, sur la luminosité seulement, compense sans créer de halos.
    nettete = f",{NETTETE}" if L / cl > 1.3 else ""
    return (f"split=2[a][b];"
            f"[a]crop={cl}:{ch}:{cx}:{cy},scale={L}:{h_cam}:{ECHELLE}{nettete},setsar=1[cam];"
            f"[b]crop={jl}:{jh}:{jx}:{jy},scale={L}:{h_jeu}:{ECHELLE},setsar=1[jeu];"
            f"[cam][jeu]vstack=inputs=2")


def mesurer_son(video: Path, debut: float, fin: float,
                 morceaux: list[tuple[float, float]] | None = None) -> dict | None:
    """Premier passage : niveau sonore réel du clip, pour le régler ensuite sans écraser sa dynamique.

    `morceaux` : passages réellement montés (accroche puis plans gardés) ; on mesure alors exactement ce
    qu'on entendra, sans les blancs coupés qui feraient croire le clip plus calme qu'il n'est.
    """
    morceaux = morceaux or [(debut, fin)]
    entrees = []
    for a, b in morceaux:
        entrees += ["-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(video)]
    assemblage = ("".join(f"[{i}:a:0]" for i in range(len(morceaux))) + f"concat=n={len(morceaux)}:v=0:a=1,"
                  if len(morceaux) > 1 else "[0:a:0]")
    resultat = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", *entrees,
         "-filter_complex", f"{assemblage}{NORMALISATION_SON}:print_format=json", "-vn", "-f", "null", "-"],
        capture_output=True, text=True, errors="replace")
    blocs = re.findall(r'\{[^{}]*"input_i"[^{}]*\}', resultat.stderr)
    if resultat.returncode != 0 or not blocs:
        return None
    try:
        mesure = json.loads(blocs[-1])
        champs = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
        if not all(math.isfinite(float(mesure[c])) for c in champs):
            return None  # clip muet : rien à mesurer
    except (KeyError, ValueError):
        return None
    return mesure


def filtre_son(mesure: dict | None, duree: float) -> str:
    """Volume ramené à −14 LUFS, avec un fondu très court aux deux bouts pour éviter un « clac » à la coupe.

    Le gain est fixe sur tout le clip, calculé sur la mesure du premier passage ; les crêtes qui
    dépasseraient sont rabotées par un limiteur. On n'utilise pas loudnorm pour appliquer le gain : dès que
    ses crêtes l'en empêchent (le cas de presque tous les lives, calmes avec des cris), il passe en mode
    dynamique, qui travaille sur une fenêtre de 3 s et déforme le son des trois premières secondes du clip.
    """
    fondus = f"afade=t=in:d={FONDU_SON},afade=t=out:st={max(0.0, duree - FONDU_SON):.3f}:d={FONDU_SON}"
    if not mesure:
        return fondus  # clip muet ou mesure impossible : le son est laissé tel quel
    gain = min(max(CIBLE_SON - float(mesure["input_i"]), -20.0), GAIN_MAXIMUM)
    # Retard du limiteur compensé (latency) : le son reste calé sur l'image.
    return (f"volume={gain:.2f}dB,alimiter=limit={10 ** (CRETE_MAXIMALE / 20):.4f}:attack=5:release=80"
            f":level=false:latency=true,{fondus}")


def commande(video: Path, debut: float, fin: float, cadre: dict | None, destination: Path,
             part_webcam: float = PART_WEBCAM, centre_jeu: float = 0.5, sous_titres: str | None = None,
             mesure_son: dict | None = None, accroche: dict | None = None,
             plans: list[tuple[float, float]] | None = None) -> list[str]:
    """Commande FFmpeg d'un clip. `sous_titres` : nom d'un fichier .ass du dossier où FFmpeg est lancé.

    `accroche` : {debut, fin} d'un moment fort joué en ouverture, avant le clip lui-même.
    `plans` : passages du live gardés, joués bout à bout (les blancs entre eux sont coupés) ; par défaut,
    le clip entier.
    """
    infos = infos_video(video)
    filtre = filtre_video(infos["largeur"], infos["hauteur"], cadre, part_webcam, centre_jeu)
    if sous_titres:
        filtre += f",ass={sous_titres}"
    # Le rythme d'origine est gardé (un jeu en 60 images par seconde reste fluide), sans dépasser 60.
    ips = min(infos["ips"], 60) if infos["ips"] >= 10 else 30
    source = str(video.resolve())
    # Autant de lectures du même fichier que de plans, mises bout à bout avant la mise en forme :
    # l'accroche d'abord, puis le clip sans ses blancs.
    morceaux = ([(accroche["debut"], accroche["fin"])] if accroche else []) + list(plans or [(debut, fin)])
    entrees, total = [], 0.0
    for a, b in morceaux:
        entrees += ["-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", source]
        total += b - a
    if len(morceaux) == 1:
        assemblage = "[0:v:0]null[brut_v];[0:a:0]anull[brut_a];"
    else:
        # Un fondu de trois centièmes de seconde à chaque raccord : pas de « clac » dans le son.
        assemblage = "".join(
            f"[{i}:a:0]afade=t=in:d={FONDU_COUPE},afade=t=out:st={max(0.0, b - a - FONDU_COUPE):.3f}"
            f":d={FONDU_COUPE}[s{i}];" for i, (a, b) in enumerate(morceaux))
        assemblage += ("".join(f"[{i}:v:0][s{i}]" for i in range(len(morceaux)))
                       + f"concat=n={len(morceaux)}:v=1:a=1[brut_v][brut_a];")
    return ["ffmpeg", "-v", "error", "-nostats", "-y",
            # Conversions de taille et de couleur faites avec précision, sans adoucir l'image.
            "-sws_flags", "lanczos+accurate_rnd+full_chroma_int",
            *entrees, "-filter_complex", f"{assemblage}[brut_v]{filtre},fps={ips:.3f},format=yuv420p[v];"
                                         f"[brut_a]{filtre_son(mesure_son, total)}[a]",
            # Ni chapitres ni piste de données : un replay Twitch porte un chapitre (le nom du jeu) qui court
            # jusqu'à la fin du live, et le lecteur afficherait alors une demi-heure pour un clip d'une minute.
            "-map", "[v]", "-map", "[a]", "-sn", "-dn", "-map_chapters", "-1", "-map_metadata", "-1",
            # CRF 18 : image quasiment identique à la source. TikTok réencode tout ce qu'il reçoit :
            # plus le fichier envoyé est propre, moins ce second passage l'abîme. Le réglage « medium »
            # encode deux fois plus vite que « slow » pour une différence invisible à ce niveau de qualité.
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-maxrate", "16M", "-bufsize", "32M",
            "-profile:v", "high", "-g", str(round(ips * 2)),
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:a", "aac", "-ar", "48000", "-b:a", "256k",
            "-movflags", "+faststart", "-progress", "pipe:1", str(destination.resolve())]


def _lancer(cmd: list[str], duree: float, suivi_clip=None, dossier: Path | None = None) -> None:
    # Erreurs dans un fichier temporaire : un tuyau non lu pourrait se remplir et bloquer FFmpeg.
    with tempfile.TemporaryFile("w+", errors="replace") as erreurs:
        processus = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=erreurs, text=True, errors="replace",
                                     cwd=dossier)
        for ligne in processus.stdout:
            if suivi_clip and ligne.startswith("out_time_us=") and ligne.strip() != "out_time_us=N/A":
                suivi_clip(min(1.0, int(ligne.split("=")[1]) / 1_000_000 / duree))
        if processus.wait() != 0:
            erreurs.seek(0)
            raise RuntimeError("FFmpeg a échoué : " + erreurs.read()[-1500:])


def dossier_de_sortie(video: Path) -> Path:
    return DOSSIER_SORTIE / nom_de_fichier(video.stem, 60)


def mots_avec_accroche(mots_accroche: list[dict], mots_clip: list[dict], duree_accroche: float) -> list[dict]:
    """Mots de l'accroche puis ceux du clip, décalés de la durée de l'accroche : les sous-titres restent calés.

    Le premier mot du clip porte « coupure » : aucun sous-titre de l'accroche ne déborde sur le changement de plan.
    """
    avant = [m | {"fin": min(m["fin"], duree_accroche)} for m in mots_accroche if m["debut"] < duree_accroche]
    apres = [m | {"debut": round(m["debut"] + duree_accroche, 2), "fin": round(m["fin"] + duree_accroche, 2)}
             for m in mots_clip]
    if apres:
        apres[0] = apres[0] | {"coupure": True}
    return avant + apres


def exporter(video: Path, clips: list[dict], cadre: dict | None, suivi: Suivi, part_webcam: float = PART_WEBCAM,
             centre_jeu: float = 0.5, sous_titres: dict | None = None, duree_titre: float | None = 5.0,
             avec_accroche: bool = True, avec_coupes: bool = True) -> list[dict]:
    """Exporte les clips dans output/<vidéo>/ avec un récapitulatif clips.json.

    `sous_titres` : {"langue": "fr", "modele": "small"} pour incruster les paroles, None pour s'en passer.
    `duree_titre` : secondes pendant lesquelles le titre du clip (`titre_affiche`) reste à l'écran ; 0 = tout
    le clip ; None = pas de titre.
    `avec_coupes` : retirer les blancs du clip, et le prolonger d'autant (voir coupes.py).
    """
    dossier = dossier_de_sortie(video)
    dossier.mkdir(parents=True, exist_ok=True)
    base = nom_de_fichier(video.stem, 30)
    # Sous-titres posés juste sous la webcam, en haut du jeu : ni le visage ni le centre de l'action ne sont cachés.
    y_texte = hauteur_webcam(part_webcam) + 120 if cadre else round(HAUTEUR * 0.74)
    # Titre : son bord bas est posé sur la jointure webcam/jeu. Il recouvre le torse du streamer, pas son
    # visage, et laisse les sous-titres libres juste en dessous.
    y_titre = hauteur_webcam(part_webcam) + 20 if cadre else round(HAUTEUR * 0.22)
    faits = []
    duree_video = infos_video(video)["duree"]
    for rang, clip in enumerate(clips):
        nom = f"{base}_{clip['numero']:02d}_{nom_de_fichier(clip['titre'])}.mp4"
        accroche = clip.get("accroche_visuelle") if avec_accroche else None
        duree_accroche = accroche["fin"] - accroche["debut"] if accroche else 0.0

        def suivi_clip(avancement: float, rang: int = rang) -> None:
            suivi(f"Export du clip {rang + 1}/{len(clips)}", (rang + avancement) / len(clips) * 100)

        paroles, fichier_ass, mots = "", None, []
        plans, retire = [(clip["debut"], clip["fin"])], 0.0
        titre = clip.get("titre_affiche") if duree_titre is not None else None
        temporaire = dossier / (nom + ".tmp.mp4")
        with tempfile.TemporaryDirectory() as travail:
            if sous_titres:
                from clippeur_twitch import coupes, paroles as pa, sous_titres as st
                suivi(f"Clip {rang + 1}/{len(clips)} : transcription des paroles...", None)

                def transcrire(a: float, b: float) -> list[dict]:
                    return st.transcrire_clip(video, a, b, sous_titres["langue"], sous_titres["modele"])

                # Le clip s'ouvre sur un début de phrase, jamais sur la fin d'une réplique entamée.
                autour = max(0.0, clip["debut"] - 10.0)
                mots_autour = [m | {"debut": m["debut"] + autour, "fin": m["fin"] + autour}
                               for m in transcrire(autour, clip["debut"] + 10.0)]
                nouveau_debut = coupes.caler_debut(clip["debut"], mots_autour)
                if nouveau_debut != clip["debut"]:
                    clip = clip | {"debut": nouveau_debut, "fin": max(clip["fin"], nouveau_debut + 20.0)}
                if avec_coupes:
                    # Le clip ne déborde ni sur la fin du live ni sur un autre clip.
                    limite = min([duree_video] + [c["debut"] for c in clips if c["debut"] >= clip["fin"]])
                    prepare = coupes.preparer(video, clip, limite, transcrire, pa.lire_son, pa.FREQUENCE_SON)
                    clip = clip | {"fin": prepare["fin"]}
                    plans, mots, retire = prepare["plans"], prepare["mots"], prepare["retire"]
                else:
                    mots = transcrire(clip["debut"], clip["fin"])
                paroles = " ".join(m["texte"] for m in mots)
                if accroche:
                    # L'accroche commence et finit sur des phrases entières : coupée au milieu d'une
                    # réplique, elle sonne comme un bug au lancement du clip.
                    autour = accroche["debut"] - 8.0
                    mots_autour = [m | {"debut": m["debut"] + autour, "fin": m["fin"] + autour}
                                   for m in transcrire(autour, accroche["fin"] + 8.0)]
                    accroche = coupes.caler_accroche(accroche, mots_autour)
                    duree_accroche = accroche["fin"] - accroche["debut"]
                    clip = clip | {"accroche_visuelle": accroche}
                # Les mots suivent le montage : l'accroche d'abord, puis les plans gardés, bout à bout.
                morceaux = ([(accroche["debut"], accroche["fin"])] if accroche else []) + plans
                mots = coupes.mots_montes(mots, [(a - clip["debut"], b - clip["debut"]) for a, b in morceaux])
            duree = duree_accroche + sum(b - a for a, b in plans)
            # Fichier au nom simple, dans le dossier où FFmpeg est lancé : son filtre « ass » ne supporte
            # ni les deux-points d'un chemin Windows ni les accents sans échappements fragiles.
            if mots or titre:
                from clippeur_twitch import sous_titres as st
                if st.ecrire_ass(mots, Path(travail) / "st.ass", LARGEUR, HAUTEUR, y_texte, titre,
                                 duree_titre or 0.0, y_titre, duree):
                    fichier_ass = "st.ass"
            mesure = mesurer_son(video, clip["debut"], clip["fin"],
                                 ([(accroche["debut"], accroche["fin"])] if accroche else []) + plans)
            _lancer(commande(video, clip["debut"], clip["fin"], cadre, temporaire, part_webcam, centre_jeu,
                             fichier_ass, mesure, accroche, plans), duree, suivi_clip, Path(travail))
        temporaire.replace(dossier / nom)  # un export interrompu ne passe jamais pour un clip complet
        faits.append(clip | {"fichier": nom, "paroles": paroles, "debut_lisible": format_horodatage(clip["debut"]),
                             "duree": round(duree, 1), "blancs_retires": retire, "plans": plans,
                             "fin_lisible": format_horodatage(clip["fin"])})
    (dossier / "clips.json").write_text(
        json.dumps({"video": video.name, "webcam": cadre, "clips": faits}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    suivi(f"{len(faits)} clips exportés dans {dossier}", 100)
    return faits
