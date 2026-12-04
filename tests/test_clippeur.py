import json

import numpy as np

from clippeur_twitch import montage, selection, tiktok, webcam
from clippeur_twitch.chat import Message, activite_par_seconde, lire_chat, reactions_du_message


def test_lecture_twitchdownloader(tmp_path):
    fichier = tmp_path / "chat.json"
    fichier.write_text(json.dumps({"video": {"start": 100}, "comments": [
        {"content_offset_seconds": 112.5, "commenter": {"name": "a"}, "message": {"body": "KEKW"}},
        {"content_offset_seconds": 105, "commenter": {"name": "b"},
         "message": {"fragments": [{"text": "bien "}, {"text": "joué"}]}},
    ]}), encoding="utf-8")
    messages = lire_chat(fichier)
    assert [(m.temps, m.auteur, m.texte) for m in messages] == [(5, "b", "bien joué"), (12.5, "a", "KEKW")]


def test_reactions():
    assert reactions_du_message("KEKW KEKW") == {"rire"}
    assert reactions_du_message("hahahaha") == {"rire"}
    assert reactions_du_message("????") == {"choc"}
    assert reactions_du_message("clippez ça POG") == {"clip", "hype"}
    assert reactions_du_message("bonjour tout le monde") == set()


def test_un_spammeur_ne_fait_pas_un_pic():
    messages = [Message(10.0, "bot", "KEKW")] * 50
    assert activite_par_seconde(messages, 20)["personnes"][10] == 1


def _chat_avec_pic(duree=1800, pic=900):
    alea = np.random.default_rng(0)
    messages = [Message(float(t), f"v{alea.integers(200)}", "salut") for t in alea.uniform(0, duree, 600)]
    messages += [Message(float(t), f"p{i}", "KEKW") for i, t in enumerate(alea.uniform(pic, pic + 10, 80))]
    return messages


def test_le_pic_du_chat_est_retrouve():
    messages = _chat_avec_pic()
    clips = selection.proposer_clips(1800, activite_par_seconde(messages, 1800), messages=messages,
                                     nombre=3, duree_clip=30)
    premier = clips[0]
    # L'action précède le chat de quelques secondes : elle doit être dans le clip, pas à son tout début.
    assert premier["debut"] + 5 <= 900 - selection.DECALAGE_CHAT <= premier["fin"] - 5
    assert "KEKW" in premier["raison"] and premier["numero"] == 1
    assert all(a["fin"] <= b["debut"] or b["fin"] <= a["debut"] for a in clips for b in clips if a is not b)


def test_sans_chat_le_son_suffit():
    volume = [-40.0] * 600
    volume[300:310] = [-5.0] * 10
    clips = selection.proposer_clips(600, volume=volume, nombre=1, duree_clip=30)
    assert clips[0]["debut"] <= 300 <= clips[0]["fin"]


def test_visage_stable_ignore_les_visages_du_jeu():
    alea = np.random.default_rng(1)
    images = [[(500 + alea.normal(0, 3), 300 + alea.normal(0, 3), 40, 50),
               (alea.uniform(0, 400), alea.uniform(0, 200), 30, 30)] for _ in range(20)]
    visage, part = webcam.visage_stable(images, 640)
    assert abs(visage[0] - 500) < 5 and abs(visage[1] - 300) < 5 and part == 1.0
    assert webcam.visage_stable([[]] * 20, 640) is None


def test_cadre_trouve_par_ses_bords():
    alea = np.random.default_rng(2)
    images = []
    for _ in range(12):
        image = alea.integers(0, 255, (360, 640, 3), dtype=np.uint8)  # le « jeu » change à chaque image
        image[200:340, 20:220] = 60  # la webcam : un rectangle fixe
        image[240:290, 100:140] = 180  # le visage
        images.append(image)
    x, y, l, h = webcam.cadre_autour(images, (100, 240, 40, 50))
    assert abs(x - 20) <= 2 and abs(y - 200) <= 2 and abs(l - 200) <= 4 and abs(h - 140) <= 4


def test_recadrage_webcam_sans_deformation():
    cadre = {"x": 0, "y": 700, "l": 480, "h": 360, "visage": {"x": 200, "y": 800, "l": 80, "h": 100}}
    x, y, l, h = montage.recadrer_webcam(cadre, 1080 / 640)
    assert abs(l / h - 1080 / 640) < 0.02
    assert x >= 0 and y >= 700 and x + l <= 480 and y + h <= 1060


def test_filtre_empile_webcam_et_jeu():
    cadre = {"x": 0, "y": 720, "l": 480, "h": 360, "visage": None}
    filtre = montage.filtre_video(1920, 1080, cadre)
    assert "vstack" in filtre and "scale=1080:640" in filtre and "scale=1080:1280" in filtre
    assert "boxblur" in montage.filtre_video(1920, 1080, None)


def test_decoupage_tiktok():
    assert tiktok.decoupage(3 * tiktok.Mo) == (3 * tiktok.Mo, 1)
    taille = 105 * tiktok.Mo + 7
    morceau, nombre = tiktok.decoupage(taille)
    assert (morceau, nombre) == (10 * tiktok.Mo, 10)  # le dernier morceau emporte le reste


def test_sous_titres_groupes_et_mot_en_jaune(tmp_path):
    from clippeur_twitch import sous_titres

    mots = [{"debut": 0.0, "fin": 0.3, "texte": "Non"}, {"debut": 0.3, "fin": 0.6, "texte": "mais"},
            {"debut": 0.6, "fin": 0.9, "texte": "regarde"}, {"debut": 0.9, "fin": 1.2, "texte": "ça !"},
            {"debut": 3.0, "fin": 3.4, "texte": "{incroyable}"}]
    groupes = sous_titres.grouper(mots)
    assert [len(g) for g in groupes] == [3, 1, 1]  # trois mots au plus, puis coupure à la ponctuation et au silence
    fichier = tmp_path / "st.ass"
    assert sous_titres.ecrire_ass(mots, fichier, 1080, 1920, 760) == 3
    texte = fichier.read_text(encoding="utf-8-sig")
    assert texte.count("Dialogue:") == 5 and "NON" in texte and "(INCROYABLE)" in texte
    assert "0:00:00.30,0:00:00.60" in texte  # « mais » est en jaune pendant qu'il est prononcé


def test_coupe_calee_sur_un_creux():
    volume = [-10.0] * 100
    volume[48] = -60.0
    assert selection.caler_sur_un_creux(50, volume, 3, 0) == 48
    assert selection.caler_sur_un_creux(50, None, 3, 0) == 50


# --- Tournures de phrases ---------------------------------------------------------------------------

def _phrase(debut, texte):
    mots = texte.split()
    return {"debut": debut, "fin": debut + 0.4 * len(mots), "texte": texte,
            "mots": [{"debut": debut + 0.4 * i, "fin": debut + 0.4 * (i + 1), "texte": m} for i, m in enumerate(mots)]}


def test_simplifier():
    from clippeur_twitch.phrases import simplifier
    assert simplifier("Qu’est-ce que c’est ?!") == "qu'est ce que c'est ?!"
    assert simplifier("Découverte : la Forêt") == "decouverte la foret"


def test_familles_de_phrases():
    from clippeur_twitch import phrases
    exemples = {
        "Oh mais c'est quoi ça ?": "decouverte",
        "J'avais jamais vu cet endroit": "decouverte",
        "On a trouvé une nouvelle zone secrète": "decouverte",
        "Allez, je vous présente la nouvelle base": "presentation",
        "Aujourd'hui on va tester le mode histoire": "presentation",
        "Attends je vous explique le plan": "explication",
        "Pour ceux qui savent pas, il est recherché": "explication",
        "Non non non c'est pas possible": "reaction",
        "Quelle dinguerie les gars": "reaction",
        "What is that, no way": "decouverte",
    }
    for texte, famille in exemples.items():
        trouvees = {e["famille"] for e in phrases.reperer([_phrase(10.0, texte)])}
        assert famille in trouvees, (texte, trouvees)
    assert phrases.reperer([_phrase(0.0, "Bon je vais prendre un café et on continue")]) == []


def test_expression_datee_au_mot_pres():
    from clippeur_twitch import phrases
    e = phrases.reperer([_phrase(100.0, "bon alors les amis je vous présente mon garage")])[0]
    assert e["famille"] == "presentation" and abs(e["temps"] - 101.6) < 0.01 and e["debut_phrase"] == 100.0


def test_le_clip_commence_a_la_phrase_d_accroche():
    paroles = [_phrase(float(t), "on roule tranquillement vers le nord") for t in range(0, 600, 20)]
    paroles.append(_phrase(303.0, "Regardez je vous présente la nouvelle planque secrète"))
    paroles.sort(key=lambda p: p["debut"])
    clip = selection.proposer_clips(600, paroles=paroles, nombre=1, duree_clip=60)[0]
    assert abs(clip["debut"] - 302.7) < 0.05 and clip["fin"] - clip["debut"] >= 60
    assert clip["type"] in ("présentation", "découverte") and "planque" in clip["accroche"]


def test_bonus_quand_les_signaux_sont_d_accord():
    n = 100
    seul = {"chat": np.zeros(n), "paroles": np.zeros(n), "sons": np.zeros(n)}
    seul["chat"][40:60] = 1.0
    accord = {k: v.copy() for k, v in seul.items()}
    accord["paroles"][40:60] = 1.0
    accord["sons"][40:60] = 1.0
    note_seul, _ = selection.combiner(seul)
    note_accord, forts = selection.combiner(accord)
    assert forts[50] == 3 and note_accord[50] == 1.0 and note_seul[50] < 0.6


def test_trio_de_tete_identique_quel_que_soit_le_nombre():
    alea = np.random.default_rng(3)
    volume = list(alea.uniform(-40, -5, 3600))
    trois = selection.proposer_clips(3600, volume=volume, nombre=3, duree_clip=60)
    dix = selection.proposer_clips(3600, volume=volume, nombre=10, duree_clip=60)
    assert [c["debut"] for c in trois] == [c["debut"] for c in dix[:3]]


# --- Transcription -----------------------------------------------------------------------------------

def test_decoupage_en_phrases_et_mots_d_un_clip():
    from clippeur_twitch import paroles
    mots = [{"debut": 0.0, "fin": 0.3, "texte": "Salut."}, {"debut": 0.4, "fin": 0.7, "texte": "Ça"},
            {"debut": 0.7, "fin": 1.0, "texte": "va"}, {"debut": 3.0, "fin": 3.3, "texte": "Bon"}]
    phrases = paroles.decouper_en_phrases(mots)
    assert [p["texte"] for p in phrases] == ["Salut.", "Ça va", "Bon"]
    assert paroles.mots_entre(phrases, 0.35, 2.0) == [{"debut": 0.05, "fin": 0.35, "texte": "Ça"},
                                                      {"debut": 0.35, "fin": 0.65, "texte": "va"}]


def test_apostrophes_recollees():
    from clippeur_twitch import paroles as sous_titres
    mots = [{"debut": 0.0, "fin": 0.1, "texte": "c"}, {"debut": 0.1, "fin": 0.3, "texte": "'est"},
            {"debut": 0.3, "fin": 0.5, "texte": "fou"}, {"debut": 0.5, "fin": 0.6, "texte": "!"}]
    assert [m["texte"] for m in sous_titres.recoller(mots)] == ["c'est", "fou!"]


# --- Gameplay ----------------------------------------------------------------------------------------

def test_evenements_visuels():
    from clippeur_twitch import gameplay
    n = 200
    mesures = {"mouvement": [0.02] * n, "luminosite": [0.4] * n, "rouge": [0.02] * n, "pas": 1}
    mesures["mouvement"][50] = 0.4  # coupure nette
    mesures["luminosite"][100] = 0.01  # écran noir
    mesures["rouge"][150] = 0.5  # écran rouge
    types = {(e["temps"], e["type"]) for e in gameplay.evenements_visuels(mesures)}
    assert types == {(50, "coupure"), (100, "écran noir"), (150, "écran rouge")}
    note, evenements = gameplay.note_gameplay(mesures, None, n)
    assert note[150] > 0.3 and note[10] < 0.05 and len(evenements) == 3


def test_evenements_lus_a_l_ecran():
    from clippeur_twitch import gameplay
    textes = [{"temps": 30, "texte": "VOUS ÊTES MORT", "hauteur": 0.1, "x": 0.5, "y": 0.5},
              {"temps": 33, "texte": "VOUS ÊTES MORT", "hauteur": 0.1, "x": 0.5, "y": 0.5},  # même écran, relu
              {"temps": 90, "texte": "Forêt des Égarés", "hauteur": 0.11, "x": 0.5, "y": 0.3},  # grand titre nouveau
              {"temps": 95, "texte": "Merci pour le sub !", "hauteur": 0.08, "x": 0.5, "y": 0.3},  # alerte du stream
              {"temps": 120, "texte": "Munitions 30", "hauteur": 0.02, "x": 0.9, "y": 0.9}]  # petit texte d'interface
    evenements = gameplay.evenements_texte(textes)
    assert [(e["temps"], e["type"]) for e in evenements] == [(30, "defaite"), (90, "titre")]


# --- Trouvé sur un vrai live ----------------------------------------------------------------------

def test_phrase_reprise_en_choeur_par_le_chat():
    from clippeur_twitch.chat import emotes_frequentes
    messages = [Message(100.0 + i, f"v{i}", "Comment ça le sourire il est pas bien ?") for i in range(5)]
    messages += [Message(103.0, "v9", "est pas le 33"), Message(150.0, "seul", "Je suis le seul à écrire ça ici")]
    activite = activite_par_seconde(sorted(messages, key=lambda m: m.temps), 200)
    assert sum(activite["reactions"]["echo"]) == 4  # les quatre personnes qui reprennent la première
    cites = emotes_frequentes(messages, 90, 120)
    assert cites[0][0].startswith("« Comment ça le sourire") and cites[0][1] == 5
    assert all(mot not in ("est", "pas", "le", "33") for mot, _ in cites)


def test_emotes_de_chaine():
    assert reactions_du_message("julietteRire julietteRire") == {"rire"}
    assert reactions_du_message("vckaLol trop bien") == {"rire"}
    assert reactions_du_message("iPhone cassé") == set()


def test_boucles_de_whisper_retirees():
    from clippeur_twitch import paroles
    phrases = [{"debut": 10.0 + i, "fin": 10.5 + i, "texte": "Ah ouais?", "mots": []} for i in range(12)]
    phrases.append({"debut": 100.0, "fin": 101.0, "texte": "Ah ouais?", "mots": []})  # bien plus tard : gardée
    gardees = paroles.sans_boucles(phrases)
    assert [p["debut"] for p in gardees] == [10.0, 11.0, 100.0]


def test_panneau_de_webcam_plus_large_que_sa_bordure_interieure():
    alea = np.random.default_rng(4)
    images = []
    for _ in range(12):
        image = alea.integers(0, 255, (360, 640, 3), dtype=np.uint8)  # le jeu change à chaque image
        image[20:160, 20:260] = 40  # panneau de la webcam, fixe
        image[40:140, 100:180] = 90  # bordure intérieure autour du streamer
        image[60:110, 125:155] = alea.integers(120, 200, (50, 30, 3))  # le visage bouge
        images.append(image)
    x, y, l, h = webcam.cadre_fixe(images, (125, 60, 30, 50))
    assert abs(x - 20) <= 3 and abs(y - 20) <= 3 and abs(l - 240) <= 6 and abs(h - 140) <= 6


def test_le_clip_n_emporte_pas_les_chapitres_du_live(monkeypatch, tmp_path):
    monkeypatch.setattr(montage, "infos_video", lambda v: {"duree": 1800.0, "largeur": 1920, "hauteur": 1080, "ips": 60.0})
    commande = montage.commande(tmp_path / "live.mp4", 10.0, 70.0, None, tmp_path / "clip.mp4")
    assert commande[commande.index("-map_chapters") + 1] == "-1" and "-dn" in commande


# --- Tri par l'IA et titres ---------------------------------------------------------------------------

def _candidat(numero, note, accroche=""):
    return {"numero": numero, "debut": 100.0 * numero, "fin": 100.0 * numero + 60, "pic": 100.0 * numero + 40,
            "note": note, "type": "réaction", "titre": "x", "accroche": accroche, "raison": "chat ×3", "detail": {},
            "expressions": []}


def test_tri_par_l_ia_ecarte_les_clips_sans_interet():
    from clippeur_twitch import titres

    def avis(resume, oui, titre):
        champs = {nom: ("oui" if nom in oui else "non") for nom in titres.CRITERES}
        return titres.lire_reponse("Voici : " + json.dumps({"resume": resume, **champs, "titre": titre}))

    clips = [_candidat(1, 0.40), _candidat(2, 0.30), _candidat(3, 0.20)]
    les_avis = {1: avis("discussion", [], "Vlad discute"),
                2: avis("trajet", ["evenement", "autonome"], "Vlad cherche sa route."),
                3: avis("dispute", ["colere", "evenement", "autonome", "chute", "chat"], "« Vlad se fait recadrer »")}
    ordre = titres.lire_classement("3, 2 puis 7 et 3", [1, 2, 3])  # 7 n'existe pas, 1 est oublié : remis à la fin
    assert ordre == [3, 2, 1]
    notes = titres.interets(les_avis, ordre)
    # Candidat 3 : la colère compte triple, 7 points sur 15, et premier au classement.
    assert notes == {3: 7, 2: 3, 1: 0}
    jugements = {n: {"interet": notes[n], "titre": a["titre"], "pourquoi": a["pourquoi"]} for n, a in les_avis.items()}
    retenus = titres.appliquer(clips, jugements, {"streamer": "Vlad"}, nombre=5, interet_minimum=3)
    # Le mieux noté par les signaux est écarté ; le moins bien noté, jugé le plus intéressant, passe premier.
    assert [c["titre_affiche"] for c in retenus] == ["Vlad se fait recadrer", "Vlad cherche sa route"]
    assert [c["numero"] for c in retenus] == [1, 2] and retenus[0]["interet"] == 7


def test_titres_sans_ia():
    from clippeur_twitch import titres
    clips = [_candidat(1, 0.4, "Mais c'est quoi ça ?"), _candidat(2, 0.3)]
    retenus = titres.appliquer(clips, None, {"streamer": "Vlad_CKA"}, nombre=2)
    assert [c["titre_affiche"] for c in retenus] == ["Vlad_CKA : Mais c'est quoi ça", "Vlad_CKA : réaction"]


def test_demande_a_l_ia_contient_paroles_et_chat():
    from clippeur_twitch import titres
    clip = _candidat(1, 0.4)
    paroles = [{"debut": 110.0, "fin": 112.0, "texte": "Non mais vous êtes fou monsieur", "mots": []},
               {"debut": 900.0, "fin": 902.0, "texte": "hors du clip", "mots": []}]
    messages = [Message(130.0, "a", "KEKW il est fou"), Message(999.0, "b", "trop tard")]
    demande = titres.construire_demande(clip, {"streamer": "Vlad_CKA", "titre": "GTA RP", "jeu": "GTA V"},
                                        paroles, messages)
    assert "Vlad_CKA" in demande and "vous êtes fou" in demande and "KEKW il est fou" in demande
    assert "hors du clip" not in demande and "trop tard" not in demande


def test_titre_ecrit_dans_les_sous_titres(tmp_path):
    from clippeur_twitch import sous_titres
    fichier = tmp_path / "st.ass"
    assert sous_titres.ecrire_ass([], fichier, 1080, 1920, 760, "Vlad_CKA se fait {recadrer}", 5.0, 660, 60.0) == 1
    texte = fichier.read_text(encoding="utf-8-sig")
    assert "Style: Titre" in texte and "0:00:00.00,0:00:05.00,Titre" in texte
    assert "Vlad_CKA se fait (recadrer)" in texte and "\\pos(540,660)" in texte


# --- Dialogue ------------------------------------------------------------------------------------------

def _replique(debut, voix_, texte="bla bla bla"):
    return {"debut": debut, "fin": debut + 2.0, "texte": texte, "mots": [], "voix": voix_}


def test_seuil_entre_deux_voix():
    from clippeur_twitch import voix
    valeurs = [0.7, 0.75, 0.8, 0.72, 0.68, 0.77, 0.05, 0.1, 0.0, 0.12, 0.08]
    assert 0.2 < voix.seuil_entre_deux_groupes(valeurs) < 0.68
    # Une seule voix tout le live : pas deux groupes, on garde le seuil par défaut.
    assert voix.seuil_entre_deux_groupes([0.7, 0.72, 0.74, 0.69, 0.71, 0.73, 0.75, 0.7, 0.72, 0.71]) == voix.SEUIL_PAR_DEFAUT


def test_voix_principale_retrouve_le_streamer():
    from clippeur_twitch import voix
    alea = np.random.default_rng(5)
    streamer, invite = alea.normal(size=256), alea.normal(size=256)
    empreintes = [streamer + alea.normal(scale=0.5, size=256) for _ in range(30)]
    empreintes += [invite + alea.normal(scale=0.5, size=256) for _ in range(10)]
    matrice = np.stack([e / np.linalg.norm(e) for e in empreintes])
    ressemblance = matrice @ voix.voix_principale(matrice)
    assert ressemblance[:30].min() > ressemblance[30:].max()


def test_note_dialogue_monte_seulement_quand_les_voix_se_repondent():
    from clippeur_twitch import voix
    monologue = [_replique(float(t), "streamer") for t in range(0, 100, 3)]
    echange = [_replique(100.0 + 3 * i, "streamer" if i % 2 == 0 else "autre") for i in range(10)]
    une_intrusion = [_replique(150.0, "autre")]
    phrases = sorted(monologue + echange + une_intrusion + [_replique(float(t), "streamer") for t in range(153, 200, 3)],
                     key=lambda p: p["debut"])
    note = voix.note_dialogue(phrases, 200)
    assert note[115] > 0.8 and note[50] == 0.0 and note[150] < 0.5
    assert voix.repliques(phrases, 100, 130) == 9


def test_le_dialogue_fait_choisir_le_clip():
    from clippeur_twitch import voix
    phrases = [_replique(float(t), "streamer") for t in range(0, 600, 3)]
    phrases = [p for p in phrases if not 300 <= p["debut"] < 340]
    phrases += [_replique(300.0 + 3 * i, "streamer" if i % 2 == 0 else "autre") for i in range(13)]
    phrases.sort(key=lambda p: p["debut"])
    clip = selection.proposer_clips(600, paroles=phrases, dialogue=voix.note_dialogue(phrases, 600),
                                    nombre=1, duree_clip=60)[0]
    assert clip["debut"] <= 310 and clip["fin"] >= 330
    assert clip["type"] == "dialogue" and "répliques" in clip["raison"]


def test_l_ia_voit_qui_parle():
    from clippeur_twitch import titres
    clip = _candidat(1, 0.4)
    paroles = [_replique(110.0, "streamer", "Vos papiers"), _replique(112.0, "streamer", "s'il vous plaît"),
               _replique(114.0, "autre", "J'ai rien fait monsieur")]
    texte = titres.paroles_du_clip(clip, paroles)
    assert texte == "Streamer : Vos papiers s'il vous plaît\nAutre voix : J'ai rien fait monsieur"


# --- Émotions ----------------------------------------------------------------------------------------

def test_mots_de_colere_de_choc_et_de_joie():
    from clippeur_twitch import phrases
    exemples = {
        "Ferme ta gueule, tu te fous de moi là": "colere",
        "Calme-toi, calme-toi tout de suite": "colere",
        "C'est pas possible, oh mon dieu": "choc",
        "Quoi ?! Attends attends": "choc",
        "Ha ha ha ha je suis mort de rire": "joie",
        "Let's go, on l'a fait !": "joie",
    }
    for texte, famille in exemples.items():
        trouvees = {e["famille"] for e in phrases.reperer([_phrase(10.0, texte)])}
        assert famille in trouvees, (texte, trouvees)


def test_les_mots_d_emotion_ne_gonflent_pas_la_note_des_paroles():
    from clippeur_twitch import phrases
    texte = [_phrase(10.0, "Ferme ta gueule connard")]
    expressions = phrases.reperer(texte)
    assert {e["famille"] for e in expressions} == {"colere"}
    assert phrases.note_phrases(expressions, texte, 60).max() < 0.25  # seule la vitesse de parole compte


def test_indices_qui_se_renforcent():
    from clippeur_twitch import emotions
    n = 100
    un_seul = {"mots_colere": np.zeros(n)}
    un_seul["mots_colere"][50] = 1.0
    deux = {"mots_colere": un_seul["mots_colere"].copy(), "voix_forte": np.zeros(n)}
    deux["voix_forte"][50] = 1.0
    a, b = emotions.combiner(un_seul, n), emotions.combiner(deux, n)
    assert abs(a["types"]["colere"][50] - 0.8) < 1e-9 and b["types"]["colere"][50] > 0.95
    assert a["note"][10] == 0.0 and b["types"]["rire"].max() == 0.0


def test_visage_rapporte_aux_habitudes_du_streamer():
    from clippeur_twitch import emotions
    n = 300
    # Un streamer qui sourit un peu tout le temps (0,3), franchement de temps en temps (0,6),
    # et éclate de rire une fois (0,95 pendant 8 s).
    joie = [0.3] * n
    for t in range(20, 180, 40):
        joie[t:t + 5] = [0.6] * 5
    joie[200:208] = [0.95] * 8
    visage = {"joie": joie, "surprise": [0.0] * n, "colere": [0.0] * n, "vu": [1.0] * n}
    indices = emotions.indices_visage(visage, n)
    assert indices["visage_joie"][120] == 0.0 and indices["visage_joie"][102] < 0.6
    assert indices["visage_joie"][204] > 0.9


def test_emotion_dominante_et_type_du_clip():
    from clippeur_twitch import emotions
    n = 600
    indices = {"mots_colere": np.zeros(n), "voix_forte": np.zeros(n), "visage_joie": np.zeros(n)}
    indices["mots_colere"][300:310] = 1.0
    indices["voix_forte"][295:315] = 0.9
    indices["visage_joie"][100:104] = 0.5
    emotion = emotions.combiner(indices, n)
    nom, force, sources = emotions.emotion_dominante(emotion, 280, 340)
    assert nom == "colere" and force > 0.9 and sources == ["ton qui monte", "mots"]
    clip = selection.proposer_clips(n, volume=[-30.0] * n, emotion=emotion, nombre=1, duree_clip=60)[0]
    assert clip["debut"] <= 300 <= clip["fin"] and clip["type"] == "dispute"
    assert clip["raison"].startswith("dispute (ton qui monte, mots)")


def test_deux_clips_ne_se_touchent_pas():
    volume = [-40.0] * 900
    volume[300:305] = [-5.0] * 5
    volume[370:375] = [-6.0] * 5  # un deuxième pic juste après le premier clip : même scène
    volume[700:705] = [-6.0] * 5
    clips = selection.proposer_clips(900, volume=volume, nombre=3, duree_clip=60)
    debuts = sorted(c["debut"] for c in clips)
    assert all(b - a >= 60 + selection.ECART_ENTRE_CLIPS for a, b in zip(debuts, debuts[1:]))


def test_l_ia_recoit_l_emotion_reperee():
    from clippeur_twitch import titres
    clip = _candidat(1, 0.4) | {"type": "dispute"}
    demande = titres.construire_demande(clip, {"streamer": "Vlad"}, [], None)
    assert "Émotion repérée (visage, voix, mots) : dispute" in demande
    assert "Émotion repérée" not in titres.construire_demande(_candidat(2, 0.4), {"streamer": "Vlad"}, [], None)


def test_titres_propres():
    from clippeur_twitch import titres
    assert titres.nettoyer_titre("ça c'est bon ah ah ah ah ah ah ah ah") == "ça c'est bon ah ah ah"
    assert titres.nettoyer_titre("« Non, non, non, non! »") == "Non, non, non!"
    assert "Vlad" not in titres.CONSIGNES and "NOM" in titres.CONSIGNES


# --- Accroche d'ouverture ------------------------------------------------------------------------------

def test_moment_fort_cale_sur_les_mots():
    n = 200
    emotion = np.zeros(n)
    emotion[150:153] = 1.0
    paroles = [{"debut": 148.5, "fin": 153.0, "texte": "non mais tu rigoles",
                "mots": [{"debut": 148.5, "fin": 149.4, "texte": "non"}, {"debut": 149.4, "fin": 150.3, "texte": "mais"},
                         {"debut": 150.3, "fin": 153.0, "texte": "tu rigoles"}]}]
    accroche = selection.moment_fort({"emotion": emotion}, np.zeros(n), 100.0, 180.0, paroles)
    # Pic lissé vers 151 : on garde 1 s avant et 2 s après, élargis pour ne couper aucun mot.
    assert accroche == {"debut": 149.4, "fin": 153.0}


def test_pas_d_accroche_si_le_moment_fort_ouvre_deja_le_clip():
    globale = np.zeros(200)
    globale[102] = 1.0
    assert selection.moment_fort({}, globale, 100.0, 160.0) is None


def test_commande_avec_accroche(monkeypatch, tmp_path):
    monkeypatch.setattr(montage, "infos_video", lambda v: {"duree": 1800.0, "largeur": 1920, "hauteur": 1080, "ips": 60.0})
    cmd = montage.commande(tmp_path / "live.mp4", 100.0, 160.0, None, tmp_path / "clip.mp4",
                           accroche={"debut": 140.0, "fin": 143.0})
    assert cmd.count("-i") == 2 and cmd[cmd.index("-ss") + 1] == "140.000"
    filtre = cmd[cmd.index("-filter_complex") + 1]
    assert "concat=n=2:v=1:a=1" in filtre and "afade=t=out:st=62.920" in filtre  # 3 s + 60 s, fondu à la fin
    simple = montage.commande(tmp_path / "live.mp4", 100.0, 160.0, None, tmp_path / "clip.mp4")
    assert simple.count("-i") == 1 and "concat" not in simple[simple.index("-filter_complex") + 1]


def test_sous_titres_decales_apres_l_accroche():
    mots = montage.mots_avec_accroche([{"debut": 0.2, "fin": 0.8, "texte": "NON"}],
                                      [{"debut": 1.0, "fin": 1.5, "texte": "Salut"}], 3.0)
    assert [(m["texte"], m["debut"]) for m in mots] == [("NON", 0.2), ("Salut", 4.0)]
    assert mots[1].get("coupure") and not mots[0].get("coupure")


def test_le_sous_titre_de_l_accroche_ne_deborde_pas(tmp_path):
    from clippeur_twitch import sous_titres
    mots = montage.mots_avec_accroche([{"debut": 2.0, "fin": 2.9, "texte": "QUOI"}],
                                      [{"debut": 0.1, "fin": 0.5, "texte": "salut"}], 3.0)
    fichier = tmp_path / "st.ass"
    sous_titres.ecrire_ass(mots, fichier, 1080, 1920, 760)
    lignes = [l for l in fichier.read_text(encoding="utf-8-sig").splitlines() if l.startswith("Dialogue")]
    assert "0:00:02.00,0:00:03.00" in lignes[0] and "QUOI" in lignes[0]  # s'arrête avec l'accroche, pas après
    assert "0:00:03.10" in lignes[1] and "SALUT" in lignes[1]


# --- Publication et mode automatique -------------------------------------------------------------------

def test_legende_sans_ia():
    from clippeur_twitch import publication
    contexte = {"streamer": "Vlad_CKA", "login": "vlad_cka", "titre": "[GTA RP] La traque", "jeu": "Grand Theft Auto V"}
    legende = publication.assembler("Il pensait s'en sortir… ", ["Interrogatoire", "police", "gtarp"], contexte)
    assert legende["hashtags"] == ["vlad_cka", "gtarp", "twitch", "interrogatoire", "police"]
    assert legende["texte"].splitlines() == ["Il pensait s'en sortir…", "Live : twitch.tv/vlad_cka",
                                             "#vlad_cka #gtarp #twitch #interrogatoire #police"]
    assert publication.hashtags_fixes({"jeu": "Just Chatting"}) == ["justchatting", "twitch"]


def test_envoi_note_chaque_clip_et_ne_renvoie_jamais(tmp_path):
    from clippeur_twitch import publication
    for nom in ("a.mp4", "b.mp4"):
        (tmp_path / nom).write_bytes(b"video")
    recap = {"video": "live.mp4", "clips": [
        {"numero": 1, "fichier": "a.mp4", "titre_affiche": "A", "legende": {"texte": "légende A"}},
        {"numero": 2, "fichier": "b.mp4", "titre_affiche": "B"}]}
    (tmp_path / "clips.json").write_text(json.dumps(recap), encoding="utf-8")
    appels = []

    def faux_envoi(fichier, texte, direct, confidentialite, suivi):
        appels.append((fichier.name, texte, direct))
        return f"id_{fichier.stem}"

    faits = publication.envoyer_dossier(tmp_path, maximum=1, envoyer=faux_envoi)
    assert appels == [("a.mp4", "légende A", False)] and faits[0]["envoi"]["identifiant"] == "id_a"
    publication.envoyer_dossier(tmp_path, envoyer=faux_envoi)  # relance : seul b part
    assert [a[0] for a in appels] == ["a.mp4", "b.mp4"]
    assert publication.envoyer_dossier(tmp_path, envoyer=faux_envoi) == [] and len(appels) == 2


def test_liste_des_lives(monkeypatch):
    import subprocess
    from clippeur_twitch import automatique
    sortie = "v300\t11089.0\tLive du soir\nv299\tNA\tLive en cours\nligne bizarre\n"
    monkeypatch.setattr(automatique, "_yt_dlp",
                        lambda *a: subprocess.CompletedProcess(a, 0, stdout=sortie, stderr=""))
    assert automatique.derniers_lives("x") == [{"numero": "300", "duree": 11089.0, "titre": "Live du soir"},
                                               {"numero": "299", "duree": 0.0, "titre": "Live en cours"}]


def test_choix_des_lives_a_traiter():
    from clippeur_twitch import automatique
    lives = [{"numero": str(n), "duree": 7200.0, "titre": ""} for n in (5, 4, 3, 2, 1)]
    lives[3]["duree"] = 300.0  # replay de 5 minutes : ignoré
    etat = {"traites": {"4": {"clips": 5}, "3": {"echecs": 1}, "1": {"echecs": 3}}}
    # 5 est en cours ; 4 est fait ; 3 a échoué une fois (retenté) ; 2 est trop court ; 1 a échoué trois fois.
    assert [l["numero"] for l in automatique.lives_a_traiter(lives, etat, True, 5)] == ["3"]
    assert [l["numero"] for l in automatique.lives_a_traiter(lives, etat, False, 5)] == ["5", "3"]
    assert [l["numero"] for l in automatique.lives_a_traiter(lives, etat, False, 1)] == ["5"]


def test_hashtags_rendus_en_texte_ou_dans_la_description():
    from clippeur_twitch import publication
    assert publication.lire_reponse({"description": "Qui a raison ? #rp #fourire", "hashtags": "#police, garde a vue"}) == {
        "description": "Qui a raison ?", "hashtags": ["police", "garde", "vue"]}
    assert publication.lire_reponse({"description": "Ok", "hashtags": ["#interrogatoire", "x"]})["hashtags"] == ["interrogatoire"]


def test_hashtags_inventes_ecartes():
    from clippeur_twitch import publication
    legende = publication.assembler("Ok", ["vladckarap", "fourire", "unephraseentierecollee"], {"login": "vlad_cka"})
    assert legende["hashtags"] == ["vlad_cka", "twitch", "fourire"]


def test_nom_de_chaine_et_chaines_retenues(tmp_path, monkeypatch):
    from clippeur_twitch import automatique
    assert automatique.nom_de_chaine("https://www.twitch.tv/Vlad_CKA/videos") == "vlad_cka"
    assert automatique.nom_de_chaine(" @Vlad_CKA ") == "vlad_cka"
    try:
        automatique.nom_de_chaine("pas une chaîne !")
        assert False, "un nom invalide doit être refusé"
    except ValueError:
        pass
    monkeypatch.setattr(automatique, "FICHIER_CHAINES", tmp_path / "chaines.json")
    assert automatique.chaines_suivies() == []
    assert automatique.chaines_suivies(["Vlad_CKA", "twitch.tv/vlad_cka", "autre_chaine"]) == ["vlad_cka", "autre_chaine"]
    assert automatique.chaines_suivies() == ["vlad_cka", "autre_chaine"]  # retenues pour la fois suivante


def _mots(*instants):
    return [{"debut": a, "fin": b, "texte": f"mot{i}"} for i, (a, b) in enumerate(instants)]


def test_les_blancs_sont_coupes_en_gardant_une_respiration():
    from clippeur_twitch import coupes
    mots = _mots((0.5, 1.0), (1.1, 1.6), (5.0, 5.5), (5.6, 6.0), (6.3, 6.8))
    plans = coupes.plans_gardes(mots, 8.0)
    # Le silence du début, le blanc de 1,6 à 5,0 et le silence de fin partent ; la pause de 0,3 s reste.
    assert plans == [(0.35, 1.7), (4.85, 6.9)]
    assert coupes.plans_gardes([], 8.0) == [(0.0, 8.0)]  # clip muet : rien n'est coupé


def test_un_rire_sans_parole_n_est_pas_un_blanc():
    from clippeur_twitch import coupes
    mots = _mots((0.0, 1.0), (1.0, 2.0), (6.0, 7.0), (7.0, 8.0))
    volume = np.full(160, 0.2)
    volume[40:120] = 0.01  # blanc de 2 à 6 s...
    assert len(coupes.plans_gardes(mots, 8.0, volume)) == 2
    volume[40:120] = 0.3  # ... ou éclat de rire, que Whisper n'écrit pas
    assert coupes.plans_gardes(mots, 8.0, volume) == [(0.0, 8.0)]


def test_les_mots_suivent_le_montage():
    from clippeur_twitch import coupes
    mots = _mots((0.5, 1.0), (5.0, 5.5), (5.6, 6.0))
    # L'accroche (5 à 6 s) est jouée d'abord, puis les deux plans gardés.
    montes = coupes.mots_montes(mots, [(5.0, 6.0), (0.3, 1.2), (4.8, 6.0)])
    assert [(m["texte"], m["debut"]) for m in montes] == [
        ("mot1", 0.0), ("mot2", 0.6), ("mot0", 1.2), ("mot1", 2.1), ("mot2", 2.7)]
    assert [bool(m.get("coupure")) for m in montes] == [False, False, True, True, False]


def test_le_clip_coupe_est_prolonge_jusqu_a_une_fin_de_phrase():
    from clippeur_twitch import coupes
    # Une phrase de 2 s toutes les 5 s : 3 s de blanc à chaque fois.
    mots = [m for k in range(30) for m in _mots((k * 5.0, k * 5.0 + 1.0), (k * 5.0 + 1.0, k * 5.0 + 2.0))]

    def transcrire(debut, fin):
        return [m | {"debut": m["debut"] - debut, "fin": m["fin"] - debut} for m in mots if debut <= m["debut"] < fin]

    prepare = coupes.preparer(None, {"debut": 10.0, "fin": 40.0}, 500.0, transcrire)
    garde = coupes.duree_gardee(prepare["plans"])
    assert 30.0 <= garde < 33.0 and prepare["fin"] > 40.0  # prolongé pour retrouver ses 30 s
    assert all(b - a < 3.0 for a, b in prepare["plans"]) and prepare["retire"] > 20
    # Coincé par un autre clip : il raccourcit, sans déborder.
    coince = coupes.preparer(None, {"debut": 10.0, "fin": 40.0}, 40.0, transcrire)
    assert coince["fin"] == 40.0 and coupes.duree_gardee(coince["plans"]) < 15


def test_commande_avec_coupes(monkeypatch, tmp_path):
    monkeypatch.setattr(montage, "infos_video", lambda v: {"duree": 1800.0, "largeur": 1920, "hauteur": 1080, "ips": 60.0})
    cmd = montage.commande(tmp_path / "live.mp4", 100.0, 160.0, None, tmp_path / "clip.mp4",
                           accroche={"debut": 140.0, "fin": 143.0}, plans=[(100.0, 120.0), (125.0, 160.0)])
    filtre = cmd[cmd.index("-filter_complex") + 1]
    assert cmd.count("-i") == 3 and "concat=n=3:v=1:a=1" in filtre
    assert "afade=t=out:st=57.920" in filtre  # 3 + 20 + 35 s


def test_l_accroche_ne_coupe_pas_les_phrases():
    from clippeur_twitch import coupes
    mots = [{"debut": 9.0, "fin": 9.4, "texte": "on"}, {"debut": 9.4, "fin": 9.7, "texte": "sait"},
            {"debut": 9.7, "fin": 10.1, "texte": "pas!"}, {"debut": 10.1, "fin": 10.3, "texte": "Eh"},
            {"debut": 10.3, "fin": 10.6, "texte": "ben"}, {"debut": 10.6, "fin": 11.0, "texte": "voilà!"},
            {"debut": 11.1, "fin": 11.5, "texte": "Monsieur"}, {"debut": 11.5, "fin": 12.2, "texte": "gouverneur!"},
            {"debut": 12.8, "fin": 13.1, "texte": "Allez-vous"}, {"debut": 13.1, "fin": 13.5, "texte": "faire..."}]
    # Pic vers 10,8 s : l'ancienne accroche démarrait sur « pas! » et coupait « Allez-vous faire... ».
    cale = coupes.caler_accroche({"debut": 9.8, "fin": 13.0}, mots, pic=10.8)
    assert cale["debut"] == 10.1  # pile sur « Eh », sans mordre sur « pas! » qui finit au même instant
    assert 12.2 <= cale["fin"] < 12.8  # après « gouverneur! », avant « Allez-vous »
    assert coupes.caler_accroche({"debut": 5.0, "fin": 8.0}, []) == {"debut": 5.0, "fin": 8.0}  # fou rire sans mot


def test_le_clip_s_ouvre_sur_un_debut_de_phrase():
    from clippeur_twitch import coupes
    phrase = lambda t0, *textes: [{"debut": t0 + 0.3 * i, "fin": t0 + 0.3 * i + 0.3, "texte": t}
                                  for i, t in enumerate(textes)]
    mots = phrase(10.0, "samedi", "je", "suis", "pas", "là.") + phrase(13.0, "Non", "mais", "c'est", "pas", "grave.")
    assert coupes.caler_debut(10.9, mots) == 9.88  # phrase entamée depuis peu : on recule à son début
    longue = phrase(2.0, *["mot"] * 30) + phrase(13.0, "Non", "mais", "c'est", "pas", "grave.")
    assert coupes.caler_debut(10.9, longue) == 12.88  # entamée depuis trop longtemps : on va à la suivante
    assert coupes.caler_debut(12.5, mots) == 12.5  # déjà dans un blanc : rien ne bouge


def test_son_a_gain_fixe_sans_mode_dynamique():
    # Live calme avec des cris : +7,5 dB demandés, crêtes déjà à −3,3 dBTP. loudnorm passerait en mode
    # dynamique et déformerait les trois premières secondes ; le gain doit rester fixe, les crêtes limitées.
    mesure = {"input_i": "-21.50", "input_tp": "-3.29", "input_lra": "6.0", "input_thresh": "-32.0",
              "target_offset": "0.2"}
    filtre = montage.filtre_son(mesure, 60.0)
    assert "loudnorm" not in filtre
    assert filtre.startswith("volume=7.50dB,alimiter=")
    assert "latency=true" in filtre and "afade=t=out:st=59.920" in filtre
    assert montage.filtre_son(None, 60.0).startswith("afade=t=in")
