# Clippeur Twitch

On lui donne le replay d'un live Twitch et son chat. Il repère les moments forts, trouve la webcam du streamer et exporte des clips verticaux 1080×1920 : webcam en haut, jeu en dessous, paroles en sous-titres. Un clip peut ensuite être envoyé sur TikTok.

> **IA en local.** Le projet fait tourner sept modèles d'IA sur le processeur du PC, sans API dans le cloud ni abonnement : un modèle de langage de 7 milliards de paramètres (Qwen 2.5, via llama.cpp) qui juge les clips et écrit leurs titres, Whisper pour la transcription, et cinq petits modèles de vision et d'audio (AST, FER+, WeSpeaker, YuNet, RapidOCR) exécutés avec ONNX Runtime et OpenCV. La note finale d'un clip vient pour **60 % de l'avis de l'IA** et pour **40 % des signaux mesurés** : voir [Le tri final](#le-tri-final--60--ia-40--signaux).

[Présentation du projet](https://bastianpoirier.github.io/clippeur-twitch/) · [Projet d'origine : Clippeur de film](https://github.com/bastianpoirier/clippeur-de-film)

![Clippeur Twitch : les signaux mesurés sur un live de trois heures et les clips retenus](assets/apercu.png)

> **Adaptation de mon premier projet, [Clippeur de film](https://github.com/bastianpoirier/clippeur-de-film).** J'en ai repris le moteur (reconnaissance des sons avec AST, note calculée seconde par seconde, transcription Whisper, export FFmpeg à −14 LUFS) et je l'ai réorienté vers les lives Twitch : les citations Wikiquote laissent la place au chat, aux émotions et aux voix, avec en plus la détection de la webcam, le montage vertical, le tri par une IA locale et l'envoi sur TikTok.

## Langages et outils

Tout tourne sur le PC, sur le processeur, sans service payant ni API d'IA dans le cloud.

| | Outils | Rôle |
|---|---|---|
| **Langages** | Python 3.12 | toute l'application, environ 4 000 lignes, un module par étape |
| | HTML, CSS, JavaScript | rapport d'analyse (`rapport.html`) et page de présentation |
| | Batch Windows | lancement en double-clic, mode automatique pour le planificateur de tâches |
| **Vidéo et son** | FFmpeg | découpe, recadrage, empilement webcam et jeu, sous-titres, H.264, son à −14 LUFS |
| | NumPy | signaux seconde par seconde, spectrogrammes, sommes cumulées |
| **IA locale** | faster-whisper | transcription mot par mot |
| | llama.cpp + Qwen 2.5 (7B, 4,7 Go) | note d'intérêt des candidats, titres et légendes |
| | ONNX Runtime | modèles AST (sons), FER+ (expressions du visage), WeSpeaker (voix) |
| | OpenCV + YuNet | détection du visage et du cadre de la webcam |
| | RapidOCR | texte affiché par le jeu |
| **Récupération, publication** | yt-dlp, TwitchDownloaderCLI | télécharger le live et son chat |
| | API TikTok Content Posting (`requests`, OAuth PKCE) | envoi des clips en brouillon |
| **Qualité** | pytest, Git, GitHub Pages | tests, versions, page de présentation |

## Installation

Windows, Python 3.12 et FFmpeg dans le `PATH`.

```powershell
git clone https://github.com/bastianpoirier/clippeur-twitch
cd clippeur-twitch
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

Pour télécharger les replays : décompresser `TwitchDownloaderCLI` ([téléchargement](https://github.com/lay295/TwitchDownloader/releases), fichier `Windows-x64`) dans `outils\TwitchDownloaderCLI\`. `telecharger` accepte `--debut 01:30:00 --fin 02:00:00` pour ne prendre qu'un passage.

## Utilisation

```powershell
# 1. Télécharger le replay twitch.tv/videos/2345678901 et son chat dans replays\
.\.venv\Scripts\python.exe -m clippeur_twitch telecharger 2345678901

# 2. Vérifier la webcam trouvée (image de contrôle dans output\<replay>\webcam.jpg)
.\.venv\Scripts\python.exe -m clippeur_twitch webcam replays\2345678901.mp4

# 3. Voir les moments forts, puis exporter les clips
.\.venv\Scripts\python.exe -m clippeur_twitch analyser replays\2345678901.mp4
.\.venv\Scripts\python.exe -m clippeur_twitch clipper replays\2345678901.mp4 --nombre 5

# 4. Envoyer les clips sur TikTok, en brouillon
.\.venv\Scripts\python.exe -m clippeur_twitch tiktok-connexion
.\.venv\Scripts\python.exe -m clippeur_twitch envoyer replays\2345678901.mp4

# Ou tout d'un coup, pour le dernier live terminé d'une chaîne
.\automatique.bat vlad_cka --envoyer
```

Le chat est cherché à côté de la vidéo, sous le même nom en `.json` ; sinon `--chat fichier.json`. Sans chat, seuls le volume et les rires ou cris comptent.

| Option | Rôle |
|---|---|
| `--nombre`, `--duree 20\|30\|45\|60\|75\|90\|120\|180` | nombre de clips (10) et durée minimale en secondes (60) : un clip s'allonge de quelques secondes pour finir sur une phrase entière |
| `--langue fr`, `--modele small` | langue parlée et modèle Whisper (`tiny` à `large-v3`), pour l'analyse des paroles et les sous-titres |
| `--webcam x,y,largeur,hauteur` | cadre donné à la main si la détection se trompe ; `--webcam aucune` : plein écran sur fond flou |
| `--sans-paroles`, `--sans-gameplay`, `--sans-ocr`, `--sans-sons` | retirer un signal de l'analyse (plus rapide) |
| `--decalage-chat 120` | si la vidéo commence 120 s après le début du live |
| `--part-webcam 0.33`, `--centre-jeu 0.5`, `--sans-sous-titres` | montage (`clipper` seulement) : hauteur de la webcam, partie du jeu gardée (0 = gauche, 1 = droite), sous-titres |

`analyser` et `clipper` écrivent aussi `output\<replay>\rapport.html` : la courbe de chaque signal, les clips retenus, les phrases et les événements repérés. C'est l'outil pour régler les poids.

## Comment ça marche

### La note

Chaque seconde du live reçoit une note, faite de sept signaux :

```
note = 0,35 × émotion + 0,20 × dialogue + 0,20 × chat + 0,10 × paroles
     + 0,05 × gameplay + 0,05 × sons + 0,05 × volume
```

| Signal | Ce qui est mesuré | Fichier |
|---|---|---|
| Chat | personnes différentes qui écrivent, comparé aux 10 minutes autour ; émotes de rire, de hype, de surprise (celles de la chaîne comprises), « clip », et phrases recopiées en chœur par plusieurs personnes. La courbe est avancée de 5 s, le chat réagissant après l'action | `chat.py` |
| Émotion | quelqu'un s'énerve, est choqué, ou rit aux éclats et sourit franchement : les meilleurs clips, d'où le poids le plus fort (voir plus bas) | `emotions.py` |
| Dialogue | le streamer et une autre voix (un autre joueur, un invité) qui se répondent : plusieurs changements de voix rapprochés, et les deux parlent vraiment. Les scènes de dialogue font les meilleurs clips, d'où le poids le plus fort | `voix.py` |
| Paroles | tournures de phrases du streamer, en français et en anglais (voir plus bas), et vitesse de parole | `paroles.py`, `phrases.py` |
| Gameplay | texte affiché par le jeu (OCR), mouvement de l'image, coupures nettes, écran noir, blanc ou rouge. La zone de la webcam est masquée | `gameplay.py` |
| Sons | rires et cris ; explosions et coups de feu comptent un peu moins | `sons.py` |
| Volume | passages nettement plus forts que le reste du live | `video.py` |

Un signal absent (pas de chat, vidéo trop petite pour lire le texte) laisse sa part aux autres. Quand deux signaux montent ensemble, la note gagne 10 % ; à trois, 25 %. Les poids et les seuils sont regroupés en haut de `selection.py`.

### Les émotions

Trois émotions sont cherchées, chacune par plusieurs indices qui se renforcent :

| Émotion | Indices |
|---|---|
| Fou rire | sourire ou éclat de rire sur le visage du streamer, rires entendus, mots (« ha ha ha », « je suis mort de rire », « let's go ») |
| Dispute | ton qui monte pendant un dialogue, mots (« ferme ta gueule », « calme-toi », « tu te fous de moi »), cris, visage fermé |
| Choc | visage surpris, mots (« c'est pas possible », « oh mon dieu », « quoi ?! »), cris |

Le visage est lu dans la webcam deux fois par seconde par un modèle de reconnaissance des expressions (FER+, 35 Mo, gratuit, sur le processeur ; environ 2 minutes pour 30 minutes de live). Chaque indice est comparé aux habitudes du streamer : celui qui sourit souvent n'est pas « en fou rire » tout le live. L'émotion la plus forte donne son nom au clip (« dispute », « fou rire », « choc »), et l'IA locale compte triple ces trois critères. `--sans-visage` saute la lecture du visage, `--sans-emotions` tout le signal. Les mots de chaque émotion sont dans `phrases.py`.

### Les voix

Chaque phrase transcrite reçoit une empreinte de voix, calculée par un petit modèle de reconnaissance du locuteur (WeSpeaker, 26 Mo, gratuit, sur le processeur ; une seconde pour trente phrases). Le streamer est la voix la plus présente de son live ; les autres voix sont celles des autres joueurs ou des invités. Le seuil entre les deux est choisi sur chaque live. `--sans-dialogue` saute cette étape. L'IA locale voit ensuite qui dit quoi (« Streamer : … », « Autre voix : … ») et compte double la question « y a-t-il un vrai échange ? ».

### Les tournures de phrases

Le live entier est transcrit par Whisper, par morceaux de cinq minutes enregistrés au fur et à mesure : une transcription interrompue reprend où elle en était. Sur un processeur récent, une heure de live prend environ cinq minutes. Quatre familles d'expressions sont cherchées dans le texte, sans tenir compte des accents ni des majuscules :

| Famille | Exemples | Effet sur le clip |
|---|---|---|
| Découverte | « c'est quoi ça », « j'avais jamais vu », « nouvelle zone », « on a trouvé » | le clip commence 12 s avant la phrase |
| Présentation | « je vous présente », « je vous montre », « aujourd'hui on va » | le clip commence à la phrase |
| Explication | « je vous explique », « le truc c'est que », « pour ceux qui savent pas » | le clip commence à la phrase |
| Réaction | « non non non », « c'est pas possible », « quelle dinguerie », éclats de rire | la phrase est un sommet : le clip garde ce qui la précède |

Les listes sont dans `phrases.py`, une ligne par expression avec son poids : c'est là qu'on en ajoute.

### Le gameplay

Seules les images clés de la vidéo sont décodées (une toutes les deux secondes sur Twitch), ce qui rend l'analyse rapide même sur un live de plusieurs heures. Le texte est lu sur une image toutes les cinq secondes : « Victoire », « Vous êtes mort », « Niveau supérieur », « Lieu découvert », ou un grand titre nouveau au milieu de l'écran (nom d'une zone, d'un boss). Les alertes du stream (abonnements, dons) sont ignorées. Les mots cherchés sont dans `gameplay.py` ; en dessous de 360 pixels de haut, le texte n'est pas lu.

### Le clip

Les pics les plus hauts sont pris un par un, sans chevauchement. Sans phrase d'accroche, le pic est placé aux deux tiers du clip. Le début recule et la fin avance jusqu'à une limite de phrase : aucune réplique n'est coupée. Chaque clip reçoit un type (découverte, réaction, moment drôle, victoire...), la raison de son choix et sa phrase d'accroche, enregistrés dans `clips.json`.

### Les coupes dans les blancs

Dans chaque clip, les temps morts sont coupés : tout passage de plus de 0,45 s où personne ne parle et où le son est moins fort que les paroles. Un rire, un cri ou une fusillade sans parole sont gardés (leur volume est comparé à celui des paroles du clip). Une courte respiration reste de chaque côté de la coupe, un fondu de trois centièmes de seconde évite le « clac », et les sous-titres suivent le montage. Le clip est ensuite prolongé d'autant, jusqu'à une fin de phrase (45 s de live au plus, sans déborder sur un autre clip) : il garde sa minute, sans ses longueurs. `clips.json` note les secondes retirées (`blancs_retires`) et les plans gardés. `--sans-coupes` désactive tout cela.

### L'accroche d'ouverture

Les deux à quatre secondes les plus fortes du clip (le cri, l'éclat de rire, la réplique) sont montrées en ouverture, avant de revenir au début de la scène : le conseil le plus répété pour les clips TikTok est d'accrocher dès la première seconde. Le moment est choisi sur la note d'émotion, à défaut sur la note globale, et calé sur des morceaux de phrase entiers (de 1,5 à 5 s) : il ne démarre ni ne finit au milieu d'une réplique. Si le moment fort tombe déjà dans les huit premières secondes, il n'y a pas d'accroche. `--sans-accroche` la retire.

### Le tri par l'IA et le titre

Les signaux repèrent les moments où il se passe quelque chose, pas ceux qui valent d'être regardés. Une dernière étape soumet deux fois plus de candidats que demandé à un modèle de langage qui tourne sur le PC, gratuitement et sans compte : Qwen 2.5 (4,7 Go, téléchargé une fois), exécuté par llama.cpp. Il lit ce que dit le streamer et ce qu'écrit le chat, puis rend pour chaque candidat :

- une note d'intérêt sur 10, faite de questions fermées (dispute, choc et fou rire comptent triple, vrai échange double ; événement précis, compréhensible seul, chute, réaction du chat) et d'un classement de tous les candidats entre eux : les clips sous `--interet-minimum` (5 par défaut) sont écartés, quitte à en garder moins que demandé ;
- le titre affiché au début du clip : le nom du streamer et ce qu'il fait dans ce passage.

Le modèle est la version compressée en 4 bits (GGUF Q4_K_M) et tourne avec un fil par cœur physique. Il répond en JSON, à température 0 (le même passage reçoit toujours le même avis), et ses lectures sont gardées en cache. Les consignes données au modèle sont en haut de `titres.py`.

### Le tri final : 60 % IA, 40 % signaux

Un petit modèle à qui l'on demande « note ce passage sur 10 » répond presque toujours 6. Il répond mieux à des questions fermées, et compare mieux qu'il ne note. La note d'intérêt est donc faite de deux moitiés :

- **questions, 5 points** : oui ou non à huit questions ; colère, choc et fou rire valent 3 points, un vrai échange 2, événement précis, compréhensible seul, chute et réaction du chat 1. Le total sur 15 est ramené sur 5 ;
- **classement, 5 points** : le modèle résume chaque candidat en une phrase, puis classe tous les résumés ensemble ; le premier reçoit 5 points, le dernier 0.

```
intérêt     = 5 × points / 15  +  5 × (1 − rang / (candidats − 1))
note finale = 0,6 × intérêt / 10  +  0,4 × signaux / meilleur signal
```

- **60 % pour l'IA** : elle juge ce que les signaux ne voient pas (est-ce drôle, compréhensible hors contexte, y a-t-il une chute). Un monologue énervé sur un bug fait monter les mêmes courbes qu'une vraie dispute ; seul le texte fait la différence.
- **40 % pour les signaux** : l'IA ne voit pas l'image, lit une transcription avec des fautes et se trompe parfois. Les signaux mesurent des faits (le chat qui s'emballe, un visage qui éclate de rire) et servent de garde-fou. Ils sont ramenés au meilleur candidat pour aller, comme l'intérêt, de 0 à 1.

Exemple, le meilleur clip d'un live de trois heures : oui à dispute (3), échange (2), événement, compris seul et chute (1 chacun), soit 8/15 → 2,7 sur 5 ; classé premier des dix → 5 sur 5 ; intérêt 7,7, arrondi à 8. Meilleur candidat aux signaux (0,607). Note finale : 0,6 × 0,8 + 0,4 × 1 = **0,88**. Le poids de l'IA départage ici des clips que les signaux notaient presque à égalité (de 0,52 à 0,61).

Avec `--sans-ia`, les clips gardent le classement par signaux et reçoivent un titre simple : le nom du streamer suivi de sa phrase marquante. Le titre reste 5 secondes à l'écran, sur un cartouche blanc posé entre la webcam et le jeu (`--duree-titre 0` : pendant tout le clip ; `--sans-titre` : pas de titre). Le nom du streamer est lu dans le fichier du chat, ou donné avec `--streamer`.

### Webcam, montage, sous-titres, TikTok

**Webcam** (`webcam.py`). 24 images sont prises tout au long du replay. Le détecteur de visages YuNet (OpenCV) passe sur chacune ; le visage du streamer est celui qui revient au même endroit. Autour de lui, le panneau de la caméra est la zone qui ne change presque pas pendant que le jeu, lui, change ; un bandeau collé dessous (objectif d'abonnements) est retiré. À défaut, le cadre est donné par ses bords fixes, puis par une zone 16:9 autour du visage.

**Montage** (`montage.py`). FFmpeg découpe la webcam et le jeu sans déformer l'image et les empile. La webcam, très agrandie, est légèrement renforcée en netteté. Le rythme d'origine est gardé jusqu'à 60 images par seconde, l'encodage est en H.264 CRF 18. Le son du montage (accroche comprise) est mesuré, puis ramené à −14 LUFS par un gain fixe ; un limiteur rabote les crêtes. loudnorm ne sert qu'à mesurer : appliqué, il passe en mode dynamique dès que les crêtes le gênent, et déforme alors les trois premières secondes du clip. Il faut un replay en 720p au moins : en dessous, la webcam agrandie est floue.

**Sous-titres** (`sous_titres.py`). Les mots de la transcription s'affichent par groupes de trois sous la webcam, le mot prononcé en jaune.

**TikTok** (`tiktok.py`). API officielle Content Posting. Créer une application sur [developers.tiktok.com](https://developers.tiktok.com) avec Login Kit et Content Posting API, déclarer l'adresse de retour `http://localhost:8765/callback/`, puis copier `.env.exemple` en `.env` avec ses identifiants. Par défaut le clip arrive en brouillon dans l'application TikTok ; `--direct` publie tout de suite, en privé tant que TikTok n'a pas validé l'application.

## Publication et mode automatique

### Envoyer les clips d'un live

```powershell
.\.venv\Scripts\python.exe -m clippeur_twitch tiktok-connexion
.\.venv\Scripts\python.exe -m clippeur_twitch envoyer replays\2927075582.mp4
```

`envoyer` liste les clips pas encore envoyés, demande confirmation, puis les envoie un par un. Chaque envoi est noté dans `clips.json` : une relance n'envoie jamais deux fois le même clip. `--max 2` limite le nombre, `--oui` saute la confirmation.

Par défaut, les clips arrivent en **brouillon** dans la boîte de réception de l'application TikTok : on les relit et on appuie sur « Publier ». C'est le seul mode qui permet une publication publique sans faire valider l'application par TikTok. L'API ne transmet pas de légende en brouillon : elle est écrite dans un fichier `.txt` à côté de chaque clip, à coller au moment de publier. `--direct` publie sans passer par le brouillon, mais en privé tant que l'application n'est pas validée.

La légende est écrite par l'IA locale (une phrase qui donne envie, deux ou trois hashtags propres à la scène), suivie du lien de la chaîne (`Live : twitch.tv/vlad_cka`) et des hashtags du streamer, du jeu et de Twitch. Créditer la chaîne est honnête, et TikTok pénalise le contenu repris sans source.

### Le mode automatique

Le plus simple : **double-cliquer sur `clipper_une_chaine.bat`**, taper le nom de la chaîne (`vlad_cka`), et attendre. Le dossier des clips s'ouvre à la fin. Plusieurs chaînes se séparent par un espace ; Entrée seule reprend les chaînes de la dernière fois. Le nom peut aussi être l'adresse de la chaîne (`https://www.twitch.tv/vlad_cka`).

Pour le planificateur de tâches, ou avec l'envoi en brouillon :

```powershell
.\automatique.bat vlad_cka --envoyer
```

Il trouve le dernier live terminé de la chaîne (avec yt-dlp, sans compte Twitch), le télécharge en 1080p60, en tire 5 clips, et les envoie en brouillon si un compte TikTok est connecté. Un live encore en cours est laissé pour la fois suivante ; les lives déjà faits sont notés dans `cache\automatique.json` et jamais refaits ; un live en échec est retenté trois fois au plus. Chaque lancement s'ajoute à `output\automatique.log`.

| Option | Rôle |
|---|---|
| `--envoyer` | envoyer les clips en brouillon sur TikTok |
| `--nombre 5`, `--duree 60` | clips par live, durée minimale |
| `--lives 1` | lives traités au plus par lancement |
| `--qualite 1080p60` | qualité du téléchargement |
| `--avec-ocr` | lire le texte du jeu (une demi-heure de plus pour un live de trois heures) |
| `--supprimer-replay` | effacer la vidéo du live une fois clippée (environ 3 Go par heure) |

Compter environ une heure de calcul pour un live de trois heures. Pour le lancer chaque nuit à 4 h avec le planificateur de tâches de Windows :

```powershell
schtasks /Create /SC DAILY /ST 04:00 /TN "Clippeur Twitch" /TR "\"C:\chemin\vers\clippeur-twitch\automatique.bat\" vlad_cka --envoyer"
```

Le PC doit être allumé à cette heure-là. `schtasks /Delete /TN "Clippeur Twitch"` retire la tâche.

## Organisation du dépôt

| Chemin | Contenu |
|---|---|
| `clippeur_twitch/` | L'application, un module par étape : `chat.py`, `emotions.py`, `voix.py`, `paroles.py`, `gameplay.py`, `sons.py` (signaux), `selection.py` (note et choix des clips), `titres.py` (IA locale), `coupes.py`, `webcam.py`, `montage.py`, `sous_titres.py` (montage), `tiktok.py`, `publication.py`, `automatique.py` |
| `tests/` | Tests automatisés (pytest) |
| `index.html`, `assets/` | Page de présentation publiée sur GitHub Pages, ses couleurs (`tokens.css`), les mesures de la figure (`frise.js`) et l'image d'aperçu |
| `outils/` | `construire_frise.py`, qui régénère la figure à partir d'une analyse (`output\<replay>`), et `apercu.html`, la source de l'image d'aperçu |
| `*.bat` | Lancement en double-clic et mode automatique |

`replays/`, `cache/`, `output/` et `clips_finaux/` restent sur le PC : ils sont exclus de Git. La présentation montre un clip exporté par l'outil (`assets/clip.mp4`, version web du clip n° 1, publié avec l'accord du streamer) ; sa figure des signaux ne publie que des chiffres (courbes, horaires, notes).

## Droits

Publier le live de quelqu'un d'autre demande son accord.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```
