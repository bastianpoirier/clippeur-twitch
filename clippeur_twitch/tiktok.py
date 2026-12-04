"""Envoi d'un clip sur TikTok avec l'API officielle (Content Posting API).

Il faut une application créée sur https://developers.tiktok.com, avec les produits « Login Kit » et
« Content Posting API », et ses identifiants dans le fichier .env :

    TIKTOK_CLIENT_KEY=...
    TIKTOK_CLIENT_SECRET=...

Deux façons d'envoyer :
- brouillon (par défaut) : le clip arrive dans la boîte de réception de l'application TikTok, où l'on
  choisit la description et où l'on publie soi-même. Autorisation « video.upload ».
- direct : le clip est publié tout de suite. Autorisation « video.publish ». Tant que TikTok n'a pas
  validé l'application (audit), une publication directe reste privée.
"""

import hashlib
import json
import os
import secrets
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import requests
from dotenv import load_dotenv

from clippeur_twitch.video import RACINE

FICHIER_ENV = RACINE / ".env"
FICHIER_JETONS = RACINE / "cache" / "tiktok_jetons.json"  # exclu de Git
API = "https://open.tiktokapis.com/v2"
PORT_RETOUR = 8765
ADRESSE_RETOUR = f"http://localhost:{PORT_RETOUR}/callback/"
AUTORISATIONS = "user.info.basic,video.upload,video.publish"

Mo = 1024 * 1024
MORCEAU = 10 * Mo  # TikTok accepte des morceaux de 5 à 64 Mo
CONFIDENTIALITES = ("SELF_ONLY", "MUTUAL_FOLLOW_FRIENDS", "FOLLOWER_OF_CREATOR", "PUBLIC_TO_EVERYONE")


class ErreurTikTok(Exception):
    pass


def _identifiants() -> tuple[str, str]:
    load_dotenv(FICHIER_ENV, override=True)
    cle, secret = os.environ.get("TIKTOK_CLIENT_KEY"), os.environ.get("TIKTOK_CLIENT_SECRET")
    if not cle or not secret:
        raise ErreurTikTok("TIKTOK_CLIENT_KEY et TIKTOK_CLIENT_SECRET sont à renseigner dans le fichier .env "
                           "(voir .env.exemple).")
    return cle, secret


def _enregistrer_jetons(reponse: dict) -> dict:
    if "access_token" not in reponse:
        raise ErreurTikTok(f"TikTok a refusé la connexion : {reponse.get('error_description') or reponse}")
    jetons = {"access_token": reponse["access_token"], "refresh_token": reponse["refresh_token"],
              "expire": time.time() + int(reponse.get("expires_in", 0)) - 60}
    FICHIER_JETONS.parent.mkdir(parents=True, exist_ok=True)
    FICHIER_JETONS.write_text(json.dumps(jetons), encoding="utf-8")
    return jetons


def _demander_jetons(champs: dict) -> dict:
    cle, secret = _identifiants()
    reponse = requests.post(f"{API}/oauth/token/", data={"client_key": cle, "client_secret": secret, **champs},
                            timeout=30)
    return _enregistrer_jetons(reponse.json())


def connecter() -> None:
    """Ouvre la page d'autorisation de TikTok dans le navigateur et garde les jetons obtenus."""
    cle, _ = _identifiants()
    etat, verificateur = secrets.token_urlsafe(16), secrets.token_urlsafe(48)
    # Particularité de TikTok : l'empreinte du vérificateur est attendue en hexadécimal.
    empreinte = hashlib.sha256(verificateur.encode()).hexdigest()
    recu = {}

    class Retour(BaseHTTPRequestHandler):
        def do_GET(self):
            recu.update({k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write("Connexion reçue : vous pouvez fermer cet onglet.".encode())

        def log_message(self, *args):
            pass

    serveur = HTTPServer(("localhost", PORT_RETOUR), Retour)
    serveur.timeout = 300
    webbrowser.open("https://www.tiktok.com/v2/auth/authorize/?" + urllib.parse.urlencode({
        "client_key": cle, "scope": AUTORISATIONS, "response_type": "code", "redirect_uri": ADRESSE_RETOUR,
        "state": etat, "code_challenge": empreinte, "code_challenge_method": "S256"}))
    print("Autorisez l'application dans le navigateur (5 minutes)...")
    while "code" not in recu and "error" not in recu:
        avant = len(recu)
        serveur.handle_request()
        if len(recu) == avant:
            break  # délai dépassé
    serveur.server_close()
    if recu.get("state") != etat or "code" not in recu:
        raise ErreurTikTok(f"Connexion annulée ou refusée : {recu.get('error_description') or 'aucune réponse'}")
    _demander_jetons({"code": recu["code"], "grant_type": "authorization_code", "redirect_uri": ADRESSE_RETOUR,
                      "code_verifier": verificateur})
    print("Compte TikTok connecté.")


def jeton() -> str:
    """Jeton d'accès valide ; il est renouvelé tout seul quand il a expiré (au bout de 24 h)."""
    if not FICHIER_JETONS.is_file():
        raise ErreurTikTok("Aucun compte connecté : lancer d'abord « python -m clippeur_twitch tiktok-connexion ».")
    jetons = json.loads(FICHIER_JETONS.read_text(encoding="utf-8"))
    if time.time() >= jetons["expire"]:
        jetons = _demander_jetons({"grant_type": "refresh_token", "refresh_token": jetons["refresh_token"]})
    return jetons["access_token"]


def _appel(chemin: str, corps: dict) -> dict:
    reponse = requests.post(f"{API}{chemin}", json=corps, timeout=60, headers={
        "Authorization": f"Bearer {jeton()}", "Content-Type": "application/json; charset=UTF-8"}).json()
    erreur = reponse.get("error") or {}
    if erreur.get("code") not in (None, "ok"):
        raise ErreurTikTok(f"{erreur.get('code')} : {erreur.get('message')}")
    return reponse.get("data") or {}


def decoupage(taille: int) -> tuple[int, int]:
    """(taille d'un morceau, nombre de morceaux). Le dernier morceau contient le reste, comme le demande TikTok."""
    if taille <= 64 * Mo:
        return taille, 1
    return MORCEAU, taille // MORCEAU


def _televerser(adresse: str, fichier: Path, suivi=None) -> None:
    taille = fichier.stat().st_size
    morceau, nombre = decoupage(taille)
    with open(fichier, "rb") as f:
        for i in range(nombre):
            debut = i * morceau
            donnees = f.read() if i == nombre - 1 else f.read(morceau)
            reponse = requests.put(adresse, data=donnees, timeout=600, headers={
                "Content-Type": "video/mp4", "Content-Length": str(len(donnees)),
                "Content-Range": f"bytes {debut}-{debut + len(donnees) - 1}/{taille}"})
            if reponse.status_code not in (200, 201, 206):
                raise ErreurTikTok(f"Envoi interrompu (HTTP {reponse.status_code}) : {reponse.text[:300]}")
            if suivi:
                suivi("Envoi vers TikTok", (i + 1) / nombre * 100)


def envoyer(fichier: Path, titre: str = "", direct: bool = False, confidentialite: str = "SELF_ONLY",
            suivi=None) -> str:
    """Envoie un clip et renvoie son identifiant de publication."""
    taille = fichier.stat().st_size
    morceau, nombre = decoupage(taille)
    source = {"source": "FILE_UPLOAD", "video_size": taille, "chunk_size": morceau, "total_chunk_count": nombre}
    if direct:
        if confidentialite not in CONFIDENTIALITES:
            raise ErreurTikTok(f"Confidentialité inconnue : {confidentialite}")
        # TikTok impose de demander d'abord ce que ce compte a le droit de faire.
        permis = _appel("/post/publish/creator_info/query/", {}).get("privacy_level_options") or []
        if confidentialite not in permis:
            raise ErreurTikTok(f"Ce compte n'autorise pas « {confidentialite} ». Choix possibles : {', '.join(permis)}")
        donnees = _appel("/post/publish/video/init/", {
            "post_info": {"title": titre[:2200], "privacy_level": confidentialite},
            "source_info": source})
    else:
        donnees = _appel("/post/publish/inbox/video/init/", {"source_info": source})
    _televerser(donnees["upload_url"], fichier, suivi)
    return donnees["publish_id"]


def etat(identifiant: str) -> dict:
    """Où en est TikTok : PROCESSING_UPLOAD, SEND_TO_USER_INBOX, PUBLISH_COMPLETE, FAILED..."""
    return _appel("/post/publish/status/fetch/", {"publish_id": identifiant})
