"""Rapport visuel d'une analyse : une page HTML avec la courbe de chaque signal et les clips retenus.

Elle sert à régler les poids : on voit d'un coup d'œil quel signal a fait choisir un clip, et quels
pics ont été laissés de côté.
"""

import html
import json
from pathlib import Path

import numpy as np

from clippeur_twitch import selection
from clippeur_twitch.video import format_horodatage

COULEURS = {"emotion": "#c2255c", "dialogue": "#d9480f", "chat": "#9146ff", "paroles": "#e6a700", "gameplay": "#1a9e5c", "sons": "#e0457b", "volume": "#4a90d9",
            "globale": "#111111"}
LIBELLES = {"emotion": "Émotion", "dialogue": "Dialogue", "chat": "Chat", "paroles": "Paroles", "gameplay": "Gameplay", "sons": "Sons", "volume": "Volume",
            "globale": "Note globale"}
POINTS_MAX = 1800  # au-delà, la courbe est résumée (maximum par tranche) pour rester lisible et légère


def _resumer(valeurs: np.ndarray, pas: int) -> list[float]:
    n = len(valeurs) // pas * pas
    if n == 0:
        return [round(float(v), 3) for v in valeurs]
    return [round(float(v), 3) for v in valeurs[:n].reshape(-1, pas).max(axis=1)]


def ecrire(video: Path, analyse: dict, destination: Path, fichiers: list[dict] | None = None) -> Path:
    duree = len(analyse["globale"])
    pas = max(1, int(np.ceil(duree / POINTS_MAX)))
    total = sum(selection.POIDS[n] for n in analyse["notes"])
    courbes = [{"nom": "globale", "libelle": LIBELLES["globale"], "couleur": COULEURS["globale"],
                "valeurs": _resumer(selection._moyenne_glissante(analyse["globale"], selection.LISSAGE_NOTE), pas)}]
    for nom, valeurs in analyse["notes"].items():
        courbes.append({"nom": nom, "libelle": f"{LIBELLES[nom]} ({selection.POIDS[nom] / total:.0%})",
                        "couleur": COULEURS[nom], "valeurs": _resumer(valeurs, pas)})
    par_numero = {f["numero"]: f["fichier"] for f in (fichiers or [])}
    clips = [{"numero": c["numero"], "debut": c["debut"], "fin": c["fin"], "pic": c["pic"], "note": c["note"],
              "type": c["type"]} for c in analyse["clips"]]
    donnees = json.dumps({"pas": pas, "duree": duree, "courbes": courbes, "clips": clips}, ensure_ascii=False)

    lignes = []
    for c in analyse["clips"]:
        fichier = par_numero.get(c["numero"])
        lien = f'<a href="{html.escape(fichier)}">ouvrir</a>' if fichier else ""
        lignes.append(
            f"<tr><td>{c['numero']}</td><td>{format_horodatage(c['debut'])} → {format_horodatage(c['fin'])}</td>"
            f"<td>{c['note']:.2f}</td><td>{html.escape(c['type'])}</td>"
            f"<td><strong>{html.escape(c.get('titre_affiche', ''))}</strong><br>{html.escape(c['raison'])}"
            + (f"<br>IA {c['interet']}/10 : {html.escape(c.get('pourquoi', ''))}" if "interet" in c else "")
            + (f"<br><em>« {html.escape(c['accroche'])} »</em>" if c["accroche"] else "")
            + f"</td><td>{lien}</td></tr>")
    expressions = "".join(
        f"<tr><td>{format_horodatage(e['temps'])}</td><td>{html.escape(e['famille'])}</td>"
        f"<td>{html.escape(e['expression'])}</td><td>{html.escape(e['phrase'][:140])}</td></tr>"
        for e in analyse["expressions"] if e["poids"] >= 0.6)
    evenements = "".join(
        f"<tr><td>{format_horodatage(e['temps'])}</td><td>{html.escape(e['type'])}</td>"
        f"<td>{html.escape(e.get('texte', ''))}</td></tr>" for e in analyse["evenements"])

    page = f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>Rapport — {html.escape(video.stem)}</title>
<style>
body {{ font: 15px/1.5 system-ui, sans-serif; margin: 24px auto; max-width: 1200px; padding: 0 16px; color: #1a1a1a; }}
h1 {{ font-size: 20px; }} h2 {{ font-size: 16px; margin-top: 28px; }}
canvas {{ width: 100%; height: 110px; display: block; border-bottom: 1px solid #ddd; }}
.courbe {{ margin-top: 10px; }} .courbe span {{ font-weight: 600; font-size: 13px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
td, th {{ text-align: left; padding: 5px 8px; border-bottom: 1px solid #e5e5e5; vertical-align: top; }}
details {{ margin-top: 16px; }} summary {{ cursor: pointer; font-weight: 600; }}
.legende {{ color: #666; font-size: 13px; }}
</style></head><body>
<h1>Rapport d'analyse — {html.escape(video.name)}</h1>
<p class="legende">Bandes jaunes : clips retenus (numéro en haut). Trait rouge : le pic. Chaque courbe va de 0 à 1.
Le pourcentage est le poids du signal dans la note, réglable en haut de <code>selection.py</code>.</p>
<div id="courbes"></div>
<h2>Clips retenus</h2>
<table><tr><th>N°</th><th>Passage</th><th>Note</th><th>Type</th><th>Pourquoi</th><th>Fichier</th></tr>
{''.join(lignes)}</table>
<details><summary>Tournures de phrases repérées ({sum(e['poids'] >= 0.6 for e in analyse['expressions'])})</summary>
<table><tr><th>Instant</th><th>Famille</th><th>Expression</th><th>Phrase</th></tr>{expressions}</table></details>
<details><summary>Événements dans le jeu ({len(analyse['evenements'])})</summary>
<table><tr><th>Instant</th><th>Type</th><th>Texte lu</th></tr>{evenements}</table></details>
<script>
const d = {donnees};
const zone = document.getElementById("courbes");
function heure(s) {{ s = Math.round(s); const z = n => String(n).padStart(2, "0");
  return z(Math.floor(s / 3600)) + ":" + z(Math.floor(s % 3600 / 60)) + ":" + z(s % 60); }}
for (const c of d.courbes) {{
  const bloc = document.createElement("div"); bloc.className = "courbe";
  bloc.innerHTML = `<span style="color:${{c.couleur}}">${{c.libelle}}</span>`;
  const toile = document.createElement("canvas"); bloc.appendChild(toile); zone.appendChild(bloc);
  const L = toile.width = toile.clientWidth * 2, H = toile.height = 220, g = toile.getContext("2d");
  const x = s => s / d.duree * L;
  g.fillStyle = "rgba(255, 200, 0, 0.28)";
  for (const k of d.clips) g.fillRect(x(k.debut), 0, Math.max(2, x(k.fin) - x(k.debut)), H);
  g.strokeStyle = "rgba(220, 30, 30, 0.8)"; g.lineWidth = 2;
  for (const k of d.clips) {{ g.beginPath(); g.moveTo(x(k.pic), 0); g.lineTo(x(k.pic), H); g.stroke(); }}
  g.beginPath(); g.moveTo(0, H);
  c.valeurs.forEach((v, i) => g.lineTo(x(i * d.pas), H - v * (H - 26)));
  g.lineTo(L, H); g.closePath(); g.fillStyle = c.couleur + "55"; g.fill();
  g.strokeStyle = c.couleur; g.lineWidth = 2; g.stroke();
  g.fillStyle = "#333"; g.font = "22px system-ui";
  if (c.nom === "globale") for (const k of d.clips) g.fillText(k.numero, x(k.debut) + 4, 22);
  toile.title = "";
  toile.addEventListener("mousemove", e => {{
    const s = e.offsetX / toile.clientWidth * d.duree, i = Math.min(c.valeurs.length - 1, Math.floor(s / d.pas));
    toile.title = heure(s) + " — " + c.valeurs[i].toFixed(2); }});
}}
</script></body></html>"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(page, encoding="utf-8")
    return destination
