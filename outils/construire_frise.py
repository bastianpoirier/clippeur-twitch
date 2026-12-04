r"""Régénère assets/frise.js, les mesures de la figure de la page de présentation (index.html).

Lit le rapport et la liste des clips écrits par `analyser` ou `clipper`, et n'en garde que des nombres :
les courbes des signaux, les bornes et la note de chaque clip, son type. Ni image, ni paroles, ni nom
de chaîne ne sont publiés.

    .\.venv\Scripts\python.exe outils\construire_frise.py output\2927075582
"""

import json
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
POINTS = 400  # largeur de la figure : au-delà, on ne voit plus la différence


def _resumer(valeurs: list[float], points: int) -> list[float]:
    pas = max(1, -(-len(valeurs) // points))
    return [round(max(valeurs[i:i + pas]), 3) for i in range(0, len(valeurs), pas)]


def _raison(texte: str) -> str:
    """Retire les paroles citées (« … ») : la raison garde les signaux, pas ce qui a été dit."""
    texte = re.sub(r"paroles : (« [^»]* »,? ?)+", "paroles, ", texte)
    texte = re.sub(r"\s*\[.*?\]", "", texte)
    return re.sub(r",\s*,", ",", texte).strip(" ,")


def main(dossier: Path) -> None:
    page = (dossier / "rapport.html").read_text(encoding="utf-8")
    rapport, _ = json.JSONDecoder().raw_decode(page[page.index('{"pas"'):])
    clips = json.loads((dossier / "clips.json").read_text(encoding="utf-8"))["clips"]

    pas = rapport["pas"]
    courbes = {c["nom"]: _resumer(c["valeurs"], POINTS) for c in rapport["courbes"]}
    seconde_par_point = pas * -(-len(rapport["courbes"][0]["valeurs"]) // POINTS)
    frise = {
        "duree": rapport["duree"],
        "pas": seconde_par_point,
        "pistes": courbes,
        "clips": [{"numero": c["numero"], "debut": round(c["debut"]), "fin": round(c["fin"]), "pic": round(c["pic"]),
                   "note": c["note"], "interet": c.get("interet"), "type": c["type"],
                   "note_signaux": c.get("note_signaux"),
                   # note = 0,6 × intérêt / 10 + 0,4 × signaux ramenés au meilleur candidat : les deux parts
                   "part_ia": round(0.6 * c["interet"] / 10, 3) if c.get("interet") is not None else None,
                   "part_signaux": round(c["note"] - 0.6 * c["interet"] / 10, 3) if c.get("interet") is not None else None,
                   "blancs": c.get("blancs_retires", 0), "raison": _raison(c["raison"])} for c in clips],
    }
    sortie = RACINE / "assets" / "frise.js"
    sortie.write_text("// Généré par outils/construire_frise.py : ne pas modifier à la main.\n"
                      f"window.FRISE = {json.dumps(frise, ensure_ascii=False)};\n", encoding="utf-8")
    print(f"{sortie} : {len(clips)} clips, {len(courbes)} courbes")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE / "output" / "2927075582")
