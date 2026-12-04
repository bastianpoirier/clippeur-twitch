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
MARGE_ZOOM = 15  # secondes montrées après la fin du clip dans la vue rapprochée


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
                   "blancs": c.get("blancs_retires", 0), "raison": _raison(c["raison"]),
                   # Passages du live dans l'ordre où le clip les montre : l'accroche, puis les plans sans les blancs.
                   # La page s'en sert pour faire avancer la tête de lecture au rythme de la vidéo.
                   "montage": [[round(a, 2), round(b, 2)] for a, b in
                               ([(c["accroche_visuelle"]["debut"], c["accroche_visuelle"]["fin"])]
                                if c.get("accroche_visuelle") else []) + [tuple(p) for p in c.get("plans", [])]]}
                  for c in clips],
    }
    # Vue rapprochée autour du clip n° 1 (celui de la vidéo de la page), à la pleine précision du rapport.
    premier = clips[0]
    # Elle commence au début du clip : la tête de lecture part du bord gauche quand la vidéo démarre.
    debut, fin = premier["debut"], min(rapport["duree"], premier["fin"] + MARGE_ZOOM)
    i, j = int(debut // pas), int(-(-fin // pas))
    frise["zoom"] = {"debut": i * pas, "fin": j * pas, "pas": pas,
                     "pistes": {c["nom"]: c["valeurs"][i:j] for c in rapport["courbes"]}}
    sortie = RACINE / "assets" / "frise.js"
    sortie.write_text("// Généré par outils/construire_frise.py : ne pas modifier à la main.\n"
                      f"window.FRISE = {json.dumps(frise, ensure_ascii=False)};\n", encoding="utf-8")
    print(f"{sortie} : {len(clips)} clips, {len(courbes)} courbes")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RACINE / "output" / "2927075582")
