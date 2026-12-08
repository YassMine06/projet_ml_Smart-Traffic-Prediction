"""
Générateur du support PowerPoint (soutenance 10 min, données réelles UCI).

=============================================================================
PROJET MACHINE LEARNING S3 — SMART TRAFFIC PREDICTION
Responsable de groupe : MAJOCH Yassmine | GLSID
  - MAJOCH Yassmine  | GLSID
  - KANBOUCH Ikram   | GLSID
  - MONYBE Lina      | CCN
  - CHATAR Imane     | CCN
=============================================================================
"""

import os
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NAVY = RGBColor(0x0F, 0x2B, 0x5C)
SLATE = RGBColor(0x47, 0x55, 0x69)


def add_title(slide, title, subtitle=None):
    slide.shapes.title.text = title
    for run in slide.shapes.title.text_frame.paragraphs[0].runs:
        run.font.size, run.font.bold, run.font.color.rgb = Pt(30), True, NAVY
    if subtitle:
        box = slide.placeholders[1]
        box.text = subtitle
        for p in box.text_frame.paragraphs:
            for run in p.runs:
                run.font.size, run.font.color.rgb = Pt(16), SLATE


def add_bullets(slide, bullets, size=19):
    tf = slide.placeholders[1].text_frame
    tf.clear()
    for i, item in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text, p.space_after = item, Pt(8)
        for run in p.runs:
            run.font.size, run.font.color.rgb = Pt(size), RGBColor(0x1E, 0x29, 0x3B)


def add_table(slide, rows, headers):
    table = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(1.2), Inches(1.8),
                                   Inches(10.5), Inches(3.6)).table
    for j, h in enumerate(headers):
        cell = table.cell(0, j); cell.text = h
        for p in cell.text_frame.paragraphs:
            for run in p.runs:
                run.font.bold, run.font.size, run.font.color.rgb = True, Pt(16), NAVY
    for i, row in enumerate(rows, 1):
        for j, value in enumerate(row):
            cell = table.cell(i, j); cell.text = str(value)
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(15)


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    title_layout = prs.slide_layouts[1]

    s = prs.slides.add_slide(title_layout)
    add_title(s, "Smart Traffic Prediction",
              "Régression linéaire from scratch sur données UCI réelles — Projet ML S3")
    s.placeholders[1].text_frame.add_paragraph().text = (
        "Responsable : MAJOCH Yassmine (GLSID) | KANBOUCH Ikram (GLSID), MONYBE Lina (CCN), CHATAR Imane (CCN)")

    s = prs.slides.add_slide(title_layout)
    add_title(s, "1. Le jeu de données réel (UCI)")
    add_bullets(s, [
        "Metro Interstate Traffic Volume — Hogue (2018), UCI ML Repository",
        "48 204 observations horaires, I-94 à Minneapolis",
        "Octobre 2012 → septembre 2018",
        "Heure, jour, mois, météo, température, pluie, neige, nébulosité, férié",
        "Cible : 0 à 7 280 véhicules/heure (moyenne 3 260)",
    ])

    s = prs.slides.add_slide(title_layout)
    add_title(s, "2. Analyse exploratoire")
    add_bullets(s, [
        "Deux pics nets : 7h–9h et surtout 16h–19h en semaine",
        "Trafic très faible la nuit, le week-end et les jours fériés",
        "Neige, pluie et brouillard réduisent le volume",
        "Forte variabilité : motifs complexes à capter",
    ])

    s = prs.slides.add_slide(title_layout)
    add_title(s, "3. Ingénierie des variables")
    add_bullets(s, [
        "One-hot : heure (23), jour (6), mois (11), meteo (10)",
        "MorningRush, EveningRush, week-end, lundi, vendredi, dimanche",
        "IsRaining, IsSnowing, TempHot, TempCold, nebulosite",
        "StandardScaler maison : z = (x - mu) / sigma",
        "Split des indices AVANT l'ajustement du scaler et de l'encodeur (anti-fuite)",
        "88 variables (dont 24 interactions heure x week-end)",
    ])

    s = prs.slides.add_slide(title_layout)
    add_title(s, "4. Fondements mathématiques")
    add_bullets(s, [
        "Modele : y_hat = X . W + b",
        "Cout : J(W,b) = 1/(2m) * somme( (y_hat_i - y_i)^2 )",
        "Gradient : nabla_W J = (1/m) X^T (y_hat - y)",
        "Gradient biais : nabla_b J = (1/m) somme(y_hat_i - y_i)",
        "Mise a jour : W := W - alpha * nabla_W J",
        "Implementation vectorisee en NumPy, sans sklearn",
    ])

    s = prs.slides.add_slide(title_layout)
    add_title(s, "5. Entrainement et convergence")
    add_bullets(s, [
        "alpha = 0,05 — 1 500 iterations — descente de gradient batch",
        "Cout : 7 274 596 -> 132 954",
        "Convergence rapide puis stabilisation",
        "Variables dominantes : pointe du soir, week-end, meteo",
        "Ablation reelle (meme jeu de test) : sans interactions R2 = 83,76 %, RMSE = 801,38",
        "Illustration video realisee avec Manim",
        "Validation croisee 5-fold : R2 moyen 93,28 % +/- 0,35 %",
    ])

    s = prs.slides.add_slide(prs.slide_layouts[6])
    tb = s.shapes.add_textbox(Inches(0.8), Inches(0.5), Inches(11.5), Inches(0.8))
    p = tb.text_frame.paragraphs[0]
    p.text = "6. Resultats (9 640 observations de test)"
    p.runs[0].font.size, p.runs[0].font.bold, p.runs[0].font.color.rgb = Pt(28), True, NAVY
    add_table(s,
              [["MSE", "257 236,2", "256 101,5"],
               ["RMSE", "507,18", "506,06"],
               ["MAE", "322,03", "319,17"],
               ["R²", "93,49 %", "93,52 %"]],
              ["Metrique", "From Scratch", "Scikit-Learn"])

    tb2 = s.shapes.add_textbox(Inches(1.2), Inches(5.7), Inches(10.5), Inches(1.2))
    p2 = tb2.text_frame.paragraphs[0]
    p2.text = ("Ecart relatif <= 0,9 % sur chaque metrique (0,44 % MSE, 0,22 % RMSE, "
               "0,90 % MAE, 0,03 % R2). Scikit-Learn resout les equations normales ; "
               "nous arretons la descente de gradient a 1 500 iterations.")
    p2.runs[0].font.size, p2.runs[0].font.color.rgb = Pt(14), SLATE

    s = prs.slides.add_slide(title_layout)
    add_title(s, "7. Application et interet")
    add_bullets(s, [
        "Application Streamlit : heure, jour, mois, meteo, temperature, pluie, neige",
        "Sortie : volume estime + niveau (fluide a embouteillage)",
        "Contribution de chaque variable en temps reel",
        "Carte de chaleur reelle heure x jour et impact meteo",
        "Villes intelligentes : panneaux dynamiques, transport durable",
    ])

    s = prs.slides.add_slide(title_layout)
    add_title(s, "Conclusion")
    add_bullets(s, [
        "Regression lineaire multiple 100 % from scratch",
        "Jeu de donnees reel UCI (48 204 observations)",
        "Notebook execute + video Manim + application interactive",
        "R2 = 93,49 % — ecart <= 0,9 % avec Scikit-Learn, sans aucune fuite de donnees",
        "Merci pour votre attention — questions ?",
    ])

    out = os.path.join(BASE_DIR, "Soutenance_Projet_ML_10min.pptx")
    prs.save(out)
    print(f"PowerPoint généré : {out} ({len(prs.slides)} diapositives)")


if __name__ == "__main__":
    main()
