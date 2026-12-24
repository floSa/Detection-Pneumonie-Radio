import artefacts_pneumonia as art


def test_intervalle_wilson():
    bas, haut = art.intervalle_wilson(361, 390)
    assert 0.89 < bas < 0.90 and 0.94 < haut < 0.95


def test_rapport_donne_specificite_et_repere_trivial(tmp_path):
    y = [0] * 4 + [1] * 6
    p = [0.1, 0.2, 0.3, 0.9, 0.2, 0.6, 0.7, 0.8, 0.9, 0.95]
    art.save_evaluation_report(y, [int(v > 0.5) for v in p], p, ["NORMAL", "PNEUMONIA"], str(tmp_path))
    texte = (tmp_path / "evaluation_report.txt").read_text(encoding="utf-8")
    assert "Specificity: 0.7500" in texte
    assert "Malades manqués : 1 sur 6 | Fausses alertes : 1 sur 4" in texte
    assert "toujours PNEUMONIA donne 0.6000" in texte
