"""La page de test normalise les radios comme à l'entraînement, pas avec les valeurs ImageNet."""
import artefacts_pneumonia as art


def test_modele_sans_fichier_de_reglages(tmp_path):
    reglages = art.charger_reglages(str(tmp_path / "ancien.pth"))
    assert reglages["mean"] == [0.4823] * 3 and reglages["std"] == [0.2367] * 3


def test_reglages_relus_a_cote_du_modele(tmp_path):
    (tmp_path / "m.json").write_text('{"img_size": 64, "mean": [0.5], "std": [0.2]}')
    assert art.charger_reglages(str(tmp_path / "m.pth")) == {"img_size": 64, "mean": [0.5], "std": [0.2]}
