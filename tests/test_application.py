"""La page de test normalise les radios comme à l'entraînement, pas avec les valeurs ImageNet."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

import artefacts_pneumonia as art


def test_modele_sans_fichier_de_reglages(tmp_path):
    reglages = art.charger_reglages(str(tmp_path / "ancien.pth"))
    assert reglages["mean"] == [0.4823] * 3 and reglages["std"] == [0.2367] * 3


def test_reglages_relus_a_cote_du_modele(tmp_path):
    (tmp_path / "m.json").write_text('{"img_size": 64, "mean": [0.5], "std": [0.2]}')
    assert art.charger_reglages(str(tmp_path / "m.pth")) == {"img_size": 64, "mean": [0.5], "std": [0.2]}


def test_chaque_page_affiche_l_avertissement():
    racine = Path(__file__).resolve().parent.parent / "streamlit_app"
    pages = [racine / "Home.py", *sorted((racine / "pages").glob("*.py"))]
    assert len(pages) == 3
    for page in pages:
        app = AppTest.from_file(str(page), default_timeout=60).run()
        assert not app.exception, page.name
        assert any("pas un outil médical" in w.value for w in app.warning), page.name
