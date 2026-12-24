"""L'entraînement complet tourne, sur de petites radios fabriquées (bruit), sans rien télécharger."""
import numpy as np
from PIL import Image
from torchvision import models

import artefacts_pneumonia as art
import train_pneumonia_pytorch as trainer


def fabriquer_radios(racine):
    rng = np.random.default_rng(0)
    noms = {
        "NORMAL": [f"IM-{p:04d}-{i:04d}.jpeg" for p in range(8) for i in (1, 2)],
        "PNEUMONIA": [f"person{p}_bacteria_{p * 10 + i}.jpeg" for p in range(20) for i in (1, 2)],
    }
    for lot in ("train", "val", "test"):
        for classe, fichiers in noms.items():
            dossier = racine / lot / classe
            dossier.mkdir(parents=True)
            for nom in fichiers if lot == "train" else fichiers[:2]:
                Image.fromarray(rng.integers(0, 255, (64, 64), dtype=np.uint8)).save(dossier / nom)


def test_entrainement_de_bout_en_bout(tmp_path, monkeypatch):
    original = models.efficientnet_b4
    monkeypatch.setattr(models, "efficientnet_b4", lambda weights=None: original(weights=None))
    fabriquer_radios(tmp_path / "radios")
    monkeypatch.chdir(tmp_path)

    trainer.main(data_dir=str(tmp_path / "radios"), img_size=64, epochs_phase_1=1, epochs_phase_2=1)

    assert list((tmp_path / "modèles").glob("*_pneumonia_model_b4.pth"))
    assert list((tmp_path / "pneumonia_results").glob("*/evaluation_report.txt"))
    modele = next((tmp_path / "modèles").glob("*_pneumonia_model_b4.pth"))
    reglages = art.charger_reglages(str(modele))
    assert reglages["img_size"] == 64
    assert reglages["mean"] != art.REGLAGES_PAR_DEFAUT["mean"]
