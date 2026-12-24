"""Ce que fait `pos_weight`, sur des nombres fabriqués."""
import torch
from torch import nn

from train_pneumonia_pytorch import poids_positif

# Une variable qui sépare mal les deux classes, avec trois malades pour un sain.
generateur = torch.Generator().manual_seed(0)
y = torch.cat([torch.zeros(1000), torch.ones(3000)])
x = torch.randn(4000, generator=generateur) + 1.5 * y


def rappel_et_precision(poids):
    modele = nn.Linear(1, 1)
    nn.init.zeros_(modele.weight)
    nn.init.zeros_(modele.bias)
    perte = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([poids]))
    optimiseur = torch.optim.LBFGS(modele.parameters(), lr=0.5, max_iter=200)

    def pas():
        optimiseur.zero_grad()
        valeur = perte(modele(x[:, None]).squeeze(1), y)
        valeur.backward()
        return valeur

    optimiseur.step(pas)
    predit = (modele(x[:, None]).squeeze(1) > 0).float()
    vrais_positifs = (predit * y).sum()
    return (vrais_positifs / y.sum()).item(), (vrais_positifs / predit.sum()).item()


def test_les_deux_classes_pesent_autant():
    poids = poids_positif([0] * 1000 + [1] * 3000)
    assert poids * 3000 == 1000


def test_un_poids_inferieur_a_1_baisse_le_rappel():
    rappel_equilibre, precision_equilibre = rappel_et_precision(poids_positif(y.int().tolist()))
    rappel_neutre, precision_neutre = rappel_et_precision(1.0)
    assert rappel_equilibre < rappel_neutre - 0.1
    assert precision_equilibre > precision_neutre
