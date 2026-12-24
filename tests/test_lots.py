from lots import cle_patient, separer_par_patient


def radios():
    pneumonies = [(f"d/PNEUMONIA/person{p}_bacteria_{p * 10 + i}.jpeg", 1) for p in range(60) for i in range(3)]
    virus = [(f"d/PNEUMONIA/person{p}_virus_{p}.jpeg", 1) for p in range(60)]
    normales = [(f"d/NORMAL/IM-{p:04d}-{i:04d}.jpeg", 0) for p in range(40) for i in (1, 2)]
    return pneumonies + virus + normales


def test_cle_patient():
    assert cle_patient("d/PNEUMONIA/person12_virus_34.jpeg") == cle_patient("d/PNEUMONIA/person12_bacteria_9.jpeg")
    assert cle_patient("d/NORMAL/IM-0115-0001.jpeg") != cle_patient("d/NORMAL/NORMAL2-IM-0115-0001.jpeg")


def test_aucun_patient_des_deux_cotes():
    tout = radios()
    appr, val = separer_par_patient(tout)
    assert not {cle_patient(c) for c, _ in appr} & {cle_patient(c) for c, _ in val}
    assert sorted(appr + val) == sorted(tout)


def test_les_deux_classes_en_validation():
    tout = radios()
    _, val = separer_par_patient(tout)
    for classe in (0, 1):
        part = sum(y == classe for _, y in val) / sum(y == classe for _, y in tout)
        assert 0.12 < part < 0.20
