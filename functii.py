import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


def nan_replace_df(t):
    for c in t.columns:
        if any(t[c].isna()):
            if is_numeric_dtype(t[c]):
                t.fillna({c: t[c].mean()}, inplace=True)
            else:
                t.fillna({c: t[c].mode()[0]}, inplace=True)


def tabelare_varianta(alpha):
    m = len(alpha)
    t = pd.DataFrame(index=["C" + str(i + 1) for i in range(m)])
    t["Varianta"] = alpha
    t["Varianta cumulata"] = np.cumsum(alpha)
    varianta_totala = sum(alpha)
    t["Procent varianta"] = alpha * 100 / varianta_totala
    t["Procent cumulat"] = np.cumsum(t["Procent varianta"])
    return t


def salvare_ndarray(x, nume_linii, nume_coloane, nume_index="", nume_fisier_output="out.csv"):
    temp = pd.DataFrame(x, nume_linii, nume_coloane)
    temp.index.name = nume_index
    temp.to_csv(nume_fisier_output)
    return temp


def tabelare_varianta_factori(varianta):
    alpha = varianta[0]
    t = pd.DataFrame(
        data={
            "Varianta": alpha,
            "Varianta cumulata": np.cumsum(alpha),
            "Procent varianta": varianta[1] * 100,
            "Procent cumulat": varianta[2] * 100
        }, index=["F" + str(i) for i in range(1, len(alpha) + 1)]
    )
    return t
