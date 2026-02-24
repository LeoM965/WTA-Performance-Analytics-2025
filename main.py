import sys
import numpy as np
import pandas as pd

from functii import nan_replace_df
from grafice import show
from pca_analysis import run_pca
from factor_analysis import run_factor_analysis

pd.set_option("display.max_columns", None)
np.set_printoptions(3, sys.maxsize, suppress=True)

t = pd.read_csv("data/WTA_Players_Stats_2025.csv")
nan_replace_df(t)

variabile_observate = ['Aces', 'Double_Faults', 'First_Serve_Percentage', 'First_Serve_Points_Won', 
                       'Second_Serve_Percentage', 'Service_Points_Won_Percentage', 'Break_Points_Saved_Percentage', 
                       'Service_Games_Won', 'First_Return_Points_Won', 'Second_Return_Points_Won', 
                       'Return_Games_Won', 'Break_Points_Converted_Percentage', 'Return_Points_Won_Percentage']
labels = t['Player'].values

print("TITLU PROIECT: Analiza Multidimensională a Performanței Jucătoarelor WTA 2025")
print("\nDataset: WTA Players Stats 2025")
print(f"Dimensiuni: {t.shape[0]} jucatoare x {t.shape[1]} variabile")
print(f"Variabile analizate: {variabile_observate}")

run_pca(t, variabile_observate, labels)

run_factor_analysis(t, variabile_observate, labels)

show()
