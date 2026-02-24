import sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

from functii import tabelare_varianta, salvare_ndarray
from grafice import plot_varianta, corelograma, plot_scoruri_corelatii, harta_scoruri

pd.set_option("display.max_columns", None)
np.set_printoptions(3, sys.maxsize, suppress=True)


def run_pca(t, variabile_observate, labels=None, output_dir="data_out", graphics_dir="graphics"):
    # Extragem doar coloanele cu variabilele observate ca matrice numpy
    x = t[variabile_observate].values
    # n = numar de observatii (randuri), m = numar de variabile (coloane)
    n, m = x.shape
    
    print("=" * 60)
    print("ANALIZA IN COMPONENTE PRINCIPALE (PCA)")
    print("=" * 60)
    
    # Standardizare z-score: scadem media si impartim la abaterea standard
    # Astfel fiecare variabila are media 0 si deviatie standard 1
    x_ = (x - np.mean(x, axis=0)) / np.std(x, axis=0)
    
    # Cream si antrenam modelul PCA pe datele standardizate
    model_pca = PCA()
    model_pca.fit(x_)
    
    # alpha = valorile proprii (eigenvalues) = varianta explicata de fiecare componenta
    alpha = model_pca.explained_variance_
    
    # c = scorurile componentelor principale pentru fiecare observatie
    # Fiecare rand = o observatie, fiecare coloana = o componenta (C1, C2, ...)
    c = model_pca.transform(x_)
    
    # r_xc = matricea de corelatii intre variabilele originale si componentele principale
    # Arata cat de puternic e legata fiecare variabila de fiecare componenta
    # [:m, m:] extrage doar partea de sus-dreapta a matricei de corelatii
    r_xc = np.corrcoef(x_, c, rowvar=False)[:m, m:]
    
    # Salvam varianta explicata in CSV si afisam
    t_varianta = tabelare_varianta(alpha)
    t_varianta.round(3).to_csv(f"{output_dir}/Varianta.csv")
    print("\nVarianta componentelor principale:")
    print(t_varianta.round(3))
    
    # Plot varianta + determinam numarul optim de componente
    k = plot_varianta(alpha)
    # Alegem minimul dintre criteriile care au dat rezultat (Kaiser, Cattell, prag 80%)
    nr_componente = min([v for v in k if v is not None])
    print(f"\nNumar componente recomandate (Kaiser): {nr_componente}")
    plt.savefig(f"{graphics_dir}/Varianta.png")
    
    # Salvam corelatiile variabile-componente (R_XC) = "factor loadings"
    t_r_xc = salvare_ndarray(r_xc, variabile_observate, t_varianta.index, "Variabile", f"{output_dir}/R_XC.csv")
    print("\nCorelatii variabile-componente:")
    print(t_r_xc.round(3))
    # Heatmap cu corelatiile factoriale
    corelograma(t_r_xc, "Corelograma corelatii factoriale", annot=m < 10)
    plt.savefig(f"{graphics_dir}/Corelograma_R_XC.png")
    
    # Generam cercurile corelatiilor pentru toate perechile de componente
    for i in range(1, nr_componente):
        for j in range(i + 1, nr_componente + 1):
            plot_scoruri_corelatii(t_r_xc, varx="C" + str(i), vary="C" + str(j), titlu="Cercul corelatiilor", etichete=t_r_xc.index, corelatii=True)
            plt.savefig(f"{graphics_dir}/Cerc_corelatii_C{i}_C{j}.png")
    
    # Salvam scorurile PCA (C) = pozitia fiecarei observatii in spatiul componentelor
    t_c = salvare_ndarray(c, t.index, t_varianta.index, "Index", f"{output_dir}/C.csv")
    
    # Generam ploturi 2D cu scorurile pentru toate perechile de componente
    for i in range(1, nr_componente):
        for j in range(i + 1, nr_componente + 1):
            plot_scoruri_corelatii(t_c, varx="C" + str(i), vary="C" + str(j), titlu="Plot scoruri PCA")
            plt.savefig(f"{graphics_dir}/Scoruri_PCA_C{i}_C{j}.png")
    
    # Daca avem etichete de categorii, facem harta colorata pe categorii
    if labels is not None:
        harta_scoruri(t_c, labels, varx="C1", vary="C2", titlu="Harta scoruri PCA")
        plt.savefig(f"{graphics_dir}/Harta_scoruri_PCA.png")
    
    # c2 = scorurile la patrat (pentru calcule ulterioare)
    c2 = c * c
    
    # COSINUSURI PATRAT = cat % din varianta totala a unei observatii e explicata de fiecare componenta
    # Formula: cosin[i,j] = c[i,j]^2 / suma(c[i,:]^2)
    # Arata pe ce componenta se proiecteaza cel mai bine fiecare observatie
    cosin = (c2.T / np.sum(c2, axis=1)).T
    t_cosin = salvare_ndarray(cosin, t.index, t_varianta.index, "Index", f"{output_dir}/Cosin.csv")
    
    # CONTRIBUTII = cat % din varianta unei componente vine de la fiecare observatie
    # Formula: contrib[i,j] = c[i,j]^2 / suma(c[:,j]^2) * 100
    # Arata care observatii contribuie cel mai mult la definirea componentelor
    contrib = c2 * 100 / np.sum(c2, axis=0)
    t_contrib = salvare_ndarray(contrib, t.index, t_varianta.index, "Index", f"{output_dir}/Contrib.csv")
    
    # COMUNALITATI = cat % din varianta unei variabile e explicata de componente (cumulat)
    # r2 = corelatiile la patrat
    # comm = suma cumulata pe componente -> ultima coloana = comunalitatea totala
    r2 = r_xc * r_xc
    comm = np.cumsum(r2, axis=1)
    t_comm = salvare_ndarray(comm, variabile_observate, t_varianta.index, "Variabile", f"{output_dir}/Comm.csv")
    print("\nComunalitati:")
    print(t_comm.round(3))
    corelograma(t_comm, "Comunalitati", 0, cmap="Reds", annot=len(variabile_observate) < 15)
    plt.savefig(f"{graphics_dir}/Comunalitati_PCA.png")
    
    return alpha, c, r_xc, t_varianta, nr_componente
