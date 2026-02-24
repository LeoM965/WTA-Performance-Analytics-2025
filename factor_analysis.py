import numpy as np
import pandas as pd
import factor_analyzer as fa
from factor_analyzer import FactorAnalyzer
import matplotlib.pyplot as plt

from functii import tabelare_varianta_factori
from grafice import corelograma, plot_scoruri_corelatii, harta_scoruri


def run_factor_analysis(t, variabile_observate, labels=None, output_dir="data_out", graphics_dir="graphics"):
    # Extragem matricea de date pentru variabilele selectate
    x = t[variabile_observate].values
    # n = numar observatii, m = numar variabile
    n, m = x.shape

    # TEST BARTLETT - verifica daca exista corelatii semnificative intre variabile
    # Daca p-value < 0.05, datele sunt potrivite pentru analiza factoriala
    test_bartlett = fa.calculate_bartlett_sphericity(x)
    print(f"\nTest Bartlett:")
    print(f"  Chi-patrat: {test_bartlett[0]:.4f}")
    print(f"  p-value: {test_bartlett[1]:.2e}")
    
    if test_bartlett[1] > 0.05:
        print("  INVALID - Nu exista factori comuni!")
    else:
        print("  VALID (p < 0.05)")
    
    # KMO (Kaiser-Meyer-Olkin) - masoara adecvarea esantionului pentru analiza factoriala
    # Valori > 0.6 sunt acceptabile, > 0.8 sunt foarte bune
    # kmo[0] = KMO pe fiecare variabila, kmo[1] = KMO total
    kmo = fa.calculate_kmo(x)
    t_kmo = pd.DataFrame(
        data={"KMO": np.append(kmo[0], kmo[1])},
        index=variabile_observate + ["Total"]
    )
    print("\nIndici KMO:")
    print(t_kmo.round(4))
    t_kmo.to_csv(f"{output_dir}/KMO.csv")
    corelograma(t_kmo, "Index KMO", 0, 1, cmap="Reds")
    plt.savefig(f"{graphics_dir}/KMO.png")
    
    # ========== ANALIZA FACTORIALA FARA ROTATIE ==========
    print("\n--- FARA ROTATIE ---")
    # Cream modelul cu m factori (cati de variabile avem)
    model_af_fara = FactorAnalyzer(m, rotation=None)
    model_af_fara.fit(x)
    
    # Varianta explicata de fiecare factor
    varianta_fara = model_af_fara.get_factor_variance()
    t_varianta_fara = tabelare_varianta_factori(varianta_fara)
    print("\nVarianta factori:")
    print(t_varianta_fara.round(3))
    t_varianta_fara.round(3).to_csv(f"{output_dir}/Varianta_factori_fara.csv")
    
    # LOADINGS = corelatiile dintre variabile si factori
    # Arata cat de mult "incarca" fiecare variabila pe fiecare factor
    loadings_fara = model_af_fara.loadings_
    t_loadings_fara = pd.DataFrame(loadings_fara, index=variabile_observate, columns=t_varianta_fara.index)
    print("\nLoadings:")
    print(t_loadings_fara.round(3))
    t_loadings_fara.to_csv(f"{output_dir}/Loadings_fara.csv")
    corelograma(t_loadings_fara, "Corelatii factoriale (fara rotatie)")
    plt.savefig(f"{graphics_dir}/Corelograma_Loadings_fara.png")
    
    # Cercul corelatiilor - vizualizare loadings pe primii 2 factori
    plot_scoruri_corelatii(t_loadings_fara, varx="F1", vary="F2", titlu="Corelatii factoriale (fara rotatie)", etichete=t_loadings_fara.index, corelatii=True)
    plt.savefig(f"{graphics_dir}/Plot_Loadings_fara.png")
    
    # SCORURI FACTORIALE = pozitia fiecarei observatii in spatiul factorilor
    scoruri_fara = model_af_fara.transform(x)
    t_scoruri_fara = pd.DataFrame(scoruri_fara, index=t.index, columns=t_varianta_fara.index)
    t_scoruri_fara.to_csv(f"{output_dir}/Scoruri_fara.csv")
    
    plot_scoruri_corelatii(t_scoruri_fara, varx="F1", vary="F2", titlu="Scoruri factoriale (fara rotatie)")
    plt.savefig(f"{graphics_dir}/Scoruri_fara.png")
    
    # Harta colorata pe categorii (daca avem labels)
    if labels is not None:
        harta_scoruri(t_scoruri_fara, labels, varx="F1", vary="F2", titlu="Harta scoruri factoriale (fara rotatie)")
        plt.savefig(f"{graphics_dir}/Harta_scoruri_fara.png")
    
    # ========== ANALIZA FACTORIALA CU ROTATIE VARIMAX ==========
    # VARIMAX = rotatie ortogonala care maximizeaza varianta loadings-urilor
    # Scopul: face factorii mai usor de interpretat (loadings mari sau mici, nu medii)
    print("\n--- CU ROTATIE VARIMAX ---")
    model_af_varimax = FactorAnalyzer(m, rotation="varimax")
    model_af_varimax.fit(x)
    
    varianta_varimax = model_af_varimax.get_factor_variance()
    t_varianta_varimax = tabelare_varianta_factori(varianta_varimax)
    print("\nVarianta factori:")
    print(t_varianta_varimax.round(3))
    t_varianta_varimax.round(3).to_csv(f"{output_dir}/Varianta_factori_varimax.csv")
    
    # Loadings dupa rotatie - mai clare si mai usor de interpretat
    loadings_varimax = model_af_varimax.loadings_
    t_loadings_varimax = pd.DataFrame(loadings_varimax, index=variabile_observate, columns=t_varianta_varimax.index)
    print("\nLoadings:")
    print(t_loadings_varimax.round(3))
    t_loadings_varimax.to_csv(f"{output_dir}/Loadings_varimax.csv")
    corelograma(t_loadings_varimax, "Corelatii factoriale (Varimax)")
    plt.savefig(f"{graphics_dir}/Corelograma_Loadings_varimax.png")
    
    plot_scoruri_corelatii(t_loadings_varimax, varx="F1", vary="F2", titlu="Corelatii factoriale (Varimax)", etichete=t_loadings_varimax.index, corelatii=True)
    plt.savefig(f"{graphics_dir}/Plot_Loadings_varimax.png")
    
    # Scoruri dupa rotatie Varimax
    scoruri_varimax = model_af_varimax.transform(x)
    t_scoruri_varimax = pd.DataFrame(scoruri_varimax, index=t.index, columns=t_varianta_varimax.index)
    t_scoruri_varimax.to_csv(f"{output_dir}/Scoruri_varimax.csv")
    
    plot_scoruri_corelatii(t_scoruri_varimax, varx="F1", vary="F2", titlu="Scoruri factoriale (Varimax)")
    plt.savefig(f"{graphics_dir}/Scoruri_varimax.png")
    
    if labels is not None:
        harta_scoruri(t_scoruri_varimax, labels, varx="F1", vary="F2", titlu="Harta scoruri factoriale (Varimax)")
        plt.savefig(f"{graphics_dir}/Harta_scoruri_varimax.png")
    
    # COMUNALITATI = cat % din varianta fiecarei variabile e explicata de toti factorii
    # Valori > 0.5 inseamna ca variabila e bine reprezentata de model
    print("\n--- COMUNALITATI ---")
    comm_af = model_af_varimax.get_communalities()
    t_comm_af = pd.DataFrame({"Comunalitati": comm_af}, index=variabile_observate)
    print(t_comm_af.round(4))
    t_comm_af.to_csv(f"{output_dir}/Comunalitati_AF.csv")
    corelograma(t_comm_af, "Comunalitati AF", 0, 1, cmap="Blues")
    plt.savefig(f"{graphics_dir}/Comunalitati_AF.png")
    
    return test_bartlett, kmo, t_loadings_fara, t_loadings_varimax, t_comm_af
