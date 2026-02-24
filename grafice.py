import numpy as np
import matplotlib.pyplot as plt
from seaborn import heatmap


def show():
    # Afiseaza toate graficele create
    plt.show()


# Corelograma = heatmap pentru matrici de corelatii sau valori similare
# vmin/vmax = limitele scalei de culori, cmap = paleta de culori
def corelograma(t, titlu="Corelograma", vmin=-1, vmax=1, cmap="RdYlBu", annot=True):
    f = plt.figure(figsize=(10, 8))
    ax = f.add_subplot(1, 1, 1)
    ax.set_title(titlu, fontdict={"color": "b", "fontsize": 16})
    # annot=True afiseaza valorile numerice in fiecare celula
    heatmap(t, vmin=vmin, vmax=vmax, cmap=cmap, annot=annot)
    plt.tight_layout()
    return f, ax


# Scree plot pentru analiza variantei componentelor principale
# Afiseaza valorile proprii si determina numarul optim de componente
def plot_varianta(valori_proprii, titlu="Varianta componentelor principale"):
    f = plt.figure(figsize=(10, 6))
    ax = f.add_subplot(1, 1, 1)
    ax.set_title(titlu, fontdict={"color": "b", "fontsize": 14})
    
    m = len(valori_proprii)
    valori_x = np.arange(1, m + 1)
    
    # Bar chart + linie pentru scree plot
    ax.bar(valori_x, valori_proprii, color='steelblue')
    ax.plot(valori_x, valori_proprii, 'ro-', linewidth=2, markersize=8)
    # Linia Kaiser la valoarea 1 - componentele de deasupra sunt semnificative
    ax.axhline(y=1, color='red', linestyle='--', linewidth=2, label='Kaiser')
    
    ax.set_xlabel('Componenta', fontsize=12)
    ax.set_ylabel('Valoare proprie (Eigenvalue)', fontsize=12)
    ax.set_xticks(valori_x)
    ax.legend()
    ax.grid(True)
    
    # CRITERIUL 1 KAISER: numara componentele cu valoare proprie >= 1
    k1 = np.sum(valori_proprii >= 1)
    
    # CRITERIUL 2 CATTELL (Elbow): cauta "cotul" in scree plot
    # unde scaderea variantei incetineste brusc
    diff = np.diff(valori_proprii)
    k2 = None
    for i in range(len(diff) - 1):
        # Daca scaderea curenta e de 2x mai mare decat urmatoarea = cot
        if abs(diff[i]) > abs(diff[i + 1]) * 2:
            k2 = i + 2
            break
    
    # CRITERIUL 3: numarul minim de componente pt 80% varianta explicata
    procent_cumulat = np.cumsum(valori_proprii) / np.sum(valori_proprii) * 100
    k3 = np.argmax(procent_cumulat >= 80) + 1 if any(procent_cumulat >= 80) else m
    
    # Returneaza cele 3 criterii pentru a alege minimul
    return k1, k2, k3


# Plot 2D pentru scoruri sau corelatii factoriale
# corelatii=True -> deseneaza cercul unitatii si sageti (pentru loadings)
# corelatii=False -> scatter plot simplu (pentru scoruri observatii)
def plot_scoruri_corelatii(t, varx="C1", vary="C2", titlu="Plot", etichete=None, corelatii=False):
    f = plt.figure(figsize=(10, 10))
    ax = f.add_subplot(1, 1, 1)
    ax.set_title(titlu, fontdict={"color": "b", "fontsize": 16})
    
    valori_x = t[varx].values
    valori_y = t[vary].values
    
    if corelatii:
        # Cercul corelatiilor: cerc de raza 1 (corelatii maxime)
        # Variabilele aproape de cerc sunt bine reprezentate
        theta = np.linspace(0, 2 * np.pi, 100)
        ax.plot(np.cos(theta), np.sin(theta), 'b-', linewidth=1)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect('equal')
        
        # Desenam sageti de la origine catre fiecare variabila
        for i in range(len(valori_x)):
            xi = valori_x[i]
            yi = valori_y[i]
            ax.arrow(0, 0, xi, yi, head_width=0.05, head_length=0.03, fc='red', ec='red')
            if etichete is not None:
                ax.text(xi * 1.1, yi * 1.1, etichete[i], fontsize=10, ha='center')
    else:
        # Scatter plot pentru scoruri (pozitia observatiilor)
        ax.scatter(valori_x, valori_y, alpha=0.6, s=30)
        if etichete is not None:
            for i in range(len(valori_x)):
                ax.annotate(etichete[i], (valori_x[i], valori_y[i]), fontsize=6, alpha=0.7)
    
    # Axe de referinta la 0
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.axvline(0, color='gray', linewidth=0.5)
    ax.set_xlabel(varx, fontsize=12)
    ax.set_ylabel(vary, fontsize=12)
    ax.grid(True, alpha=0.3)
    
    return f, ax


# Harta scorurilor colorate pe categorii (labels)
# Util pentru a vedea cum se grupeaza observatiile pe componente
def harta_scoruri(scoruri, labels, varx="C1", vary="C2", titlu="Harta scoruri"):
    f = plt.figure(figsize=(14, 10))
    ax = f.add_subplot(1, 1, 1)
    ax.set_title(titlu, fontdict={"color": "b", "fontsize": 16})
    
    valori_x = scoruri[varx].values
    valori_y = scoruri[vary].values
    
    # Extragem categoriile unice si le sortam
    categorii_unice = list(set(labels))
    categorii_unice.sort()
    nr_categorii = len(categorii_unice)
    
    # Generam o culoare distincta pentru fiecare categorie
    culori = plt.cm.tab20(np.linspace(0, 1, nr_categorii))
    
    # Plotam fiecare categorie separat cu culoarea ei
    for i in range(nr_categorii):
        cat = categorii_unice[i]
        # Gasim indicii observatiilor din aceasta categorie
        idx = [j for j in range(len(labels)) if labels[j] == cat]
        x_cat = [valori_x[j] for j in idx]
        y_cat = [valori_y[j] for j in idx]
        ax.scatter(x_cat, y_cat, c=[culori[i]], label=cat, alpha=0.6, s=30)

    ax.axhline(0, color='gray', linewidth=0.5)
    ax.axvline(0, color='gray', linewidth=0.5)
    ax.set_xlabel(varx, fontsize=12)
    ax.set_ylabel(vary, fontsize=12)
    
    # Legenda in afara graficului pentru a nu acoperi datele
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=7)
    
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return f, ax
