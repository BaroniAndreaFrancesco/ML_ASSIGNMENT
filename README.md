# ML_ASSIGNMENT

## Dataset

| File | Scopo | Contenuto |
|---|---|---|
| `CommViolPredUnnormalizedData.txt` | **Regression** | 2215 righe, 147 colonne, CSV senza intestazione, valori mancanti indicati con `?` |
| `lucene-2.4.csv` | **Classification** | 340 righe, 24 colonne, CSV con intestazione, nessun valore mancante; l'ultima colonna, `bug`, è un conteggio |

### Attributi del dataset di regression

`CommViolPredUnnormalizedData_attributes.csv` elenca le 147 colonne nell'ordine del file di dati, con posizione, nome, nome usato nell'header Weka, ruolo, numero di valori mancanti e descrizione. I ruoli sono 125 `predictive`, 4 `non-predictive`, 17 `potential goal` e 1 `goal`.

- La variabile da predire è `ViolentCrimesPerPop` (colonna 146), nota per 1994 righe su 2215.
- `ViolentCrimesPerPop` è la somma di `murdPerPop`, `rapesPerPop`, `robbbPerPop` e `assaultPerPop`: le altre colonne sui crimini (130-147) non vanno usate come predittori.
- 22 colonne sulla polizia hanno 1872 valori mancanti (circa l'85%).
- `LemasPctOfficDrugUn` vale 0 in tutte le righe in cui mancano i dati sulla polizia: lì lo 0 indica probabilmente un dato mancante.

## Svolgimento

La cartella `assignment/` contiene lo svolgimento dell'assignment:

- `report/report.pdf`: report in inglese (sorgente LaTeX in `report/report.tex`)
- `slides/slides.pdf`: presentazione in inglese per l'orale
- `R/`: codice R; `common.R` contiene le funzioni usate da entrambe le analisi
- `figures/` e `results/`: grafici, tabelle e output prodotti dal codice

Per rifare le analisi, dalla cartella principale della repository (circa 8 minuti in tutto con 4 core):

```
Rscript assignment/R/regression.R
Rscript assignment/R/classification.R
```

Pacchetti necessari: `glmnet`, `lmtest`, `rpart`, `rpart.plot`, `randomForest`, `e1071`. Su Windows il codice usa un solo core, quindi impiega circa mezz'ora; i risultati sono gli stessi.

I PDF nella cartella principale sono le dispense del corso di Machine Learning.
