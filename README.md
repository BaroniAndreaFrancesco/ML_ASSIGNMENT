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

I PDF nella cartella principale sono le dispense del corso di Machine Learning.
