# Adwekcja–dyfuzja zanieczyszczenia w PyMPDATA

Projekt bada wpływ liczby Reynoldsa, prędkości wiatru przy `Re=1`, dwa typy emisji
(zrzut i źródło ciągłe) oraz zbieżność schematu MPDATA.

## Wygenerowanie raportu PDF przez Quarto

1. Zainstaluj Python 3.10+ oraz Quarto: https://quarto.org/docs/get-started/
2. Zainstaluj LaTeX. Najprościej w terminalu Quarto: `quarto install tinytex`.
3. Otwórz terminal w katalogu `projekt` (tym, w którym znajduje się `README.md`).
4. Utwórz środowisko i zainstaluj zależności:

   **Linux/macOS**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   **Windows**
   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

5. Wygeneruj obliczenia i wykresy:
   ```bash
   python run_analysis.py
   ```
6. Wygeneruj PDF:
   ```bash
   quarto render report.qmd --to pdf
   ```
   Plik `report.pdf` pojawi się w tym samym katalogu. Po zmianie kodu lub parametrów
   najpierw ponownie uruchom `python run_analysis.py`, a potem `quarto render`.

## Co znajduje się w projekcie

- `advdiff/model.py` – model, rozwiązanie analityczne i symulacja obu emisji;
- `advdiff/analysis.py` – eksperymenty dla Re i prędkości oraz zbieżność;
- `advdiff/plots.py` – generowanie wykresów PDF;
- `run_analysis.py` – uruchamia obliczenia i zapisuje wyniki w `out/`;
- `report.qmd` – źródło raportu Quarto;
- `tests/` – testy jednostkowe (`python -m pytest`).

Autor: zmień pole `author` na początku `report.qmd`.

### Komunikaty postępu

Podczas uruchamiania `python run_analysis.py` terminal pokazuje aktualny etap
(badanie liczby Reynoldsa, zbieżność, porównanie prędkości, smugi i zapisywanie
wykresów), liczbę kroków oraz postęp procentowy dłuższych symulacji. Po każdym
etapie wyświetlany jest czas jego wykonania, a na końcu łączny czas pracy.

Postęp jest odświeżany w tym samym wierszu terminala. Jeśli uruchamiasz program
w środowisku, które nie obsługuje nadpisywania wiersza, komunikaty nadal będą
widoczne, ale mogą zajmować więcej miejsca.


### Szybsze obliczenia

Domyślne siatki zostały zmniejszone, aby skrócić generowanie wykresów:

- badanie liczby Reynoldsa: `256 × 256` (wcześniej `512 × 512`),
- zbieżność przestrzenna: `32, 64, 128, 256`,
- zbieżność czasowa: siatka `96 × 96`, mniej kroków testowych i referencyjnych,
- porównanie prędkości i wariantów smugi: `128 × 128`.

Wartości można zmienić w stałych na początku pliku `advdiff/analysis.py`. Zmniejszenie siatek przyspiesza obliczenia, ale ogranicza rozdzielczość numeryczną; dlatego badanie zbieżności nadal zawiera kilka rozmiarów siatki.
# MUP_projekt
