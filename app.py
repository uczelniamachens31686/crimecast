# Maciej Lewandowski, Jakub Toroszewski, Michał Sebastianowicz

import os
from datetime import date, datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# kategorie w takiej kolejności, w jakiej model je zwraca (0-5)
KATEGORIE = ["Crimes against Persons", "Crimes against Public Order", "Fraud and White-Collar Crimes",
             "Other Crimes", "Property Crimes", "Violent Crimes"]

# możliwe wartości pól, te same w formularzu i w pliku CSV
MIEJSCA = ["ulica", "chodnik", "dom jednorodzinny", "mieszkanie", "inne"]
STATUSY = ["śledztwo trwa", "dorosły aresztowany", "dorosły, sprawa zamknięta", "nieletni"]
PLCI = ["mężczyzna", "kobieta", "nieznana", "nie podano"]
POCHODZENIA = ["latynoskie", "białe", "czarne", "inne", "nieznane", "nie podano"]
BRONIE = ["brak", "ręce, pięści", "groźba słowna", "pistolet albo nóż", "inna"]

# kody Modus Operandi, które są w modelu 
MO = {"zabrał mienie ofiary": "0344",
      "zabrał dokument tożsamości ofiary": "0377",
      "użył karty płatniczej ofiary": "0930",
      "podawał się za kogoś innego": "0100",
      "coś zniszczył": "0329",
      "użył siły": "0400",
      "uderzył ofiarę": "0416",
      "zamachnął się pięścią": "0446",
      "popchnął ofiarę": "0444",
      "złapał ofiarę": "0448",
      "przewrócił ofiarę": "0429",
      "dusił ofiarę": "0408",
      "rzucił w ofiarę czymś": "0447",
      "wymachiwał bronią": "0334",
      "groził śmiercią": "0421",
      "groził, że zrobi krzywdę": "0443",
      "ofiara znała sprawcę": "0913",
      "przemoc domowa": "2000",
      "sprawca to (były) mąż lub żona": "1813",
      "sprawca to (były) chłopak lub dziewczyna": "1814",
      "sprawca ma zakaz zbliżania się": "2038",
      "sprawca jest bezdomny": "2004",
      "ofiara jest bezdomna": "1218",
      "coś innego, opisane w raporcie": "1501"}

# kolumny pliku CSV
KOLUMNY = ["part", "data_zdarzenia", "data_zgloszenia", "godzina_nieznana", "miejsce", "status", "wiek", "plec",
           "pochodzenie", "bron", "kody_mo", "liczba_kodow"]

model = joblib.load("model.pkl")


def przygotuj(z):
    # zamieniamy jedno zgłoszenie (słownik z KOLUMNY) na 50 cech modelu, tak samo jak w preprocessingu z raportu
    cechy = dict.fromkeys(model.feature_names_in_, 0)

    opoznienie = (z["data_zgloszenia"] - z["data_zdarzenia"]).days
    wiek = z["wiek"]
    cechy["Victim_unknown"] = int(wiek == 0)
    cechy["Is_child"] = int(0 < wiek < 18)
    if wiek == 0:
        wiek = 37  # mediana 

    # skalowanie średnią i odchyleniem z trenowania (StandardScaler)
    cechy["Victim_Age"] = (wiek - 39.1471) / 13.7738
    cechy["Report_delay"] = (np.log(opoznienie + 1) - 0.8716) / 1.4011
    cechy["MO_count"] = (z["liczba_kodow"] - 3.1038) / 2.3427

    cechy["Part 1-2"] = int(z["part"] == 2)
    cechy["Has_weapon"] = int(z["bron"] != "brak")
    cechy["Same_day_report"] = int(opoznienie == 0)
    cechy["Time_placeholder"] = int(z["godzina_nieznana"] == "tak")
    for kod in z["kody_mo"].split():
        if "MO_" + kod in cechy:
            cechy["MO_" + kod] = 1

    # kolumny 0/1 po one-hot
    if z["plec"] == "kobieta":
        cechy["Sex_F"] = 1
    elif z["plec"] == "nieznana":
        cechy["Sex_X"] = 1
    elif z["plec"] == "nie podano":
        cechy["Sex_Brak"] = 1

    if z["pochodzenie"] == "latynoskie":
        cechy["Descent_H"] = 1
    elif z["pochodzenie"] == "czarne":
        cechy["Descent_B"] = 1
    elif z["pochodzenie"] == "nieznane":
        cechy["Descent_X"] = 1
    elif z["pochodzenie"] == "nie podano":
        cechy["Descent_Brak"] = 1

    if z["miejsce"] == "ulica":
        cechy["Premise_STREET"] = 1
    elif z["miejsce"] == "chodnik":
        cechy["Premise_SIDEWALK"] = 1
    elif z["miejsce"] == "dom jednorodzinny":
        cechy["Premise_SINGLE FAMILY DWELLING"] = 1
    elif z["miejsce"] == "mieszkanie":
        cechy["Premise_MULTI-UNIT DWELLING (APARTMENT, DUPLEX, ETC)"] = 1

    if z["bron"] == "ręce, pięści":
        cechy["Weapon_STRONG-ARM (HANDS, FIST, FEET OR BODILY FORCE)"] = 1
    elif z["bron"] == "groźba słowna":
        cechy["Weapon_VERBAL THREAT"] = 1
    elif z["bron"] == "inna":
        cechy["Weapon_Inne"] = 1

    if z["status"] == "śledztwo trwa":
        cechy["Status_Invest Cont"] = 1
    elif z["status"] == "dorosły aresztowany":
        cechy["Status_Adult Arrest"] = 1
    elif z["status"] == "dorosły, sprawa zamknięta":
        cechy["Status_Adult Other"] = 1

    return cechy


def przewiduj(zgloszenia, zrodlo):
    X = pd.DataFrame([przygotuj(z) for z in zgloszenia.to_dict("records")])
    pewnosc = model.predict_proba(X)
    wynik = zgloszenia.copy()
    wynik["kategoria"] = [KATEGORIE[i] for i in pewnosc.argmax(axis=1)]
    wynik["pewnosc"] = pewnosc.max(axis=1).round(2)

    historia = wynik[KOLUMNY + ["kategoria", "pewnosc"]].copy()
    historia.insert(0, "zrodlo", zrodlo)
    historia.insert(0, "czas", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    historia.to_csv("historia.csv", mode="a", index=False, header=not os.path.exists("historia.csv"))
    return wynik, pewnosc


def pokaz_wynik(wynik, pewnosc):
    st.success(f"Kategoria: **{wynik['kategoria'][0]}** (pewność {wynik['pewnosc'][0]:.0%})")
    wykres = pd.Series(pewnosc[0], index=KATEGORIE).sort_values(ascending=False)
    st.bar_chart(wykres, horizontal=True, sort=False, x_label="pewność")
    tabela = pd.DataFrame({"Kategoria": wykres.index, "Pewność": (wykres.values * 100).round(1).astype(str) + " %"})
    st.dataframe(tabela, hide_index=True)


st.set_page_config(page_title="CrimeCast", layout="wide")
st.title("CrimeCast - przewidywanie kategorii przestępstwa")

tab1, tab2, tab3 = st.tabs(["Jedno zgłoszenie", "Plik CSV", "Historia"])

with tab1:
    with st.form("formularz", enter_to_submit=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("Zdarzenie")
            part = st.radio("Klasyfikacja", ["Part 1 (kradzież, włamanie, rozbój)",
                                             "Part 2 (groźby, oszustwa, wandalizm)"])
            data_zdarzenia = st.date_input("Data zdarzenia", date(2020, 6, 1), format="DD.MM.YYYY")
            data_zgloszenia = st.date_input("Data zgłoszenia", date(2020, 6, 1), format="DD.MM.YYYY")
            godzina_nieznana = st.checkbox("Nie wiadomo, o której to było",
                                           help="Gdy godzina nie jest znana, policja wpisuje 12:00 albo 00:01. "
                                                "Zaznaczenie odpowiada takiej godzinie w zgłoszeniu.")
            miejsce = st.selectbox("Miejsce", MIEJSCA)
            status = st.selectbox("Status sprawy", STATUSY)
        with col2:
            st.subheader("Ofiara")
            wiek = st.number_input("Wiek ofiary (0 jeśli nieznany)", 0, 120, 30)
            plec = st.selectbox("Płeć ofiary", PLCI)
            pochodzenie = st.selectbox("Pochodzenie ofiary", POCHODZENIA)
            st.subheader("Broń")
            bron = st.selectbox("Broń", BRONIE)
        with col3:
            st.subheader("Sprawca")
            zachowania = st.multiselect("Co zrobił sprawca", list(MO), placeholder="Wybierz")
            inne_kody = st.number_input("Ile innych zachowań sprawcy (spoza listy wyżej)", 0, 10, 0,
                                        help="Model liczy, ile zachowań sprawcy opisano w zgłoszeniu. "
                                             "Wpisz tu te, których nie ma na liście.")
        wyslij = st.form_submit_button("Przewiduj", type="primary")

    if wyslij:
        if data_zgloszenia < data_zdarzenia:
            st.error("Data zgłoszenia jest wcześniejsza niż data zdarzenia.")
        else:
            zgloszenie = pd.DataFrame([{
                "part": 1 if part.startswith("Part 1") else 2,
                "data_zdarzenia": data_zdarzenia,
                "data_zgloszenia": data_zgloszenia,
                "godzina_nieznana": "tak" if godzina_nieznana else "nie",
                "miejsce": miejsce,
                "status": status,
                "wiek": wiek,
                "plec": plec,
                "pochodzenie": pochodzenie,
                "bron": bron,
                "kody_mo": " ".join(MO[opis] for opis in zachowania),
                "liczba_kodow": len(zachowania) + inne_kody}])
            wynik, pewnosc = przewiduj(zgloszenie, "formularz")
            pokaz_wynik(wynik, pewnosc)

with tab2:
    plik = st.file_uploader("Wybierz plik CSV", type="csv")

    if plik is not None:
        # kody MO wczytujemy jako tekst, żeby nie zgubić zer z przodu
        dane = pd.read_csv(plik, sep=None, engine="python", dtype={"kody_mo": str}, keep_default_na=False)
        brakuje = [k for k in KOLUMNY if k not in dane.columns]

        # wartości spoza list z formularza
        bledy = []
        for kolumna, mozliwe in [("miejsce", MIEJSCA), ("status", STATUSY), ("plec", PLCI),
                                 ("pochodzenie", POCHODZENIA), ("bron", BRONIE), ("godzina_nieznana", ["tak", "nie"])]:
            if kolumna in dane.columns:
                zle = dane.loc[~dane[kolumna].isin(mozliwe), kolumna].unique()
                if len(zle) > 0:
                    bledy.append(f"{kolumna}: {', '.join(map(str, zle))}")

        if brakuje:
            st.error("W pliku brakuje kolumn: " + ", ".join(brakuje))
        elif bledy:
            st.error("Nieznane wartości w pliku: " + "; ".join(bledy))
        elif st.button("Przewiduj dla pliku", type="primary"):
            dane = dane[KOLUMNY].copy()
            try:
                dane["data_zdarzenia"] = pd.to_datetime(dane["data_zdarzenia"]).dt.date
                dane["data_zgloszenia"] = pd.to_datetime(dane["data_zgloszenia"]).dt.date
                wynik, pewnosc = przewiduj(dane, "plik " + plik.name)
            except (ValueError, TypeError) as blad:
                st.error(f"Nie udało się odczytać pliku (sprawdź daty i liczby): {blad}")
            else:
                if len(wynik) == 1:
                    pokaz_wynik(wynik, pewnosc)
                else:
                    st.success(f"Przewidzieliśmy kategorię dla {len(wynik)} zgłoszeń.")
                    st.dataframe(wynik, hide_index=True)
                st.download_button("Pobierz wyniki", wynik.to_csv(index=False).encode("utf-8"), "wyniki.csv")

with tab3:
    if os.path.exists("historia.csv"):
        st.write("Wszystkie przewidywania z formularza i z plików, zapisane w historia.csv.")
        st.dataframe(pd.read_csv("historia.csv", dtype={"kody_mo": str}), hide_index=True)
    else:
        st.write("Nie ma jeszcze żadnych przewidywań.")
