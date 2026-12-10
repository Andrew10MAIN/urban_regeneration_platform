"""
Czy efekt wolno przypisywac pojedynczym kwartalom, czy tylko grupie.

Optymalizacja budzetu nie korzysta ze sredniego efektu. Korzysta z roznic
miedzy kwartalami — z tego, ze kwartal A ma wyzszy przewidywany uplift niz
kwartal B. Test placebo obronil srednia: pokazal, ze ATT jest wiekszy niz to,
co ta sama procedura produkuje na sztucznym leczeniu. O rankingu nie powiedzial
nic.

To nie jest ta sama rzecz, i kierunek zaleznosci jest odwrotny do intuicji.
ATT jest srednia z efektow blokowych, wiec jego przedzial jest waski DLATEGO,
ze szum poszczegolnych efektow sie znosi — rozrzut dzielony przez sqrt(n).
Precyzja sredniej jest dowodem, ze szum sie uśrednia, a nie ze go nie ma. Im
wiecej jednostek, tym pewniejsza srednia i tym mniej wiadomo o jednostce.

Ten modul daje trzy niezalezne ujecia tego samego pytania:

  interacted_did   — CATE jako rzut liniowy na kowarianty, z LACZNYM TESTEM
                     na interakcje. Hipoteza zerowa brzmi "efekt nie zalezy od
                     X", czyli "ranking nie ma pokrycia". Causal Forest takiego
                     testu nie oferuje, bo jego przedzial pochodzi z rozrzutu
                     miedzy liscmi, a nie z rozkladu probkowego parametru.

  gates            — Sorted Group ATE: dziel kwartaly leczone na grupy po
                     PRZEWIDYWANYM efekcie i oszacuj ATT w kazdej grupie
                     osobno. Pyta literalnie o to, na czym stoi optymalizacja:
                     czy grupa wskazana jako lepsza rzeczywiscie zyskala
                     wiecej. Dziala na dowolnym wektorze przewidywan, wiec
                     sluzy do walidacji rankingu z lasu.

  dispersion_placebo — czy rozrzut CATE na danych rzeczywistych jest wiekszy od
                     rozrzutu, ktory ta sama procedura produkuje na sztucznym
                     leczeniu. Najostrzejszy z trzech testow, bo nie zaklada
                     niczego o postaci funkcyjnej.

Ograniczenie, ktorego nie wolno pominac: przy 18 kwartalach leczonych
NIEODRZUCENIE hipotezy o braku heterogenicznosci nie dowodzi, ze
heterogenicznosci nie ma. Dowodzi, ze ranking nie ma oparcia w tych danych — co
dla rekomendacji budzetowej jest i tak wnioskiem operacyjnym, bo nie wolno
wydawac publicznych pieniedzy wedlug uporzadkowania, ktorego nie da sie obronic.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger("studies.heterogeneity")

# Replikacje dzikiego bootstrapu. 999 daje p-wartosci o ziarnie 0.001 i przy
# zwyklym OLS kosztuje ulamek sekundy.
N_WILD = 999


def _wild_pvalue(
    y: np.ndarray,
    design_full,
    design_restricted,
    statistic,
    *,
    n_boot: int = N_WILD,
    seed: int = 0,
) -> float:
    """
    p-wartosc z dzikiego bootstrapu z narzuconym H0 (wagi Rademachera).

    Dlaczego nie zwykly HC1: przy 18 jednostkach leczonych i kilku
    wspolczynnikach interakcji odporna macierz kowariancji zaniza wariancje tak
    mocno, ze test o nominalnym poziomie 5% odrzuca w ponad 20% prob o STALYM
    efekcie. Zmierzone, nie wyczytane — patrz testy. Taki test nie moze sluzyc
    do niczego, bo "odrzucamy brak heterogenicznosci" znaczyloby wtedy tylko
    "proba jest mala".

    Schemat: dopasuj model z narzuconym H0, przemnoz jego reszty przez losowe
    znaki +-1, zbuduj sztuczna zmienna wynikowa, policz statystyke na modelu
    pelnym. Rozklad tych statystyk jest rozkladem referencyjnym przy prawdziwym
    H0. Obserwacja wchodzi do mianownika, wiec najmniejsza osiagalna wartosc to
    1/(n_boot+1), nie zero.

    Reszty sa przed losowaniem znakow przeskalowane przez 1/sqrt(1 - h_ii),
    czyli korekta typu HC3. Reszta OLS ma wariancje (1 - h_ii)*sigma^2, a nie
    sigma^2, i przy grupach po kilkanascie kwartalow dzwignia h_ii jest duza,
    wiec surowe reszty sa wyrazniee za male. Bootstrap na nich zanizalby
    rozrzut statystyki i nadal odrzucalby za czesto: zmierzone 16.7% przy
    nominalnych 5% dla testu GATES. Po przeskalowaniu rozmiar wraca do nominalu
    — patrz testy.
    """
    import statsmodels.api as sm

    rng = np.random.default_rng(seed)
    restricted = sm.OLS(y, design_restricted).fit()
    fitted = np.asarray(restricted.fittedvalues, dtype=float)
    resid = np.asarray(restricted.resid, dtype=float)

    Z = np.asarray(design_restricted, dtype=float)
    try:
        hat = np.einsum("ij,jk,ik->i", Z, np.linalg.pinv(Z.T @ Z), Z)
        # Przy h_ii bardzo bliskim jedynki skalowanie wybuchloby; taka
        # obserwacja jest i tak calkowicie wyjasniona przez model.
        scale = 1.0 / np.sqrt(np.clip(1.0 - hat, 1e-3, None))
        resid = resid * scale
    except np.linalg.LinAlgError:                             # pragma: no cover
        log.debug("nie udalo sie policzyc dzwigni — reszty bez przeskalowania")

    observed = statistic(y, design_full)
    if not np.isfinite(observed):
        return np.nan

    count = 0
    ok = 0
    for _ in range(n_boot):
        signs = rng.choice((-1.0, 1.0), size=len(y))
        y_star = fitted + signs * resid
        try:
            stat = statistic(y_star, design_full)
        except Exception:                                     # pragma: no cover
            continue
        if not np.isfinite(stat):
            continue
        ok += 1
        if stat >= observed:
            count += 1
    if ok < 20:
        return np.nan
    return float((1 + count) / (1 + ok))


def interacted_did(
    dy: np.ndarray,
    T: np.ndarray,
    X: np.ndarray,
    covariate_names: list[str],
    arms: dict[int, str],
    *,
    n_wild: int = N_WILD,
    seed: int = 0,
) -> dict:
    """
    DiD z interakcjami leczenie x kowarianty — CATE liniowy plus test na to,
    czy w ogole jest heterogeniczny.

        Δy = a + t_d·D + t_r·R + Xc·g + (D·Xc)·b_d + (R·Xc)·b_r + e

    Kowarianty sa CENTROWANE, dzieki czemu t_d i t_r sa efektem przy przecietnym
    kwartale, a nie przy kwartale o zerowych wartosciach wszystkich zmiennych —
    ta druga wielkosc nie ma zadnej interpretacji, bo taki kwartal nie istnieje.

    Zwraca, dla kazdego ramienia:
      cate         — wektor dlugosci n: przewidywany efekt dla KAZDEGO kwartalu,
                     takze nieleczonego, bo to jego potrzebuje optymalizacja
      wald_stat/df — laczny test, ze wszystkie interakcje tego ramienia sa
                     zerowe; duza p-wartosc znaczy "ranking nie ma pokrycia"
      wald_p_hc1   — p z asymptotycznego testu F na macierzy HC1. PODANA
                     WYLACZNIE DLA PORZADKU: zmierzony rozmiar tego testu przy
                     18 jednostkach leczonych to 22% przy nominalnych 5%.
      wald_p       — p z dzikiego bootstrapu z narzuconym H0. Tej uzywaj.
      coefs        — tabela interakcji z bledami HC1, do opisu kierunku
    """
    import statsmodels.api as sm

    dy = np.asarray(dy, dtype=float).ravel()
    T = np.asarray(T).astype(float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape

    Xc = X - X.mean(axis=0, keepdims=True)

    cols: dict[str, np.ndarray] = {}
    for j, arm in arms.items():
        cols[arm] = T[:, j]
    for i, name in enumerate(covariate_names):
        cols[f"x_{name}"] = Xc[:, i]
    inter_names: dict[str, list[str]] = {arm: [] for arm in arms.values()}
    for j, arm in arms.items():
        for i, name in enumerate(covariate_names):
            key = f"{arm}__x_{name}"
            cols[key] = T[:, j] * Xc[:, i]
            inter_names[arm].append(key)

    design = sm.add_constant(pd.DataFrame(cols), has_constant="add")
    fit = sm.OLS(dy, design).fit(cov_type="HC1")

    out: dict = {"n": int(fit.nobs), "r2": float(fit.rsquared), "arms": {}}
    for j, arm in arms.items():
        names = inter_names[arm]
        # Laczny test Walda: wszystkie interakcje tego ramienia rowne zero.
        # Pojedyncze testy nie zastapia lacznego — przy kilku kowariantach
        # jeden przypadkowo istotny wspolczynnik nie jest dowodem na
        # heterogenicznosc.
        wald = fit.f_test([f"{nm} = 0" for nm in names]) if names else None
        base = float(fit.params[arm])
        beta = np.array([fit.params[nm] for nm in names]) if names else np.zeros(0)
        cate = base + (Xc @ beta if len(beta) else 0.0)

        # Dziki bootstrap: H0 narzucone przez usuniecie interakcji TEGO ramienia.
        # Interakcje drugiego ramienia zostaja, bo testujemy heterogenicznosc
        # jednego efektu, a nie obu naraz.
        wald_p_wild = np.nan
        if names:
            restricted = design.drop(columns=names)

            def _stat(y_vec, dsg, _names=names):
                f = sm.OLS(y_vec, dsg).fit(cov_type="HC1")
                return float(np.squeeze(
                    f.f_test([f"{nm} = 0" for nm in _names]).statistic))

            wald_p_wild = _wild_pvalue(dy, design, restricted, _stat,
                                       n_boot=n_wild, seed=seed + j)

        out["arms"][arm] = {
            "att_at_mean":  base,
            "att_se":       float(fit.bse[arm]),
            "att_ci_low":   float(fit.conf_int().loc[arm][0]),
            "att_ci_high":  float(fit.conf_int().loc[arm][1]),
            "cate":         np.asarray(cate, dtype=float),
            "wald_stat":    float(np.squeeze(wald.statistic)) if wald is not None else np.nan,
            "wald_df":      int(len(names)),
            "wald_p_hc1":   float(np.squeeze(wald.pvalue)) if wald is not None else np.nan,
            "wald_p":       wald_p_wild,
            "coefs": pd.DataFrame({
                "covariate": covariate_names,
                "beta":      [float(fit.params[nm]) for nm in names],
                "se":        [float(fit.bse[nm]) for nm in names],
                "p":         [float(fit.pvalues[nm]) for nm in names],
            }),
        }
    return out


def cate_summary(cate: np.ndarray, treated: np.ndarray) -> dict:
    """Rozrzut przewidywanych efektow, osobno dla leczonych i nieleczonych."""
    out = {}
    for label, mask in (("treated", treated), ("untreated", ~treated), ("all", None)):
        v = cate if mask is None else cate[mask]
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        out[label] = {
            "n":      int(len(v)),
            "mean":   float(v.mean()) if len(v) else np.nan,
            "sd":     float(v.std(ddof=1)) if len(v) > 1 else np.nan,
            "min":    float(v.min()) if len(v) else np.nan,
            "max":    float(v.max()) if len(v) else np.nan,
            # ile ROZNYCH wartosci zwrocil model. Przy niemal stalym CATE
            # optymalizacja nie szereguje kwartalow wedlug efektu, tylko
            # maksymalizuje ich liczbe — a to zupelnie inny opis wyniku.
            "n_distinct": int(len(np.unique(np.round(v, 10)))) if len(v) else 0,
        }
    return out


def crossfit_cate(
    cate_fit_fn,
    dy: np.ndarray,
    T: np.ndarray,
    X: np.ndarray,
    arm: str,
    *,
    n_folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """
    Przewidywany CATE liczony POZA probka, przez podzial na foldy.

    To nie jest ozdoba, to warunek sensownosci testu GATES. Grupy tworzone z
    przewidywan dopasowanych na tych samych danych, na ktorych potem testuje sie
    roznice miedzy grupami, daja wynik cyrkularny: model zapamietuje, ktore
    kwartaly mialy wysokie Δy, wiec "grupa o wysokim przewidywaniu" to po prostu
    "grupa o wysokim Δy" i kontrast wychodzi istotny z definicji. Zmierzone na
    danych syntetycznych o calkowicie STALYM efekcie: wersja wewnatrzprobkowa
    uznawala ranking za dzialajacy w 29% prob.

    Kazdy kwartal dostaje przewidywanie z modelu dopasowanego na pozostalych
    foldach, wiec ten kanal jest odciety.

    cate_fit_fn(dy, T, X, train_mask) -> wektor przewidywan dla WSZYSTKICH
    wierszy. Pozwala przepuscic ta sama procedura i DiD interakcyjny, i las.
    """
    dy = np.asarray(dy, dtype=float).ravel()
    n = len(dy)
    rng = np.random.default_rng(seed)
    folds = rng.permutation(n) % n_folds
    out = np.full(n, np.nan)
    for f in range(n_folds):
        train = folds != f
        try:
            pred = np.asarray(cate_fit_fn(dy, T, X, train), dtype=float).ravel()
        except Exception as exc:                              # pragma: no cover
            log.debug("fold %d: %s", f, exc)
            continue
        out[~train] = pred[~train]
    return out


def gates(
    predicted: np.ndarray,
    dy: np.ndarray,
    T: np.ndarray,
    X: np.ndarray,
    arm_index: int,
    *,
    n_groups: int = 3,
    out_of_fold: bool = True,
    n_wild: int = N_WILD,
    seed: int = 0,
) -> dict:
    """
    Sorted Group ATE — czy grupa o wyzszym PRZEWIDYWANYM efekcie naprawde
    zyskala wiecej.

    Kwartaly leczone w danym ramieniu dziel na n_groups kwantyli wedlug
    `predicted`, nadaj kazdej grupie wlasne dummy i oszacuj je razem przeciw
    CZYSTEJ kontroli. Kontrast gora minus dol jest testem rankingu: jesli
    przewidywania nie niosa informacji, kontrast jest nieodroznialny od zera,
    bez wzgledu na to, jak dobrze model dopasowal sie do danych.

    `predicted` MUSI pochodzic z crossfit_cate, czyli byc liczone poza probka.
    Flaga out_of_fold jest zapisywana w wyniku i ustawienie jej na False
    powoduje ostrzezenie w logu — zeby wersja cyrkularna nie przeslizgnela sie
    do pracy niezauwazona.

    p-wartosc kontrastu pochodzi z dzikiego bootstrapu z narzuconym H0 "wszystkie
    grupy maja ten sam efekt", a nie z testu t na HC1, ktory przy kilkunastu
    jednostkach w grupie odrzuca o wiele za czesto.

    Kwartaly drugiego ramienia sa z proby usuwane, bo sa leczone posrednio i nie
    moga sluzyc za kontrfaktyczny trend.
    """
    import statsmodels.api as sm

    if not out_of_fold:
        log.warning(
            "GATES na przewidywaniach wewnatrzprobkowych — kontrast bedzie "
            "zawyzony, wynik nie nadaje sie do wnioskowania")

    dy = np.asarray(dy, dtype=float).ravel()
    T = np.asarray(T).astype(int)
    X = np.asarray(X, dtype=float)
    predicted = np.asarray(predicted, dtype=float).ravel()

    other = 1 - arm_index
    treated = T[:, arm_index] == 1
    pure_control = (T[:, arm_index] == 0) & (T[:, other] == 0)
    # Kwartal bez przewidywania poza probka nie moze wejsc do zadnej grupy.
    treated = treated & np.isfinite(predicted)
    sample = treated | pure_control

    n_treated = int(treated.sum())
    if n_treated < 2 * n_groups:
        return {"failed": f"tylko {n_treated} kwartalow leczonych z "
                          f"przewidywaniem na {n_groups} grup",
                "groups": pd.DataFrame(), "out_of_fold": out_of_fold}

    # Kwantyle liczone WYLACZNIE na leczonych: grupy maja opisywac program, a
    # nie rozklad przewidywan w calym miescie.
    vals = predicted[treated]
    edges = np.quantile(vals, np.linspace(0, 1, n_groups + 1)[1:-1])
    group_of = np.digitize(vals, edges)

    cols: dict[str, np.ndarray] = {}
    idx_treated = np.flatnonzero(treated)
    for g in range(n_groups):
        dummy = np.zeros(len(dy))
        dummy[idx_treated[group_of == g]] = 1.0
        cols[f"g{g + 1}"] = dummy[sample]
    for i in range(X.shape[1]):
        cols[f"x{i}"] = X[sample, i]

    design = sm.add_constant(pd.DataFrame(cols), has_constant="add")
    fit = sm.OLS(dy[sample], design).fit(cov_type="HC1")

    rows = []
    for g in range(n_groups):
        name = f"g{g + 1}"
        lo, hi = fit.conf_int().loc[name]
        rows.append({
            "group":        g + 1,
            "n":            int(cols[name].sum()),
            "pred_mean":    float(vals[group_of == g].mean()),
            "att":          float(fit.params[name]),
            "se":           float(fit.bse[name]),
            "ci_low":       float(lo),
            "ci_high":      float(hi),
            "p":            float(fit.pvalues[name]),
        })

    top, bottom = f"g{n_groups}", "g1"
    contrast = fit.t_test(f"{top} - {bottom} = 0")

    # H0: wszystkie grupy maja ten sam efekt. Narzucane przez zastapienie
    # dummy grupowych jednym wspolnym wskaznikiem leczenia.
    restricted = design.drop(columns=[f"g{g + 1}" for g in range(n_groups)]).copy()
    restricted["treated"] = sum(cols[f"g{g + 1}"] for g in range(n_groups))

    def _stat(y_vec, dsg, _top=top, _bottom=bottom):
        f = sm.OLS(y_vec, dsg).fit(cov_type="HC1")
        return abs(float(np.squeeze(f.t_test(f"{_top} - {_bottom} = 0").tvalue)))

    p_wild = _wild_pvalue(dy[sample], design, restricted, _stat,
                          n_boot=n_wild, seed=seed)

    return {
        "failed": None,
        "out_of_fold": out_of_fold,
        "groups": pd.DataFrame(rows),
        "n_sample": int(sample.sum()),
        "top_minus_bottom":        float(np.squeeze(contrast.effect)),
        "top_minus_bottom_se":     float(np.squeeze(contrast.sd)),
        "top_minus_bottom_p_hc1":  float(np.squeeze(contrast.pvalue)),
        "top_minus_bottom_p":      p_wild,
        # Korelacja rangowa miedzy przewidywaniem a oszacowanym ATT grupy jest
        # opisowa, nie testem — przy trzech punktach przyjmuje tylko kilka
        # wartosci. Podawana, bo od razu pokazuje odwrocony porzadek.
        "rank_ok": bool(
            pd.DataFrame(rows)["att"].is_monotonic_increasing),
    }


def gates_split(
    cate_fit_fn,
    dy: np.ndarray,
    T: np.ndarray,
    X: np.ndarray,
    arm_index: int,
    *,
    n_groups: int = 3,
    n_splits: int = 20,
    n_wild: int = 199,
    seed: int = 0,
) -> dict:
    """
    GATES z uczciwym podzialem proby — jedyna wersja, ktorej wolno uzywac do
    wnioskowania.

    Dlaczego nie wystarcza cross-fitting. Przewidywanie poza foldem usuwa
    wyciek wlasnej obserwacji: grupa bloku i nie zalezy od y_i. Zostaje jednak
    wyciek miedzyobserwacyjny — grupa bloku i zalezy od y_j z pozostalych
    foldow, a statystyka testowa korzysta ze WSZYSTKICH obserwacji, wiec
    grupowanie i test wciaz dziela te same szumy. Zmierzone na danych o calkiem
    STALYM efekcie: wersja wewnatrzprobkowa uznawala ranking za dzialajacy w
    20% prob, wersja cross-fit w 16.7%, przy nominalnych 5%. Poprawka HC3 w
    bootstrapie tego nie ruszyla, bo to nie jest problem z wariancja.

    Rozwiazanie Chernozhukova i wspolautorow: podziel probe na pol, dopasuj
    predyktor na polowie A, a grupy utworz i efekty oszacuj WYLACZNIE na
    polowie B. Zaden y uzyty w tescie nie bral wtedy udzialu w tworzeniu grup.

    Cena jest realna: ramie 1nq ma 41 kwartalow, wiec w polowie testowej
    zostaje ich dwadziescia, a przy trzech grupach po siedem. Moc bedzie niska,
    szczegolnie dla ramienia bezposredniego (18 kwartalow, dziewiec w polowie
    testowej) — dla niego sensowne sa dwie grupy, nie trzy. Niska moc to tutaj
    uczciwa informacja o tym, ile naprawde wiadomo, a nie wada procedury.

    Agregacja po podzialach: pojedynczy podzial jest loteria, wiec powtarzamy go
    n_splits razy i raportujemy 2 x mediana p-wartosci, obcieta do jedynki. To
    konserwatywna regula z tej samej pracy, wazna bez zalozen o zaleznosci
    miedzy podzialami.
    """
    dy = np.asarray(dy, dtype=float).ravel()
    T = np.asarray(T).astype(int)
    X = np.asarray(X, dtype=float)
    n = len(dy)
    rng = np.random.default_rng(seed)

    rows, first_groups = [], pd.DataFrame()
    for s in range(n_splits):
        order = rng.permutation(n)
        test = np.zeros(n, dtype=bool)
        test[order[n // 2:]] = True
        train = ~test

        try:
            pred = np.asarray(cate_fit_fn(dy, T, X, train), dtype=float).ravel()
        except Exception as exc:                              # pragma: no cover
            log.debug("podzial %d: predyktor padl: %s", s, exc)
            continue

        g = gates(pred[test], dy[test], T[test], X[test], arm_index,
                  n_groups=n_groups, out_of_fold=True,
                  n_wild=n_wild, seed=seed + s)
        if g["failed"]:
            continue
        if first_groups.empty:
            first_groups = g["groups"]
        rows.append({
            "split": s,
            "top_minus_bottom": g["top_minus_bottom"],
            "p": g["top_minus_bottom_p"],
            "n_treated_test": int(g["groups"]["n"].sum()),
        })

    splits = pd.DataFrame(rows)
    if splits.empty or splits["p"].isna().all():
        return {"failed": "zaden podzial nie dal wyniku", "splits": splits,
                "p_aggregated": np.nan, "groups": first_groups}

    p_med = float(np.nanmedian(splits["p"]))
    return {
        "failed": None,
        "splits": splits,
        "n_splits_ok": int(splits["p"].notna().sum()),
        "top_minus_bottom_median": float(np.nanmedian(splits["top_minus_bottom"])),
        "p_median": p_med,
        "p_aggregated": float(min(1.0, 2.0 * p_med)),
        "groups": first_groups,
    }


def dispersion_placebo(
    cate_fn,
    dy: np.ndarray,
    X: np.ndarray,
    T_real: np.ndarray,
    T_fakes: list[np.ndarray],
    arms: dict[int, str],
) -> pd.DataFrame:
    """
    Rozrzut CATE na danych rzeczywistych wobec rozrzutu na sztucznym leczeniu.

    Najostrzejszy z trzech testow, bo nie pyta o postac funkcyjna ani o
    istotnosc wspolczynnikow, tylko wprost: czy procedura, ktora ma znajdowac
    heterogenicznosc, znajduje jej MNIEJ, gdy leczenia nie bylo. Jesli
    odchylenie standardowe CATE na danych rzeczywistych miesci sie w rozkladzie
    uzyskanym na losowaniach placebo, to cala obserwowana heterogenicznosc jest
    wytworem dopasowania.

    cate_fn(dy, T, X) -> {arm: wektor CATE} — pozwala przepuscic tym samym
    testem i CATE liniowy z interacted_did, i CATE z lasu.

    T_fakes dostarcza wywolujacy, zwykle z spatial_placebo_assignment, zeby
    sztuczne przypisanie bylo dokladnie takie samo jak w bramce placebo.
    """
    rows = []
    real = cate_fn(dy, T_real, X)
    for arm in arms.values():
        v = np.asarray(real[arm], dtype=float)
        rows.append({"draw": -1, "kind": "real", "arm": arm,
                     "sd": float(np.nanstd(v, ddof=1)),
                     "iqr": float(np.nanpercentile(v, 75) - np.nanpercentile(v, 25))})

    for d, T_fake in enumerate(T_fakes):
        try:
            fake = cate_fn(dy, T_fake, X)
        except Exception as exc:                              # pragma: no cover
            log.debug("losowanie %d: %s", d, exc)
            continue
        for arm in arms.values():
            v = np.asarray(fake[arm], dtype=float)
            rows.append({"draw": d, "kind": "placebo", "arm": arm,
                         "sd": float(np.nanstd(v, ddof=1)),
                         "iqr": float(np.nanpercentile(v, 75)
                                      - np.nanpercentile(v, 25))})
    return pd.DataFrame(rows)


def dispersion_verdict(disp: pd.DataFrame, arm: str) -> dict:
    """
    Podsumowanie testu rozrzutu dla jednego ramienia.

    p liczone jak w pozostalych testach randomizacyjnych, z obserwacja
    wliczona w mianownik: (1 + #{placebo >= real}) / (1 + #placebo). Przy n
    losowaniach najmniejsza osiagalna wartosc to 1/(n+1), wiec nie nalezy jej
    porownywac z progiem 0.05, dopoki losowan nie jest co najmniej 20.
    """
    sub = disp[disp["arm"] == arm]
    real = sub.loc[sub["kind"] == "real", "sd"]
    draws = sub.loc[sub["kind"] == "placebo", "sd"].to_numpy(dtype=float)
    draws = draws[np.isfinite(draws)]
    if real.empty or len(draws) == 0:
        return {"arm": arm, "sd_real": np.nan, "sd_placebo_mean": np.nan,
                "sd_placebo_max": np.nan, "p": np.nan,
                "verdict": "brak danych"}
    sd_real = float(real.iloc[0])
    p = float((1 + np.sum(draws >= sd_real)) / (1 + len(draws)))
    exceeds = sd_real > draws.max()
    return {
        "arm": arm,
        "sd_real": sd_real,
        "sd_placebo_mean": float(draws.mean()),
        "sd_placebo_max": float(draws.max()),
        "n_draws": int(len(draws)),
        "p": p,
        "verdict": ("heterogeneity exceeds placebo" if exceeds
                    else "heterogeneity within placebo range"),
    }


def rank_agreement(a: np.ndarray, b: np.ndarray) -> dict:
    """
    Czy dwa estymatory zgadzaja sie, ktory kwartal jest lepszy.

    Pytanie pomocnicze, ale rozstrzygajace w jedna strone: jesli las i
    interakcyjny DiD szereguja kwartaly inaczej, to najwyzej jeden z nich ma
    racje, a optymalizacja oparta na jednym z nich dalaby inny plan niz oparta
    na drugim. Zgodnosc niczego nie dowodzi; niezgodnosc dowodzi, ze ranking
    jest wrazliwy na wybor estymatora.
    """
    from scipy import stats

    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return {"n": int(ok.sum()), "pearson": np.nan, "spearman": np.nan,
                "spearman_p": np.nan}
    rho, p = stats.spearmanr(a[ok], b[ok])
    return {
        "n":          int(ok.sum()),
        "pearson":    float(np.corrcoef(a[ok], b[ok])[0, 1]),
        "spearman":   float(rho),
        "spearman_p": float(p),
    }
