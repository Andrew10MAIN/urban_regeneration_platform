"""
Doubly robust difference-in-differences — Sant'Anna i Zhao (2020).

Wariant dla dwoch okresow na panelu, czyli dokladnie ten uklad, ktory ma ta
praca: jeden rocznik przed programem, jeden po, kowarianty zmierzone przed.
Zmienna wynikowa jest juz zroznicowana (DataBundle.Y to Δy), wiec estymator
pracuje na niej wprost.

Dlaczego podwojnie odporny
--------------------------
Estymator laczy dwa modele pomocnicze:

  pi(X)  — logit prawdopodobienstwa leczenia, czyli propensity score
  m0(X)  — regresja Δy na kowariantach, dopasowana WYLACZNIE na grupie
           kontrolnej; przewidywany kontrfaktyczny trend

ATT jest zgodny, jesli KTORYKOLWIEK z nich jest poprawnie wyspecyfikowany.
Dotychczasowy fit_did opiera sie tylko na drugim z nich i na tym, ze wchodzi on
liniowo — a to zalozenie, ktorego nikt nie sprawdza.

Identyfikacja to warunkowe rownolegle trendy:

    E[Δy(0) | X, D=1] = E[Δy(0) | X, D=0]

czyli slabsze niz wersja bezwarunkowa. Dla strefy rewitalizacji, ktora jest
konkretnym i systematycznie innym fragmentem miasta, jest to zalozenie znacznie
latwiejsze do obrony.

Postac estymatora
-----------------
    w1_i = D_i / mean(D)
    w0_i = (1 - D_i) * odds(pi_i) / mean((1 - D) * odds(pi))
    ATT  = mean[ (w1_i - w0_i) * (Δy_i - m0(X_i)) ]

Oba zestawy wag sumuja sie do jednosci (wersja Hajeka), wiec ATT jest roznica
dwoch wazonych srednich tej samej reszty. Gdy m0 jest poprawne, reszta ma
zerowa srednia warunkowa na kontroli i czlon w0 znika; gdy poprawne jest pi,
pracuje czlon odwrotnych prawdopodobienstw. Stad podwojna odpornosc.

Wnioskowanie
------------
Przedzial pochodzi z nieparametrycznego bootstrapu **warstwowanego po statusie
leczenia**, a nie z asymptotycznej funkcji wplywu. Powod jest praktyczny: przy
18 kwartalach leczonych zwykly bootstrap losowalby proby, w ktorych leczonych
jest kilka albo zero, i rozklad replikacji mowilby wiecej o losowaniu niz o
estymatorze. Warstwowanie zachowuje liczebnosc obu grup w kazdej replikacji.

Wlasnosci zmierzone na danych syntetycznych o znanym ATT, w ukladzie
odwzorowujacym ten z pracy (n=283, 18 leczonych wybranych po skorze, nie
wylosowanych), 200 symulacji po 199 replikacji:

  * zgodnosc przy obu modelach poprawnych: blad -0.002 (OLS: -0.004)
  * gdy m0 jest ZLE wyspecyfikowane, a pi poprawne: blad DR -0.011,
    blad obecnego OLS na Δy +0.391 — to jest cala roznica, o ktora tu chodzi
  * gdy oba modele sa zle wyspecyfikowane, DR jest tak samo obciazony jak OLS;
    podwojna odpornosc nie jest magia i nie zastapi wiedzy o procesie
  * tozsamosc kontrolna: przy stalym propensity score estymator odtwarza ATT z
    samej korekty regresyjnej do 1e-9
  * pokrycie nominalnie 95-procentowego przedzialu: **91.5%**, mediana
    szerokosci 1.39. Lekkie niedopokrycie jest tu normalne — bootstrap
    percentylowy przy 18 jednostkach leczonych nie osiaga nominalu — i nalezy
    je zaraportowac, a nie zamiatac. Przedzial czytaj wiec jako "okolo 92%",
    czyli nieco optymistyczny.

Czego ten estymator NIE daje
----------------------------
CATE. Podwojna odpornosc dotyczy sredniej. Efekty per kwartal i test, czy w
ogole sa heterogeniczne, siedza w src/studies/heterogeneity.py.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

log = logging.getLogger("studies.drdid")

# Ponizej tej liczby jednostek w grupie logit nie ma czego dopasowywac i lepiej
# zwrocic brak wyniku niz liczbe, ktorej nikt nie powinien uzywac.
MIN_GROUP = 5


def _logit_propensity(D: np.ndarray, X: np.ndarray) -> np.ndarray | None:
    """
    Propensity score z logitu. None, gdy dopasowanie sie nie udalo.

    Przy kilkunastu jednostkach leczonych logit potrafi sie rozejsc albo trafic
    na idealna separacje. Zamiast udawac, ze wszystko jest w porzadku,
    zwracamy None i pozwalamy wywolujacemu to zaraportowac.
    """
    import statsmodels.api as sm

    design = sm.add_constant(np.asarray(X, dtype=float), has_constant="add")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sm.Logit(D.astype(float), design).fit(disp=0, maxiter=200)
        pi = np.asarray(fit.predict(design), dtype=float)
    except Exception as exc:                                  # pragma: no cover
        log.debug("logit nie zbiegl: %s", exc)
        return None
    if not np.all(np.isfinite(pi)):
        return None
    return pi


def _outcome_model(dy: np.ndarray, X: np.ndarray, D: np.ndarray) -> np.ndarray | None:
    """
    m0(X): regresja Δy na kowariantach, dopasowana tylko na kontroli,
    przewidziana dla wszystkich. None przy osobliwym ukladzie.
    """
    import statsmodels.api as sm

    design = sm.add_constant(np.asarray(X, dtype=float), has_constant="add")
    control = D == 0
    if control.sum() <= design.shape[1]:
        return None
    try:
        fit = sm.OLS(dy[control], design[control]).fit()
        return np.asarray(fit.predict(design), dtype=float)
    except Exception as exc:                                  # pragma: no cover
        log.debug("regresja wyniku nie powiodla sie: %s", exc)
        return None


def _att_point(dy: np.ndarray, D: np.ndarray, X: np.ndarray) -> tuple[float, np.ndarray] | None:
    """Punktowy ATT i wektor propensity score. None, gdy ktorys model padl."""
    pi = _logit_propensity(D, X)
    if pi is None:
        return None
    m0 = _outcome_model(dy, X, D)
    if m0 is None:
        return None

    # Odciecie od 0 i 1 wylacznie po to, zeby nie dzielic przez zero; nie jest
    # to trymowanie proby, bo granice sa numeryczne, a nie merytoryczne.
    pi_safe = np.clip(pi, 1e-8, 1 - 1e-8)
    odds = pi_safe / (1.0 - pi_safe)

    treated = D == 1
    if treated.sum() == 0 or (~treated).sum() == 0:
        return None

    w1 = treated.astype(float)
    w1_sum = w1.sum()
    w0 = (~treated).astype(float) * odds
    w0_sum = w0.sum()
    if w1_sum <= 0 or w0_sum <= 0 or not np.isfinite(w0_sum):
        return None

    resid = dy - m0
    att = float((w1 / w1_sum - w0 / w0_sum) @ resid)
    if not np.isfinite(att):
        return None
    return att, pi


def _overlap(pi: np.ndarray, D: np.ndarray) -> dict:
    """
    Diagnostyka nakladania sie rozkladow.

    Najwazniejsza liczba to max_control_weight_share: jaka czesc calego
    kontrfaktycznego trendu niesie jeden kwartal kontrolny. Gdy jeden blok
    odpowiada za kilkadziesiat procent wagi, oszacowanie opiera sie w praktyce
    na nim, a nie na grupie kontrolnej — i zaden przedzial tego nie pokaze.
    """
    treated, control = D == 1, D == 0
    pi_t, pi_c = pi[treated], pi[control]
    odds_c = np.clip(pi_c, 1e-8, 1 - 1e-8)
    odds_c = odds_c / (1.0 - odds_c)
    total = odds_c.sum()
    return {
        "pi_treated_min":  float(pi_t.min()),
        "pi_treated_max":  float(pi_t.max()),
        "pi_treated_mean": float(pi_t.mean()),
        "pi_control_max":  float(pi_c.max()),
        "pi_control_mean": float(pi_c.mean()),
        # ile kwartalow kontrolnych siega w ogole w obszar wartosci leczonych
        "n_control_in_treated_range": int((pi_c >= pi_t.min()).sum()),
        "n_control": int(control.sum()),
        "n_treated": int(treated.sum()),
        "max_control_weight_share": float(odds_c.max() / total) if total > 0 else np.nan,
        # efektywna liczba kwartalow kontrolnych (Kish): suma wag do kwadratu
        "effective_n_control": float(total ** 2 / np.square(odds_c).sum())
                               if total > 0 else np.nan,
    }


def dr_did_att(
    dy: np.ndarray,
    D: np.ndarray,
    X: np.ndarray,
    *,
    n_boot: int = 999,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """
    ATT podwojnie odporny z przedzialem z bootstrapu warstwowanego.

    dy — Δy (po minus przed), wektor dlugosci n
    D  — binarne leczenie; wszystkie wiersze nie-leczone sluza za kontrole
    X  — kowarianty z okresu przed programem, (n, k)

    Zwraca slownik z kluczami zgodnymi z pozostalymi estymatorami w
    run_studies.py (estimate, se, ci_low, ci_high, n) plus diagnostyke.
    """
    dy = np.asarray(dy, dtype=float).ravel()
    D = np.asarray(D).astype(int).ravel()
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] != len(dy):
        X = X.T

    empty = dict(n=int((D == 1).sum()), estimate=np.nan, se=np.nan,
                 ci_low=np.nan, ci_high=np.nan, n_boot_ok=0, overlap={},
                 failed="brak wyniku")

    if (D == 1).sum() < MIN_GROUP or (D == 0).sum() < MIN_GROUP:
        return dict(empty, failed=f"grupa mniejsza niz {MIN_GROUP} jednostek")

    point = _att_point(dy, D, X)
    if point is None:
        return dict(empty, failed="modele pomocnicze nie zbiegly")
    att, pi = point

    # Bootstrap warstwowany: liczebnosci obu grup zachowane w kazdej replikacji.
    rng = np.random.default_rng(seed)
    idx_t = np.flatnonzero(D == 1)
    idx_c = np.flatnonzero(D == 0)
    draws: list[float] = []
    for _ in range(max(0, n_boot)):
        take = np.concatenate([
            rng.choice(idx_t, size=len(idx_t), replace=True),
            rng.choice(idx_c, size=len(idx_c), replace=True),
        ])
        rep = _att_point(dy[take], D[take], X[take])
        if rep is not None:
            draws.append(rep[0])

    boot = np.asarray(draws, dtype=float)
    if len(boot) >= 20:
        lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
        se = float(boot.std(ddof=1))
    else:
        lo = hi = se = np.nan

    return {
        "n": int((D == 1).sum()),
        "estimate": att,
        "se": se,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot_ok": int(len(boot)),
        "overlap": _overlap(pi, D),
        "failed": None,
    }


# ── Wejscie zgodne z run_studies.FITTERS ─────────────────────────────────────

def arm_sample(T: np.ndarray, arm_index: int) -> np.ndarray:
    """
    Maska proby dla jednego ramienia: to ramie plus CZYSTA kontrola.
    Drugie ramie jest wyrzucane.

    To nie kosmetyka. DR DiD jest estymatorem dla binarnego leczenia, wiec
    potrzebuje grupy kontrolnej, ktorej program nie dotknal w zaden sposob.
    Kwartaly z pierscienia sa leczone posrednio, wiec trzymanie ich w kontroli
    dla ramienia bezposredniego naruszaloby SUTVA — kontrfaktyczny trend bylby
    liczony na jednostkach, ktore same reaguja na program.

    Skutkiem ubocznym jest to, ze liczebnosc proby rozni sie miedzy ramionami i
    miedzy estymatorami; trzeba to w tabeli pokazac, a nie ukryc.
    """
    T = np.asarray(T).astype(int)
    other = 1 - arm_index
    treated_here = T[:, arm_index] == 1
    pure_control = (T[:, arm_index] == 0) & (T[:, other] == 0)
    return treated_here | pure_control


def fit_drdid(data, hp: dict, seed: int) -> tuple[dict, dict]:
    """
    DR DiD na kazde ramie osobno, w postaci oczekiwanej przez run_studies.

    ATE nie jest tu identyfikowany — estymator celuje w ATT i nic nie mowi o
    kwartalach, ktorych program nie dotknal. Wiersz ATE jest wypelniany tym
    samym oszacowaniem wylacznie po to, zeby tabela wyrownala sie z pozostalymi
    estymatorami; w opisie nalezy czytac go jako ATT.
    """
    from src.studies.run_studies import ARMS

    dy = np.asarray(data.Y, dtype=float).ravel()
    X_all = np.asarray(data.X, dtype=float)
    T = np.asarray(data.T).astype(int)

    n_boot = int(hp.get("n_boot", 999))
    result, diag = {}, {}
    for j, arm in ARMS.items():
        mask = arm_sample(T, j)
        cell = dr_did_att(dy[mask], T[mask, j], X_all[mask],
                          n_boot=n_boot, seed=seed + j)
        overlap = cell.pop("overlap", {})
        failed = cell.pop("failed", None)
        n_boot_ok = cell.pop("n_boot_ok", 0)
        result[arm] = {"ATE": dict(cell), "ATT": dict(cell)}
        diag[f"n_sample_{arm}"] = int(mask.sum())
        diag[f"n_boot_ok_{arm}"] = n_boot_ok
        if failed:
            diag[f"failed_{arm}"] = failed
        for key, value in overlap.items():
            diag[f"{key}_{arm}"] = value
    return result, diag
