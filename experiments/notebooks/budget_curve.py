"""
Krzywa budzet -> funkcja celu: wczytanie, dopasowanie, punkt zwolnienia,
wykresy.

Kod dopasowania i wyznaczania punktu zwolnienia jest przeniesiony bez zmian
merytorycznych z optimization_experimenting2.ipynb, zeby wynik w notebooku byl
ten sam co wczesniej — zmienilo sie tylko miejsce, w ktorym mieszka.

Uzycie:
    from budget_curve import (load_objective_curve, load_optimized_vs_random,
                              fit_objective_curve, slowdown_point,
                              plot_objective_curve, plot_optimized_vs_random)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Budzet wchodzi do dopasowania w milionach PLN. Przy wartosciach rzedu 1e8
# dopasowanie nieliniowe jest zle uwarunkowane — parametry krzywych
# wykladniczych i logistycznych wychodza rzedu 1e-9 i optymalizator sie gubi.
BUDGET_UNIT = 1e6

# Paleta spojna z pozostalymi wykresami w pracy.
C_EMPIRICAL = "#c0392b"
C_FIT = "#2a78d6"
C_RANDOM = "#9aa0a6"
C_INK = "#0b0b0b"
C_MUTED = "#52514e"
C_GRID = "#e5e5e3"


# ── Wczytanie z bazy ─────────────────────────────────────────────────────────

def load_objective_curve(engine) -> pd.DataFrame:
    """
    Punkty krzywej: limit budzetowy i wartosc funkcji celu na scenariusz.

    Brane sa wylacznie scenariusze, ktore solver domknal. Scenariusz bez
    wartosci funkcji celu nie jest punktem o wartosci zero — jest brakiem
    pomiaru i wciagniecie go do dopasowania zagielo by krzywa w dol.
    """
    df = pd.read_sql(
        "SELECT optimization_id, cost_limit, cost_used, "
        "       objective_function_value AS objective, solution_status "
        "FROM results.optimization_summary "
        "WHERE objective_function_value IS NOT NULL "
        "ORDER BY cost_limit",
        engine,
    )
    if df.empty:
        raise RuntimeError(
            "Brak scenariuszy z wartoscia funkcji celu — uruchom optymalizacje.")
    return df


def load_optimized_vs_random(engine) -> pd.DataFrame:
    """
    Sumy upliftow: alokacja optymalna wobec sredniej z losowych alokacji tego
    samego budzetu.

    uplift_sum_random jest srednia z n_random_draws losowan, z ktorych kazde
    spelnia te same ograniczenia co ILP — ten sam budzet, ta sama spojnosc, ta
    sama liczba klastrow — i rozni sie wylacznie tym, ze kwartaly dobrano
    losowo, a nie wedlug przewidywanego upliftu.
    """
    df = pd.read_sql(
        "SELECT t.optimization_id, t.model_id, t.treatment, "
        "       t.uplift_sum_optimized, t.uplift_sum_random, "
        "       s.cost_limit, s.cost_used "
        "FROM results.total_optimized_uplifts t "
        "JOIN results.optimization_summary s USING (optimization_id) "
        "ORDER BY s.cost_limit",
        engine,
    )
    if df.empty:
        raise RuntimeError(
            "results.total_optimized_uplifts jest pusta — uruchom optymalizacje "
            "z wlaczonym benchmarkiem losowym (n_random_draws > 0).")
    return df


# ── Dopasowanie postaci funkcyjnej ───────────────────────────────────────────

def _linear(x, a, b):        return a + b * x
def _logarithmic(x, a, b):   return a + b * np.log(x)
def _power(x, a, b):         return a * np.power(x, b)
def _hyperbolic(x, vmax, k): return vmax * x / (k + x)                 # Michaelis-Menten
def _exp_sat(x, vmax, k):    return vmax * (1.0 - np.exp(-k * x))      # wysycenie wykladnicze
def _logistic(x, L, k, x0):  return L / (1.0 + np.exp(-k * (x - x0)))
def _gompertz(x, L, k, x0):  return L * np.exp(-np.exp(-k * (x - x0)))


def _initial_guesses(x, y):
    xm, ym = float(np.mean(x)), float(np.mean(y))
    ymax, ymin = float(np.max(y)), float(np.min(y))
    span = max(ymax - ymin, 1e-9)
    b_lin = np.polyfit(x, y, 1)
    return {
        "linear":      (_linear,      [b_lin[1], b_lin[0]]),
        "logarithmic": (_logarithmic, [ymin, span]),
        "power":       (_power,       [max(ymax, 1e-6) / xm, 1.0]),
        "hyperbolic":  (_hyperbolic,  [2.0 * ymax, xm]),
        "exp_sat":     (_exp_sat,     [1.3 * ymax, 1.0 / xm]),
        "logistic":    (_logistic,    [1.3 * ymax, 10.0 / (x.max() - x.min()), xm]),
        "gompertz":    (_gompertz,    [1.3 * ymax, 10.0 / (x.max() - x.min()), xm]),
    }


def _aicc(y, yhat, n_params):
    n = len(y)
    sse = float(np.sum((y - yhat) ** 2))
    if sse <= 0:
        sse = 1e-12
    aic = n * np.log(sse / n) + 2 * n_params
    denom = n - n_params - 1
    return aic + (2 * n_params * (n_params + 1) / denom if denom > 0 else np.inf)


def fit_objective_curve(budget_pln, objective, *, unit=BUDGET_UNIT):
    """
    Dopasowuje rodzine krzywych do punktow (budzet, funkcja celu) i zwraca
    ranking wedlug AICc wraz z najlepszym modelem.

    Kryterium wyboru to AICc, czyli AIC z poprawka na mala probe: karze za
    kazdy dodatkowy parametr, wiec krzywa trojparametrowa musi zauwazalnie
    poprawic dopasowanie, zeby wygrac z dwuparametrowa. Dla porownania
    raportowane sa tez R^2 skorygowane i RMSE.
    """
    from scipy.optimize import curve_fit

    x = np.asarray(budget_pln, dtype=float) / unit
    y = np.asarray(objective, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        raise ValueError(f"Za malo punktow do dopasowania: {len(x)}")

    sst = float(np.sum((y - y.mean()) ** 2)) or 1e-12
    results = []
    for name, (func, p0) in _initial_guesses(x, y).items():
        try:
            popt, _ = curve_fit(func, x, y, p0=p0, maxfev=200_000)
            yhat = func(x, *popt)
            if not np.all(np.isfinite(yhat)):
                continue
            sse = float(np.sum((y - yhat) ** 2))
            k = len(popt)
            r2 = 1.0 - sse / sst
            adj = 1.0 - (1.0 - r2) * (len(y) - 1) / max(len(y) - k - 1, 1)
            results.append({
                "model": name, "func": func, "params": popt, "n_params": k,
                "r2": r2, "adj_r2": adj,
                "rmse": float(np.sqrt(sse / len(y))),
                "aicc": _aicc(y, yhat, k),
            })
        except Exception:
            continue

    if not results:
        raise RuntimeError("Zadna krzywa sie nie dopasowala")
    results.sort(key=lambda r: r["aicc"])
    return results


def fit_table(fits) -> pd.DataFrame:
    """Ranking dopasowan jako tabela — do wklejenia do pracy."""
    return pd.DataFrame([
        {"model": f["model"], "k": f["n_params"], "adj_R2": round(f["adj_r2"], 5),
         "RMSE": round(f["rmse"], 4), "AICc": round(f["aicc"], 1)}
        for f in fits
    ])


def slowdown_point(fit, x_lo_pln, x_hi_pln, *, unit=BUDGET_UNIT, n=20001):
    """
    Punkt, w ktorym przyrost funkcji celu na dodatkowa jednostke budzetu
    przestaje rosnac i zaczyna slabnac.

    Dwa przypadki, rozstrzygane na podstawie ksztaltu dopasowanej krzywej:

    1. Krzywa ma odcinek wypukly, a potem wklesly (ksztalt S, np. logistyczna
       lub Gompertza). Wtedy pochodna ma maksimum wewnatrz zakresu — to punkt
       przegiecia, w ktorym druga pochodna zmienia znak. Przed nim kazda
       kolejna zlotowka daje wiecej niz poprzednia, za nim mniej.

    2. Krzywa jest wklesla na calym zakresie (logarytm, potega o wykladniku
       < 1, wysycenie). Wtedy przyrost slabnie od poczatku i punktu przegiecia
       nie ma. Uzywamy wowczas punktu najwiekszej krzywizny — "kolana" krzywej
       — liczonego na osiach przeskalowanych do [0, 1], zeby miara nie zalezala
       od jednostek budzetu i funkcji celu.
    """
    xs = np.linspace(x_lo_pln / unit, x_hi_pln / unit, n)
    ys = fit["func"](xs, *fit["params"])
    d1 = np.gradient(ys, xs)
    d2 = np.gradient(d1, xs)

    # Maksimum przyrostu musi gorowac nad obydwoma koncami o niezerowy ulamek
    # skali samego przyrostu. Bez tego progu prosta linia "ma" przegiecie,
    # bo np.gradient zwraca na niej wahania rzedu bledu maszynowego.
    scale = max(float(np.max(np.abs(d1))), 1e-12)
    i = int(np.argmax(d1))
    interior = (
        0 < i < n - 1
        and (d1[i] - d1[0]) > 0.01 * scale
        and (d1[i] - d1[-1]) > 0.01 * scale
    )

    # Jak bardzo przyrost slabnie na calym badanym zakresie. Przy krzywej
    # praktycznie prostej nie ma czego oznaczac — kazda jednostka budzetu daje
    # tyle samo i punkt "zwolnienia" bylby artefaktem szumu.
    decline = 1.0 - (d1[-1] / d1[0]) if abs(d1[0]) > 1e-12 else 0.0

    if interior:
        kind = "inflection"
        idx = i
    else:
        xn = (xs - xs.min()) / max(float(np.ptp(xs)), 1e-12)
        yn = (ys - ys.min()) / max(float(np.ptp(ys)), 1e-12)
        d1n = np.gradient(yn, xn)
        d2n = np.gradient(d1n, xn)
        kappa = np.abs(d2n) / np.power(1.0 + d1n ** 2, 1.5)
        kind = "knee" if decline >= 0.05 else "none"
        idx = int(np.argmax(kappa[1:-1])) + 1

    return {
        "kind": kind,
        "marginal_decline": float(decline),
        "budget_pln": float(xs[idx] * unit),
        "objective": float(ys[idx]),
        "marginal_at_point": float(d1[idx]),          # jednostki celu na 1 mln PLN
        "marginal_at_start": float(d1[0]),
        "marginal_at_end": float(d1[-1]),
        "share_of_final_objective": float(ys[idx] / ys[-1]) if ys[-1] else np.nan,
        "x_grid_pln": xs * unit,
        "y_grid": ys,
        "marginal_grid": d1,
    }


def nearest_scenario(curve: pd.DataFrame, budget_pln: float) -> pd.Series:
    """
    Scenariusz faktycznie policzony, lezacy najblizej wskazanego budzetu.

    Punkt zwolnienia pada na ciagla krzywa dopasowana, a rekomendacja musi
    wskazywac konkretny scenariusz z bazy — tylko dla niego istnieje
    rozwiazanie ILP, zbior kwartalow i benchmark losowy. Krok siatki to 5 mln,
    wiec odleglosc od krzywej nigdy nie przekracza 2,5 mln PLN.
    """
    idx = (curve["cost_limit"] - budget_pln).abs().idxmin()
    return curve.loc[idx]


def describe_slowdown(sp: dict) -> str:
    """Opis slowny punktu zwolnienia — do wydruku w notebooku."""
    label = {
        "inflection": "punkt przegiecia — przyrost przestaje rosnac",
        "knee":       "kolano krzywej — przyrost wyraznie slabnie",
        "none":       "brak — przyrost praktycznie staly",
    }[sp["kind"]]
    lines = [f"punkt zwolnienia: {label}"]
    if sp["kind"] != "none":
        lines += [
            f"  budzet   = {sp['budget_pln']/1e6:,.1f} mln PLN",
            f"  cel      = {sp['objective']:.4f}  "
            f"({sp['share_of_final_objective']*100:.1f}% wartosci przy najwyzszym budzecie)",
            f"  przyrost = {sp['marginal_at_point']:.5f} jedn. celu na 1 mln PLN "
            f"(start {sp['marginal_at_start']:.5f}, koniec {sp['marginal_at_end']:.5f})",
        ]
    lines.append(f"  spadek przyrostu na calym zakresie: {sp['marginal_decline']*100:.1f}%")
    return "\n".join(lines)


# ── Wykresy ──────────────────────────────────────────────────────────────────

def _style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(C_MUTED)
    ax.grid(axis="y", color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=C_MUTED)


def plot_objective_curve(curve: pd.DataFrame, best: dict, sp: dict, *,
                         figsize=(9, 6.5), title="Objective vs budget limit"):
    """Krzywa empiryczna, dopasowanie i punkt zwolnienia + panel przyrostu."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    fig, (ax, axm) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})

    ax.plot(curve["cost_limit"], curve["objective"],
            color=C_EMPIRICAL, linewidth=1.2, linestyle="--", marker="o",
            markersize=5, markeredgecolor="white", markeredgewidth=0.8,
            label="objective (ILP)", zorder=3)
    ax.plot(sp["x_grid_pln"], sp["y_grid"], color=C_FIT, linewidth=2.5,
            label=f'fit: {best["model"]}  (adj R² = {best["adj_r2"]:.4f})',
            zorder=2)

    if sp["kind"] != "none":
        ax.axvline(sp["budget_pln"], color=C_MUTED, linestyle=":", linewidth=1.4,
                   zorder=1)
        ax.plot([sp["budget_pln"]], [sp["objective"]], marker="o", markersize=11,
                markerfacecolor="none", markeredgecolor=C_INK, markeredgewidth=2,
                linestyle="none", zorder=4,
                label=f'{sp["kind"]}: PLN {sp["budget_pln"]/1e6:,.0f}m')
        ax.annotate(f"{sp['budget_pln']/1e6:,.0f}m\n{sp['objective']:.2f}",
                    (sp["budget_pln"], sp["objective"]),
                    xytext=(10, -22), textcoords="offset points",
                    fontsize=9, color=C_INK)

    y_vals = np.concatenate([curve["objective"].values, sp["y_grid"]])
    ax.set_xlim(left=0, right=curve["cost_limit"].max() * 1.05)
    ax.set_ylim(bottom=min(0.0, float(y_vals.min())))
    _style_axis(ax)
    ax.set_ylabel("Objective", color=C_MUTED)
    ax.set_title(title, loc="left", color=C_INK)
    ax.legend(frameon=False, loc="upper left", labelcolor=C_MUTED, fontsize=9)

    axm.plot(sp["x_grid_pln"], sp["marginal_grid"], color=C_FIT, linewidth=2)
    if sp["kind"] != "none":
        axm.axvline(sp["budget_pln"], color=C_MUTED, linestyle=":", linewidth=1.4)
        axm.plot([sp["budget_pln"]], [sp["marginal_at_point"]], marker="o",
                 markersize=7, markerfacecolor="none", markeredgecolor=C_INK,
                 markeredgewidth=1.8)
    axm.set_xlim(ax.get_xlim())
    axm.set_ylim(bottom=0)
    axm.spines["left"].set_position(("data", 0))
    _style_axis(axm)
    axm.set_xlabel("Budget limit", color=C_MUTED)
    axm.set_ylabel("d(Objective)/d(PLN m)", color=C_MUTED, fontsize=9)
    axm.xaxis.set_major_locator(mticker.MultipleLocator(50_000_000))
    axm.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1e6:.0f}m"))
    return fig, (ax, axm)


def plot_optimized_vs_random(row: pd.Series, *, figsize=(6.2, 5.6),
                             unit_label="additional building permits",
                             title=None):
    """
    Dwa slupki: suma upliftow pierscienia w wybranym scenariuszu wobec
    sredniej z losowych alokacji tego samego budzetu.

    Oba slupki pochodza z tych samych oszacowan efektu, wiec roznica mierzy
    wartosc samego DOBORU kwartalow przy ustalonym budzecie i ustalonych
    ograniczeniach przestrzennych. Nie jest to dowod na trafnosc przewidywan —
    o tym mowi test heterogenicznosci, a nie ten wykres.
    """
    import matplotlib.pyplot as plt

    opt = float(row["uplift_sum_optimized"])
    rnd = float(row["uplift_sum_random"])
    budget_mln = float(row["cost_limit"]) / 1e6

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(
        ["ILP optimisation", "Random selection\n(mean of draws)"],
        [opt, rnd],
        color=[C_FIT, C_RANDOM], width=0.58, zorder=3,
        edgecolor="white", linewidth=1.2,
    )
    for bar, value in zip(bars, (opt, rnd)):
        ax.annotate(f"{value:.1f}",
                    (bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=12, color=C_INK, fontweight="bold")

    if rnd > 0:
        gain = opt - rnd
        ax.annotate(
            f"+{gain:.1f}  ({100 * gain / rnd:.0f}%)",
            xy=(0.5, max(opt, rnd)), xycoords=("axes fraction", "data"),
            xytext=(0, 34), textcoords="offset points",
            ha="center", fontsize=11, color=C_EMPIRICAL, fontweight="bold")

    ax.set_ylim(0, max(opt, rnd) * 1.28)
    _style_axis(ax)
    ax.set_ylabel(f"Total ring uplift\n[{unit_label}]", color=C_MUTED)
    ax.set_title(
        title or f"Budget PLN {budget_mln:,.0f}m — uplift-based vs random selection",
        loc="left", color=C_INK, fontsize=11)
    fig.tight_layout()
    return fig, ax


# ── Mapy: scenariusz wybrany wobec losowych ──────────────────────────────────

C_DIRECT = "#1f4e96"      # kwartaly remontowane
C_SPILL = "#8fb8e8"       # pierscien, ktory zbiera efekt posredni
C_CAND = "#d9d9d6"        # kwartaly kandydujace, ktorych nie wybrano
C_BASE = "#f2f2f0"        # reszta miasta — poza zbiorem kandydatow

WEB_MERCATOR = 3857


def load_blocks(engine):
    """Geometria wszystkich kwartalow — tlo dla map."""
    import geopandas as gpd
    gdf = gpd.read_postgis(
        "SELECT block_id, geometry FROM core.urban_blocks_geom",
        engine, geom_col="geometry")
    gdf["block_id"] = gdf["block_id"].astype(int)
    return gdf


def load_programme_blocks(engine, *, which: str = "d1nq") -> set[int]:
    """
    Kwartaly objete programem rewitalizacji — do obrysowania na mapach.

    which='d1nq' to jednostki faktycznie zrewitalizowane, czyli obszar samego
    programu. which='all' dokłada pierscien pierwszego rzedu wokol nich, czyli
    obszar, na ktorym szacowany byl efekt posredni.

    Rok brany jest najpozniejszy dostepny, bo przypisanie do leczenia opisuje
    stan po zakonczeniu programu.
    """
    column = {"d1nq": "treated_d1nq", "all": "treated_all"}[which]
    df = pd.read_sql(
        f"SELECT block_id FROM core.urban_blocks "
        f"WHERE year = (SELECT max(year) FROM core.urban_blocks) "
        f"AND {column} > 0",
        engine)
    return set(df["block_id"].astype(int))


def prepare_inputs(engine, config) -> dict:
    """
    Zbior kandydatow, koszty i sasiedztwa — dokladnie te, ktorymi dysponowal
    optymalizator.

    Wolane raz i przekazywane dalej, bo budowa sasiedztw to przestrzenne
    zlaczenie po calej geometrii i nie ma powodu robic go dwa razy w jednym
    notebooku.
    """
    from src.ml.backfill_total_uplifts import prepare
    return prepare(config, engine)


def candidate_ids(prep: dict) -> set[int]:
    """
    Kwartaly, ktore w ogole mogly zostac wybrane.

    To jest warstwa, bez ktorej mapa wprowadza w blad. Zmienna y w modelu jest
    okreslona WYLACZNIE na tym zbiorze, wiec pierscien nigdy nie siegnie poza
    niego — ani na kwartaly juz zrewitalizowane, ani na te, ktore wypadly ze
    zbioru wspolnego przez czesciowe pokrycie zmiennych. Na mapie calego miasta
    wyglada to jak brakujacy sasiad, a jest ograniczeniem modelu.

    Stad tez biora sie bardzo male pierscienie w niektorych losowaniach:
    klaster, ktory wyladowal przy brzegu obszaru kandydujacego, ma wiekszosc
    sasiadow poza nim i nie zalicza ich do efektu posredniego.
    """
    return set(prep["gdf"]["block_id"].astype(int))


def selection_metrics(selection: dict, prep: dict) -> dict:
    """
    Koszt i suma upliftu dla gotowego wyboru kwartalow.

    Liczone z tej samej macierzy, ktorej uzywal optymalizator, wiec wartosci na
    mapie zgadzaja sie z tym, co jest w bazie. Koszt obciaza wylacznie kwartaly
    remontowane; uplift pochodzi z pierscienia, bo tylko ramie 1nq przeszlo
    test placebo i tylko ono wchodzi do funkcji celu.
    """
    index = {int(b): i for i, b in enumerate(prep["gdf"]["block_id"])}
    cost = prep["cost"]
    U_raw = prep["U_raw"]

    direct_rows = [index[b] for b in selection["direct"] if b in index]
    spill_rows = [index[b] for b in selection["spillover"] if b in index]

    uplift = 0.0
    for col in prep["direct_cols"]:
        uplift += float(U_raw[col].values[direct_rows].sum()) if direct_rows else 0.0
    for col in prep["indirect_cols"]:
        uplift += float(U_raw[col].values[spill_rows].sum()) if spill_rows else 0.0

    return {
        "cost_used": float(cost[direct_rows].sum()) if direct_rows else 0.0,
        "uplift_sum": uplift,
    }


def load_selection(engine, optimization_id: str, prep: dict | None = None, *,
                   label: str = "Chosen scenario") -> dict:
    """
    Kwartaly wybrane w danym scenariuszu, w podziale na role.

    Gdy podany jest prep, do wyniku dochodzi koszt i suma upliftu — mapa
    podpisuje nimi panel, wiec bez tego podpis bylby niepelny.
    """
    df = pd.read_sql(
        "SELECT block_id, role FROM results.optimization_selection "
        "WHERE optimization_id = %(oid)s",
        engine, params={"oid": optimization_id})
    if df.empty:
        raise RuntimeError(
            f"Brak wyboru dla {optimization_id} w results.optimization_selection.")
    out = {
        "label": label,
        "optimization_id": optimization_id,
        "direct": set(df.loc[df["role"] == "direct", "block_id"].astype(int)),
        "spillover": set(df.loc[df["role"] == "spillover", "block_id"].astype(int)),
    }
    if prep is not None:
        out.update(selection_metrics(out, prep))
    return out


def random_selections(prep: dict, config, cost_limit: float, *, n: int = 4,
                      seed: int | None = None, max_tries: int = 500
                      ) -> tuple[list[dict], dict]:
    """
    Losowe alokacje tego samego budzetu, wygenerowane ta sama procedura co
    benchmark w optymalizatorze. Zwraca (lista, statystyki).

    Pokazywane sa wylacznie alokacje ROZNE od siebie. Powtorki nie sa bledem:
    kandydatow jest kilkadziesiat, a jeden scenariusz zajmuje kilkanascie
    kwartalow, wiec liczba spojnych zbiorow mieszczacych sie w budzecie jest
    ograniczona i to samo ulozenie wypada wielokrotnie. Cztery identyczne
    panele niczego jednak nie ilustruja, wiec duplikaty sa pomijane, a ich
    udzial raportowany w statystykach — bo sam w sobie mowi, jak maly jest
    obszar manewru przy tym zbiorze kandydatow.

    Uwaga, ktora musi trafic do opisu rysunku: pojedyncze losowania NIE sa
    zapisywane w bazie — przechowywana jest tylko ich srednia w
    results.total_optimized_uplifts. Te mapy sa wiec swiezymi losowaniami z
    tego samego rozkladu, a nie tymi, ktore zlozyly sie na slupek.

    Kazda alokacja spelnia te same ograniczenia co ILP: rosnie wszerz od
    losowego ziarna po sasiedztwie rook, az kolejny kwartal nie miesci sie w
    budzecie, a pierscien powstaje po sasiedztwie queen — w obrebie zbioru
    kandydatow, patrz candidate_ids().
    """
    from src.ml.optimizer import _induce_spillover, _random_contiguous_selection

    cost = prep["cost"]
    block_ids = prep["gdf"]["block_id"].astype(int).to_numpy()

    rng = np.random.default_rng(config.random_seed if seed is None else seed)
    out: list[dict] = []
    seen: set[frozenset] = set()
    tries = 0
    while len(out) < n and tries < max_tries:
        tries += 1
        sel = _random_contiguous_selection(rng, cost, prep["neigh"],
                                           float(cost_limit), config.n_clusters)
        key = frozenset(np.flatnonzero(sel).tolist())
        if not key or key in seen:
            continue
        seen.add(key)
        spil = _induce_spillover(sel, prep["neigh_spill"])
        draw = {
            "label": f"Random scenario {len(out) + 1}",
            "direct": set(block_ids[sel].tolist()),
            "spillover": set(block_ids[spil].tolist()),
            "n_direct": int(sel.sum()),
        }
        draw.update(selection_metrics(draw, prep))
        out.append(draw)

    stats = {
        "losowan": tries,
        "roznych": len(seen),
        "udzial_powtorek": 1.0 - len(seen) / tries if tries else np.nan,
        "n_kandydatow": len(block_ids),
    }
    return out, stats


def _draw_programme_outline(ax, blocks, programme: set[int], *,
                            linewidth: float = 2.2, zorder: int = 6,
                            snap: float = 1.0):
    """
    Wspolna granica kwartalow objetych programem — jedna gruba czarna linia.

    Kwartaly sa najpierw scalane w jedna geometrie, a dopiero potem rysowany
    jest jej brzeg. Rysowanie obrysow pojedynczych kwartalow daloby siatke
    linii wewnatrz obszaru zamiast jego granicy.

    snap (w jednostkach ukladu, czyli w metrach dla EPSG:2180 i 3857) domyka
    wloskowate szczeliny miedzy sasiadujacymi kwartalami przed scaleniem.
    Granice z digitalizacji rzadko stykaja sie idealnie — ten sam problem jest
    juz zaadresowany w optymalizatorze stala ROOK_MIN_SHARED_EDGE_M — a nawet
    milimetrowa szczelina sprawia, ze union_all zostawia dwa osobne wielokaty
    i na mapie pojawia sie linia tam, gdzie granicy nie ma.
    """
    import geopandas as gpd

    area = blocks[blocks["block_id"].isin(programme)]
    if area.empty:
        return
    merged = area.geometry.buffer(snap).union_all().buffer(-snap)
    if merged.is_empty:                     # snap zjadl cala geometrie
        merged = area.geometry.union_all()
    gpd.GeoSeries([merged.boundary], crs=area.crs).plot(
        ax=ax, color="#0b0b0b", linewidth=linewidth, zorder=zorder)


def _panel_title(selection: dict) -> str:
    """
    Podpis panelu: nazwa scenariusza, koszt i suma upliftu.

    Koszt i uplift pojawiaja sie tylko wtedy, gdy wyliczyl je
    selection_metrics — podpis bez nich jest niepelny, ale lepszy niz zero
    zamiast brakujacej liczby.
    """
    lines = [selection.get("label", "")]
    if "cost_used" in selection:
        lines.append(f"Budget: PLN {selection['cost_used'] / 1e6:,.1f}m")
    if "uplift_sum" in selection:
        lines.append(f"Building permits uplift: {selection['uplift_sum']:.1f}")
    lines.append(f"{len(selection['direct'])} renovated, "
                 f"{len(selection['spillover'])} in ring")
    return "\n".join(lines)


def _draw_map(ax, blocks, selection: dict, *, title: str, title_size: int,
              candidates: set[int] | None = None, programme: set[int] | None = None,
              programme_snap: float = 1.0, tiles: str | None = None,
              tiles_alpha: float = 1.0, base_alpha: float = 0.55):
    """Jeden panel mapy: tlo miasta, obszar kandydujacy, pierscien, remonty."""
    # Z kafelkami warstwa tla musi byc polprzezroczysta, inaczej zakryje podklad
    # i caly sens dokladania ortofotomapy przepada.
    alpha = base_alpha if tiles else 1.0

    blocks.plot(ax=ax, color=C_BASE, edgecolor="white", linewidth=0.25,
                alpha=alpha, zorder=1)

    if candidates:
        cand = blocks[blocks["block_id"].isin(candidates)]
        if len(cand):
            cand.plot(ax=ax, color=C_CAND, edgecolor="white", linewidth=0.3,
                      alpha=min(1.0, alpha + 0.2), zorder=2)

    spill = blocks[blocks["block_id"].isin(selection["spillover"])]
    if len(spill):
        spill.plot(ax=ax, color=C_SPILL, edgecolor="white", linewidth=0.4, zorder=3)

    direct = blocks[blocks["block_id"].isin(selection["direct"])]
    if len(direct):
        direct.plot(ax=ax, color=C_DIRECT, edgecolor="white", linewidth=0.5, zorder=4)

    if programme:
        _draw_programme_outline(ax, blocks, programme, snap=programme_snap)

    ax.set_title(title, loc="left", color=C_INK, fontsize=title_size)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)

    if tiles:
        # Kafelki dokladane po ustawieniu zasiegu osi, inaczej contextily
        # pobralby wycinek dla domyslnego zakresu, a nie dla mapy.
        from viz_utils import _add_tiles
        _add_tiles(ax, tiles, tiles_alpha)


def plot_scenario_vs_random_maps(blocks, chosen: dict, randoms: list[dict], *,
                                 budget_pln: float, candidates: set[int] | None = None,
                                 programme: set[int] | None = None,
                                 programme_snap: float = 1.0,
                                 tiles: str | None = "esri_gray",
                                 tiles_alpha: float = 1.0,
                                 zoom_to_candidates: bool = True,
                                 figsize=(14, 7.2), suptitle=None):
    """
    Scenariusz wybrany (duzy panel po lewej) wobec czterech losowych alokacji
    tego samego budzetu (cztery male panele po prawej, razem zajmujace tyle
    samo miejsca).

    Mapa pokazuje to, czego slupek pokazac nie moze: ze optymalizacja nie
    kupuje wiekszego ani drozszego obszaru, tylko INNY. Budzet, spojnosc i
    liczba klastrow sa w obu wariantach identyczne.

    tiles — klucz z viz_utils.TILE_SOURCES: 'esri_gray', 'esri_street',
    'esri_topo', 'positron', 'osm', 'esri' (zdjecia satelitarne) albo
    'ortho_pl' (ortofotomapa GUGiK). None wylacza podklad. Geometria jest
    przerzucana na EPSG:3857, bo tego wymagaja kafelki.

    zoom_to_candidates przycina wszystkie panele do obszaru kandydujacego.
    Przy pelnym zasiegu miasta kilkanascie kwartalow to kilka pikseli i
    rysunek nie niesie zadnej informacji — co bylo widac na pierwszej wersji.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    data = blocks.to_crs(WEB_MERCATOR) if tiles else blocks

    fig = plt.figure(figsize=figsize)
    # Podpisy maja teraz cztery wiersze, wiec panele potrzebuja wyraznie
    # wiecej miejsca nad soba niz przy jednowierszowym tytule.
    gs = fig.add_gridspec(2, 4, wspace=0.04, hspace=0.34,
                          left=0.01, right=0.99, top=0.80, bottom=0.03)
    ax_big = fig.add_subplot(gs[:, :2])
    ax_small = [fig.add_subplot(gs[r, 2 + c]) for r in range(2) for c in range(2)]
    axes = [ax_big, *ax_small]

    # Wspolny zasieg osi dla wszystkich paneli, ustawiany PRZED rysowaniem, zeby
    # kafelki pobraly sie dla wlasciwego wycinka. Bez wspolnego zasiegu kazda
    # mapa dopasowuje sie do swojego fragmentu i obszary wygladaja na rozne co
    # do wielkosci, mimo ze roznia sie wylacznie polozeniem — czyli rysunek
    # sugerowalby dokladnie to, czemu ma zaprzeczyc.
    extent_src = (data[data["block_id"].isin(candidates)]
                  if (zoom_to_candidates and candidates) else data)
    xmin, ymin, xmax, ymax = extent_src.total_bounds
    pad = 0.08 * max(xmax - xmin, ymax - ymin)
    for ax in axes:
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)

    common = dict(candidates=candidates, programme=programme,
                  programme_snap=programme_snap,
                  tiles=tiles, tiles_alpha=tiles_alpha)
    _draw_map(ax_big, data, chosen, title=_panel_title(chosen), title_size=12,
              **common)
    for ax, sel in zip(ax_small, randoms[:4]):
        _draw_map(ax, data, sel, title=_panel_title(sel), title_size=9, **common)
    for ax in ax_small[len(randoms):]:
        ax.set_visible(False)

    # Rysowanie warstw rozszerza zasieg osi, wiec przywracamy go na koniec.
    for ax in axes:
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)

    fig.suptitle(
        suptitle or "Proposed scenario to random scenarios comparison",
        x=0.01, ha="left", color=C_INK, fontsize=15, y=0.985)

    from matplotlib.lines import Line2D
    handles = [
        Patch(facecolor=C_DIRECT, edgecolor="white", label="renovated (direct)"),
        Patch(facecolor=C_SPILL, edgecolor="white", label="spillover ring"),
    ]
    if candidates:
        handles.append(
            Patch(facecolor=C_CAND, edgecolor="white", label="eligible, not selected"))
    handles.append(
        Patch(facecolor=C_BASE, edgecolor="white", label="outside candidate set"))
    if programme:
        handles.append(
            Line2D([0], [0], color="#0b0b0b", linewidth=2.2,
                   label="existing programme area"))
    # Legenda w osobnym wierszu pod tytulem. Przy wspolnej wysokosci nachodzila
    # na tytul, bo oba sa szerokie i zaczynaja sie po przeciwnych stronach.
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.945),
               frameon=False, ncol=len(handles), labelcolor=C_MUTED, fontsize=9)
    return fig, (ax_big, ax_small)
