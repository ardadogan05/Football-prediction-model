import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from football_prediction.config import ProjectPaths
from football_prediction.data.football_data import load_football_matches
from football_prediction.prediction import load_model, predict_match


PROJECT_ROOT = Path(__file__).resolve().parent
PATHS = ProjectPaths.from_root(PROJECT_ROOT)

LEAGUE_NAMES = {
    "Premier League": "Premier League",
    "Bundesliga": "1. Bundesliga",
    "Ligue 1": "Ligue 1",
    "Serie A": "Serie A",
    "La Liga": "La Liga",
}

PAGES = ["Predictor", "Performance", "Backtest"]

THEMES = {
    "light": {
        "shell": "#FAF8F4",
        "panel": "#FFFFFF",
        "tint": "#F2EEE7",
        "border": "#E2DCD1",
        "ink": "#191816",
        "muted": "#6B655D",
        "home": "#1E4D3B",
        "home_fg": "#FAF8F4",
        "home_hover": "#163B2D",
        "bronze": "#A47148",
        "stone": "#9E978D",
        "track": "#EAE4DA",
        "delta_bg": "#E6F2EC",
        "delta_text": "#1E5E42",
        "color_scheme": "light",
    },
    "dark": {
        "shell": "#22201D",
        "panel": "#1A1916",
        "tint": "#2A2723",
        "border": "#38342E",
        "ink": "#F2EFE9",
        "muted": "#9E978D",
        "home": "#5C9E7E",
        "home_fg": "#141916",
        "home_hover": "#6FB091",
        "bronze": "#D2A679",
        "stone": "#6D675F",
        "track": "#2F2C27",
        "delta_bg": "rgba(92, 158, 126, 0.16)",
        "delta_text": "#7FC09F",
        "color_scheme": "dark",
    },
}

st.set_page_config(
    page_title="Football Match Prediction",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def init_state():
    query_theme = st.query_params.get("theme")
    if "theme" not in st.session_state:
        st.session_state["theme"] = query_theme if query_theme in THEMES else "light"
    elif query_theme in THEMES and st.session_state.get("_last_query_theme") != query_theme:
        st.session_state["theme"] = query_theme
    st.session_state["_last_query_theme"] = query_theme

    query_page = st.query_params.get("page")
    if "page" not in st.session_state:
        st.session_state["page"] = query_page if query_page in PAGES else "Predictor"
    elif query_page in PAGES and st.session_state.get("_last_query_page") != query_page:
        st.session_state["page"] = query_page
    st.session_state["_last_query_page"] = query_page


def inject_styles(theme_name):
    t = THEMES[theme_name]
    st.markdown(
        f"""
        <style>
        :root {{
            color-scheme: {t["color_scheme"]};
            --shell: {t["shell"]};
            --panel: {t["panel"]};
            --tint: {t["tint"]};
            --border: {t["border"]};
            --ink: {t["ink"]};
            --muted: {t["muted"]};
            --home: {t["home"]};
            --home-fg: {t["home_fg"]};
            --home-hover: {t["home_hover"]};
            --bronze: {t["bronze"]};
            --stone: {t["stone"]};
            --track: {t["track"]};
            --delta-bg: {t["delta_bg"]};
            --delta-text: {t["delta_text"]};
            --serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
            --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            --mono: ui-monospace, SFMono-Regular, Menlo, monospace;
        }}

        #MainMenu,
        footer,
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stStatusWidget"] {{
            display: none !important;
        }}

        .stApp {{
            background: var(--shell);
            color: var(--ink);
            font-family: var(--sans);
            -webkit-font-smoothing: antialiased;
        }}

        .block-container {{
            max-width: 980px;
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }}

        p, span, label, h1, h2, h3,
        [data-testid="stMarkdownContainer"],
        [data-testid="stWidgetLabel"] p {{
            color: var(--ink);
        }}

        /* Top bar brand */
        .app-brand {{
            display: flex;
            align-items: baseline;
            gap: 0.7rem;
            padding-top: 0.35rem;
        }}

        .app-brand-title {{
            font-family: var(--serif);
            font-size: 1.38rem;
            font-weight: 500;
            letter-spacing: -0.015em;
            line-height: 1.1;
            color: var(--ink);
        }}

        .app-brand-sub {{
            font-size: 0.78rem;
            color: var(--muted);
            white-space: nowrap;
        }}

        .topbar-rule {{
            border: 0;
            border-top: 1px solid var(--border);
            margin: -0.35rem 0 1.45rem 0;
        }}

        /* Buttons: navigation, secondary, primary */
        .stButton > button {{
            border-radius: 7px;
            font-family: var(--sans);
            font-size: 0.84rem;
            font-weight: 500;
            transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease;
            box-shadow: none !important;
        }}

        .stButton > button:focus,
        .stButton > button:focus-visible {{
            outline: 2px solid var(--home) !important;
            outline-offset: 2px !important;
            box-shadow: none !important;
        }}

        /* Primary action button (Predict) */
        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {{
            background: var(--home) !important;
            color: var(--home-fg) !important;
            border: 1px solid var(--home) !important;
            min-height: 2.55rem;
            width: 100%;
        }}

        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {{
            background: var(--home-hover) !important;
            border-color: var(--home-hover) !important;
            color: var(--home-fg) !important;
        }}

        .stButton > button[kind="primary"] p,
        .stButton > button[data-testid="stBaseButton-primary"] p {{
            color: var(--home-fg) !important;
        }}

        /* Secondary buttons (theme toggle) */
        .stButton > button[kind="secondary"],
        .stButton > button[data-testid="stBaseButton-secondary"] {{
            background: var(--panel) !important;
            color: var(--ink) !important;
            border: 1px solid var(--border) !important;
            min-height: 2.15rem;
            padding: 0 0.75rem;
        }}

        .stButton > button[kind="secondary"]:hover,
        .stButton > button[data-testid="stBaseButton-secondary"]:hover {{
            background: var(--tint) !important;
            border-color: var(--stone) !important;
            color: var(--ink) !important;
        }}

        .stButton > button[kind="secondary"] p,
        .stButton > button[data-testid="stBaseButton-secondary"] p {{
            color: var(--ink) !important;
        }}

        /* Top navigation tabs targeted via Streamlit container keys */
        [class*="st-key-nav_"] {{
            display: flex;
            justify-content: center;
        }}

        [class*="st-key-nav_"] .stButton {{
            width: auto !important;
        }}

        [class*="st-key-nav_"] .stButton > button {{
            border-radius: 0 !important;
            border: 0 !important;
            border-bottom: 2px solid transparent !important;
            background: transparent !important;
            padding: 0.35rem 0.25rem !important;
            min-height: 2.05rem !important;
            color: var(--muted) !important;
            width: auto !important;
            min-width: 0 !important;
        }}

        [class*="st-key-nav_"] .stButton > button p {{
            color: var(--muted) !important;
            font-size: 0.86rem !important;
            font-weight: 500 !important;
            white-space: nowrap !important;
        }}

        [class*="st-key-nav_"] .stButton > button:hover {{
            background: transparent !important;
            border-color: transparent !important;
            color: var(--ink) !important;
        }}

        [class*="st-key-nav_"] .stButton > button:hover p {{
            color: var(--ink) !important;
        }}

        [class*="st-key-nav_active_"] .stButton > button {{
            border-bottom: 2px solid var(--home) !important;
            color: var(--ink) !important;
        }}

        [class*="st-key-nav_active_"] .stButton > button p {{
            color: var(--ink) !important;
            font-weight: 600 !important;
        }}

        .st-key-theme_toggle_wrap .stButton > button {{
            min-height: 2rem !important;
            padding: 0 0.7rem !important;
            font-size: 0.82rem !important;
        }}

        /* Selector bar */
        .st-key-selector_bar {{
            background: var(--tint);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.85rem 1rem 0.9rem 1rem;
            margin-bottom: 1.4rem;
        }}

        /* Selectboxes */
        [data-testid="stSelectbox"] label p {{
            font-size: 0.78rem !important;
            color: var(--muted) !important;
            font-weight: 500 !important;
        }}

        [data-testid="stSelectbox"] > div > div {{
            background: var(--panel) !important;
            border: 1px solid var(--border) !important;
            border-radius: 7px !important;
            color: var(--ink) !important;
            min-height: 2.55rem !important;
        }}

        [data-testid="stSelectbox"] > div > div:focus-within {{
            border-color: var(--home) !important;
            box-shadow: 0 0 0 1px var(--home) !important;
        }}

        [data-testid="stSelectbox"] span,
        [data-testid="stSelectbox"] input {{
            color: var(--ink) !important;
            font-size: 0.88rem !important;
        }}

        [data-testid="stSelectbox"] svg {{
            fill: var(--muted) !important;
        }}

        div[data-baseweb="popover"],
        div[data-baseweb="popover"] ul {{
            background: var(--panel) !important;
            border-color: var(--border) !important;
        }}

        div[data-baseweb="popover"] li {{
            color: var(--ink) !important;
            background: var(--panel) !important;
        }}

        div[data-baseweb="popover"] li:hover {{
            background: var(--tint) !important;
        }}

        /* Toggle */
        [data-testid="stToggle"] label p {{
            color: var(--muted) !important;
            font-size: 0.82rem !important;
        }}

        /* Scoreboard */
        .scoreboard {{
            display: flex;
            align-items: center;
            justify-content: center;
            gap: clamp(1.5rem, 6vw, 4.2rem);
            padding: 2rem 1rem 1.85rem 1rem;
        }}

        .team-side {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            min-width: 170px;
        }}

        .team-side.home {{
            justify-content: flex-end;
        }}

        .team-side.away {{
            justify-content: flex-start;
        }}

        .crest-img {{
            width: 38px;
            height: 38px;
            object-fit: contain;
            flex: none;
        }}

        .crest-fallback {{
            width: 36px;
            height: 36px;
            border-radius: 50%;
            background: var(--tint);
            border: 1px solid var(--border);
            display: grid;
            place-items: center;
            font-family: var(--serif);
            font-size: 0.9rem;
            color: var(--muted);
            flex: none;
        }}

        .team-label {{
            font-size: 1rem;
            font-weight: 500;
            color: var(--ink);
            letter-spacing: -0.01em;
        }}

        .score-center {{
            text-align: center;
            min-width: 150px;
        }}

        .score-main {{
            font-family: var(--serif);
            font-size: clamp(2.4rem, 5vw, 3.2rem);
            font-weight: 500;
            line-height: 1;
            letter-spacing: -0.02em;
            color: var(--ink);
            font-variant-numeric: tabular-nums;
        }}

        .score-xg {{
            margin-top: 0.6rem;
            font-family: var(--mono);
            font-size: 0.82rem;
            color: var(--muted);
            font-variant-numeric: tabular-nums;
        }}

        .score-xg strong {{
            color: var(--bronze);
            font-weight: 500;
        }}

        /* Stacked 1X2 bar */
        .prob-section {{
            margin-top: 0.6rem;
            padding: 0 0.2rem;
        }}

        .stacked-bar {{
            display: flex;
            width: 100%;
            height: 11px;
            border-radius: 999px;
            overflow: hidden;
            gap: 2px;
            background: var(--shell);
        }}

        .stacked-seg {{
            height: 100%;
        }}

        .stacked-seg.home {{
            background: var(--home);
            border-radius: 999px 0 0 999px;
        }}

        .stacked-seg.draw {{
            background: var(--bronze);
        }}

        .stacked-seg.away {{
            background: var(--stone);
            border-radius: 0 999px 999px 0;
        }}

        .prob-row {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1.5rem;
            border-top: 1px solid var(--border);
            margin-top: 1rem;
            padding-top: 0.9rem;
        }}

        .prob-label {{
            display: flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.82rem;
            color: var(--muted);
        }}

        .legend-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            flex: none;
        }}

        .legend-dot.home {{ background: var(--home); }}
        .legend-dot.draw {{ background: var(--bronze); }}
        .legend-dot.away {{ background: var(--stone); }}

        .prob-values {{
            display: flex;
            align-items: baseline;
            gap: 0.65rem;
            margin-top: 0.3rem;
            font-family: var(--mono);
            font-variant-numeric: tabular-nums;
        }}

        .prob-pct {{
            font-size: 1.38rem;
            font-weight: 500;
            color: var(--ink);
        }}

        .prob-odds {{
            font-size: 0.8rem;
            color: var(--muted);
        }}

        .footnote {{
            margin-top: 1.55rem;
            padding-top: 0.25rem;
            font-size: 0.78rem;
            color: var(--muted);
            line-height: 1.5;
        }}

        /* Performance page */
        .page-head {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 1rem;
        }}

        .page-title {{
            font-family: var(--serif);
            font-size: 1.55rem;
            font-weight: 500;
            letter-spacing: -0.015em;
            color: var(--ink);
        }}

        .page-meta {{
            font-family: var(--mono);
            font-size: 0.8rem;
            color: var(--muted);
            font-variant-numeric: tabular-nums;
        }}

        .kpi-strip {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            border-top: 1px solid var(--border);
            border-bottom: 1px solid var(--border);
            padding: 1rem 0;
            margin-bottom: 1.6rem;
        }}

        .kpi-cell {{
            padding: 0 1.15rem;
            border-right: 1px solid var(--border);
        }}

        .kpi-cell:first-child {{
            padding-left: 0;
        }}

        .kpi-cell:last-child {{
            border-right: 0;
            padding-right: 0;
        }}

        .kpi-label {{
            font-size: 0.8rem;
            color: var(--muted);
        }}

        .kpi-value {{
            font-family: var(--mono);
            font-size: 1.45rem;
            font-weight: 500;
            color: var(--ink);
            margin-top: 0.25rem;
            font-variant-numeric: tabular-nums;
        }}

        .kpi-delta {{
            display: inline-block;
            margin-top: 0.4rem;
            padding: 0.14rem 0.48rem;
            border-radius: 5px;
            background: var(--delta-bg);
            color: var(--delta-text);
            font-family: var(--mono);
            font-size: 0.76rem;
            font-variant-numeric: tabular-nums;
        }}

        .perf-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.86rem;
            font-variant-numeric: tabular-nums;
            border: 0 !important;
            margin: 0 !important;
        }}

        .perf-table th {{
            text-align: left;
            font-weight: 500;
            color: var(--muted);
            font-size: 0.78rem;
            padding: 0 0 0.55rem 0;
            border: 0 !important;
            border-bottom: 1px solid var(--border) !important;
            background: transparent !important;
        }}

        .perf-table th.num,
        .perf-table td.num {{
            text-align: right;
            font-family: var(--mono);
        }}

        .perf-table td {{
            padding: 0.58rem 0;
            border: 0 !important;
            border-bottom: 1px solid var(--border) !important;
            color: var(--ink);
            background: transparent !important;
        }}

        .perf-table td.muted {{
            color: var(--muted);
        }}

        .perf-table tr:last-child td {{
            border-bottom: 0 !important;
        }}

        .league-chart-title {{
            font-size: 0.78rem;
            font-weight: 500;
            color: var(--muted);
            padding-bottom: 0.55rem;
            border-bottom: 1px solid var(--border);
            margin-bottom: 0.7rem;
        }}

        .league-row {{
            display: grid;
            grid-template-columns: 122px 1fr 54px;
            align-items: center;
            gap: 0.75rem;
            padding: 0.42rem 0;
            font-size: 0.86rem;
        }}

        .league-name {{
            color: var(--ink);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}

        .league-track {{
            height: 7px;
            border-radius: 999px;
            background: var(--track);
            overflow: hidden;
        }}

        .league-fill {{
            height: 100%;
            border-radius: 999px;
            background: var(--home);
        }}

        .league-val {{
            text-align: right;
            font-family: var(--mono);
            font-size: 0.82rem;
            color: var(--ink);
            font-variant-numeric: tabular-nums;
        }}

        /* Backtest summary strip */
        .summary-strip {{
            display: flex;
            align-items: baseline;
            gap: 2.2rem;
            border-top: 1px solid var(--border);
            border-bottom: 1px solid var(--border);
            padding: 0.75rem 0;
            margin: 0.65rem 0 1rem 0;
            font-size: 0.84rem;
        }}

        .summary-strip span {{
            color: var(--muted);
        }}

        .summary-strip strong {{
            font-family: var(--mono);
            font-weight: 500;
            color: var(--ink);
            margin-left: 0.45rem;
            font-variant-numeric: tabular-nums;
        }}

        [data-testid="stDataFrame"] {{
            border: 1px solid var(--border);
            border-radius: 8px;
            overflow: hidden;
        }}

        @media (max-width: 720px) {{
            .scoreboard {{
                flex-direction: column;
                gap: 1rem;
            }}
            .team-side,
            .team-side.home,
            .team-side.away {{
                justify-content: center;
                min-width: 0;
            }}
            .prob-row {{
                grid-template-columns: 1fr;
                gap: 0.85rem;
            }}
            .kpi-strip {{
                grid-template-columns: 1fr 1fr;
                row-gap: 1rem;
            }}
            .kpi-cell:nth-child(2) {{
                border-right: 0;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_matches():
    return load_football_matches(PATHS.football_data_matches_file)


@st.cache_resource
def load_saved_model():
    return load_model(PATHS.model_file)


@st.cache_data
def load_metrics():
    return json.loads(PATHS.metrics_file.read_text(encoding="utf-8"))


@st.cache_data
def load_predictions():
    predictions = pd.read_csv(PATHS.backtest_predictions_file)
    predictions["match_date"] = pd.to_datetime(predictions["match_date"])
    return predictions


@st.cache_data
def load_team_crests():
    team_crests = {}
    raw_directory = PATHS.football_data_raw_directory

    for path in raw_directory.glob("*/*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for match in payload.get("matches", []):
            for side in ["homeTeam", "awayTeam"]:
                team = match.get(side, {})
                if team.get("name") and team.get("crest"):
                    team_crests[team["name"]] = team["crest"]

    return team_crests


def implied_odds(probability):
    return 1 / probability


def crest_html(url, team_name):
    safe_name = html.escape(team_name)
    if url:
        safe_url = html.escape(url, quote=True)
        return f'<img class="crest-img" src="{safe_url}" alt="{safe_name} crest" />'
    initial = html.escape(team_name[:1].upper() if team_name else "?")
    return f'<div class="crest-fallback" aria-hidden="true">{initial}</div>'


def render_topbar():
    current_page = st.session_state["page"]
    current_theme = st.session_state["theme"]

    brand_col, nav_col, theme_col = st.columns([2.55, 1.95, 0.55], vertical_alignment="center")
    with brand_col:
        st.markdown(
            """
            <div class="app-brand">
                <span class="app-brand-title">Football Match Prediction</span>
                <span class="app-brand-sub">Poisson · Top 5</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with nav_col:
        tab_cols = st.columns(len(PAGES))
        for col, page_name in zip(tab_cols, PAGES):
            is_active = page_name == current_page
            key_prefix = "nav_active_" if is_active else "nav_"
            with col:
                with st.container(key=f"{key_prefix}{page_name}"):
                    if st.button(page_name, key=f"btn_{page_name}"):
                        st.session_state["page"] = page_name
                        st.query_params["page"] = page_name
                        st.rerun()
    with theme_col:
        toggle_label = "Light" if current_theme == "dark" else "Dark"
        with st.container(key="theme_toggle_wrap"):
            if st.button(toggle_label, key="theme_toggle_btn", use_container_width=True):
                next_theme = "light" if current_theme == "dark" else "dark"
                st.session_state["theme"] = next_theme
                st.query_params["theme"] = next_theme
                st.rerun()

    st.markdown('<hr class="topbar-rule" />', unsafe_allow_html=True)


def prediction_page(matches, model, team_crests):
    with st.container(key="selector_bar"):
        comp_col, home_col, away_col, btn_col = st.columns(
            [1.1, 1.05, 1.05, 0.62],
            vertical_alignment="bottom",
        )
        with comp_col:
            display_league = st.selectbox("Competition", list(LEAGUE_NAMES))
            competition = LEAGUE_NAMES[display_league]

        latest_season = matches.loc[
            matches["competition_name"] == competition, "season_name"
        ].iloc[-1]
        current_matches = matches.loc[
            (matches["competition_name"] == competition)
            & (matches["season_name"] == latest_season)
        ]
        teams = sorted(
            set(current_matches["home_team_name"])
            | set(current_matches["away_team_name"])
        )

        default_home = 0
        default_away = 1 if len(teams) > 1 else 0
        if competition == "Premier League":
            if "Arsenal FC" in teams:
                default_home = teams.index("Arsenal FC")
            if "Chelsea FC" in teams:
                default_away = teams.index("Chelsea FC")

        with home_col:
            home_team = st.selectbox("Home", teams, index=default_home)
        with away_col:
            away_options = [team for team in teams if team != home_team]
            away_index = 0
            if default_away < len(teams) and teams[default_away] in away_options:
                away_index = away_options.index(teams[default_away])
            away_team = st.selectbox("Away", away_options, index=away_index)
        with btn_col:
            st.button("Predict", type="primary", use_container_width=True)

    try:
        result = predict_match(
            home_team,
            away_team,
            competition,
            matches,
            model,
        )
    except ValueError as error:
        st.error(str(error))
        return

    home_goals = result["lambda_home"]
    away_goals = result["lambda_away"]
    score = result["most_likely_score"]
    p_home = result["home_probability"] * 100
    p_draw = result["draw_probability"] * 100
    p_away = result["away_probability"] * 100

    safe_home = html.escape(home_team)
    safe_away = html.escape(away_team)
    home_crest = crest_html(team_crests.get(home_team), home_team)
    away_crest = crest_html(team_crests.get(away_team), away_team)

    st.markdown(
        f"""
        <div class="scoreboard">
            <div class="team-side home">
                <span class="team-label">{safe_home}</span>
                {home_crest}
            </div>
            <div class="score-center">
                <div class="score-main">{score[0]} &ndash; {score[1]}</div>
                <div class="score-xg">xG <strong>{home_goals:.2f} &ndash; {away_goals:.2f}</strong></div>
            </div>
            <div class="team-side away">
                {away_crest}
                <span class="team-label">{safe_away}</span>
            </div>
        </div>

        <div class="prob-section">
            <div class="stacked-bar" role="img" aria-label="1X2 probability distribution">
                <div class="stacked-seg home" style="width: {p_home:.2f}%"></div>
                <div class="stacked-seg draw" style="width: {p_draw:.2f}%"></div>
                <div class="stacked-seg away" style="width: {p_away:.2f}%"></div>
            </div>
            <div class="prob-row">
                <div>
                    <div class="prob-label"><span class="legend-dot home"></span>Home win</div>
                    <div class="prob-values">
                        <span class="prob-pct">{p_home:.1f}%</span>
                        <span class="prob-odds">Odds {implied_odds(result["home_probability"]):.2f}</span>
                    </div>
                </div>
                <div>
                    <div class="prob-label"><span class="legend-dot draw"></span>Draw</div>
                    <div class="prob-values">
                        <span class="prob-pct">{p_draw:.1f}%</span>
                        <span class="prob-odds">Odds {implied_odds(result["draw_probability"]):.2f}</span>
                    </div>
                </div>
                <div>
                    <div class="prob-label"><span class="legend-dot away"></span>Away win</div>
                    <div class="prob-values">
                        <span class="prob-pct">{p_away:.1f}%</span>
                        <span class="prob-odds">Odds {implied_odds(result["away_probability"]):.2f}</span>
                    </div>
                </div>
            </div>
        </div>

        <p class="footnote">
            Most likely exact score is the mode; 1X2 sums all scorelines per outcome. Model-implied odds are 1 / probability, not bookmaker odds.
        </p>
        """,
        unsafe_allow_html=True,
    )


def performance_page(metrics, predictions):
    model_metrics = metrics["fitted_model"]
    baseline_metrics = metrics["competition_average_baseline"]

    acc_gain = (model_metrics["accuracy"] - baseline_metrics["accuracy"]) * 100
    logloss_gain = baseline_metrics["multiclass_log_loss"] - model_metrics["multiclass_log_loss"]
    brier_gain = baseline_metrics["multiclass_brier_score"] - model_metrics["multiclass_brier_score"]
    mae_gain = baseline_metrics["combined_goal_mae"] - model_metrics["combined_goal_mae"]

    st.markdown(
        f"""
        <div class="page-head">
            <div class="page-title">2025/26 test season</div>
            <div class="page-meta">{model_metrics["matches"]:,} matches</div>
        </div>

        <div class="kpi-strip">
            <div class="kpi-cell">
                <div class="kpi-label">1X2 accuracy</div>
                <div class="kpi-value">{model_metrics["accuracy"] * 100:.2f}%</div>
                <span class="kpi-delta">+{acc_gain:.2f} pp</span>
            </div>
            <div class="kpi-cell">
                <div class="kpi-label">Log loss</div>
                <div class="kpi-value">{model_metrics["multiclass_log_loss"]:.3f}</div>
                <span class="kpi-delta">&minus;{logloss_gain:.3f}</span>
            </div>
            <div class="kpi-cell">
                <div class="kpi-label">Brier score</div>
                <div class="kpi-value">{model_metrics["multiclass_brier_score"]:.3f}</div>
                <span class="kpi-delta">&minus;{brier_gain:.3f}</span>
            </div>
            <div class="kpi-cell">
                <div class="kpi-label">Goal MAE</div>
                <div class="kpi-value">{model_metrics["combined_goal_mae"]:.3f}</div>
                <span class="kpi-delta">&minus;{mae_gain:.3f}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    table_col, chart_col = st.columns([1.0, 1.0], gap="large")
    with table_col:
        rows = [
            ("Accuracy", f'{model_metrics["accuracy"] * 100:.2f}%', f'{baseline_metrics["accuracy"] * 100:.2f}%'),
            ("Log loss", f'{model_metrics["multiclass_log_loss"]:.4f}', f'{baseline_metrics["multiclass_log_loss"]:.4f}'),
            ("Brier score", f'{model_metrics["multiclass_brier_score"]:.4f}', f'{baseline_metrics["multiclass_brier_score"]:.4f}'),
            ("Home-goal MAE", f'{model_metrics["home_goal_mae"]:.4f}', f'{baseline_metrics["home_goal_mae"]:.4f}'),
            ("Away-goal MAE", f'{model_metrics["away_goal_mae"]:.4f}', f'{baseline_metrics["away_goal_mae"]:.4f}'),
            ("Combined MAE", f'{model_metrics["combined_goal_mae"]:.4f}', f'{baseline_metrics["combined_goal_mae"]:.4f}'),
        ]
        body_html = "".join(
            f'<tr><td>{label}</td><td class="num">{fitted}</td><td class="num muted">{base}</td></tr>'
            for label, fitted, base in rows
        )
        st.markdown(
            f"""
            <table class="perf-table">
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th class="num">Fitted</th>
                        <th class="num">Baseline</th>
                    </tr>
                </thead>
                <tbody>{body_html}</tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )

    with chart_col:
        model_rows = predictions.loc[predictions["model_name"] == "fitted_model"].copy()
        model_rows["correct"] = (
            model_rows["predicted_result"] == model_rows["actual_result"]
        )
        league_accuracy = (
            model_rows.groupby("competition_name")["correct"]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
        )
        bars_html = []
        for league, pct in league_accuracy.items():
            # Scale relative to 60% max so differences remain visually clear while honest to scale
            width_pct = max(4.0, min(100.0, (pct / 60.0) * 100.0))
            safe_league = html.escape(str(league).replace("1. Bundesliga", "Bundesliga"))
            bars_html.append(
                f'<div class="league-row">'
                f'<span class="league-name">{safe_league}</span>'
                f'<div class="league-track"><div class="league-fill" style="width: {width_pct:.1f}%"></div></div>'
                f'<span class="league-val">{pct:.1f}%</span>'
                f'</div>'
            )
        st.markdown(
            f'<div class="league-chart-title">Accuracy by competition</div>{"".join(bars_html)}',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<p class="footnote">Evaluated once on the held-out 2025/26 season against a causal competition-average baseline. Lower log loss, Brier score, and MAE are better.</p>',
        unsafe_allow_html=True,
    )


def explorer_page(predictions):
    st.markdown(
        '<div class="page-head"><div class="page-title">Backtest explorer</div></div>',
        unsafe_allow_html=True,
    )

    f_comp, f_model, f_res, f_prob = st.columns([1.2, 1.1, 0.9, 0.9], vertical_alignment="bottom")
    with f_comp:
        competition_options = ["All competitions"] + sorted(
            predictions["competition_name"].unique().tolist()
        )
        competition = st.selectbox("Competition", competition_options)
    with f_model:
        model_label = st.selectbox(
            "Model",
            ["Fitted model", "Competition average"],
        )
    with f_res:
        result_filter = st.selectbox(
            "Actual result",
            ["All results", "Home", "Draw", "Away"],
        )
    with f_prob:
        show_probabilities = st.toggle("Show probabilities", value=False)

    model_name = (
        "fitted_model" if model_label == "Fitted model" else "competition_average"
    )
    filtered = predictions.loc[predictions["model_name"] == model_name].copy()
    if competition != "All competitions":
        filtered = filtered.loc[filtered["competition_name"] == competition]
    if result_filter != "All results":
        filtered = filtered.loc[filtered["actual_result"] == result_filter.lower()]

    filtered["correct"] = filtered["predicted_result"] == filtered["actual_result"]
    accuracy_text = f"{filtered['correct'].mean() * 100:.2f}%" if len(filtered) else "—"
    st.markdown(
        f"""
        <div class="summary-strip">
            <div><span>Matches</span><strong>{len(filtered):,}</strong></div>
            <div><span>Accuracy</span><strong>{accuracy_text}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    filtered["fixture"] = (
        filtered["home_team_name"] + " vs " + filtered["away_team_name"]
    )
    display_columns = [
        "match_date",
        "competition_name",
        "fixture",
        "most_likely_score",
        "predicted_result",
        "actual_result",
        "correct",
    ]
    if show_probabilities:
        display_columns[4:4] = [
            "home_probability",
            "draw_probability",
            "away_probability",
        ]
    table = filtered[display_columns].sort_values("match_date", ascending=False)
    if show_probabilities:
        for column in ["home_probability", "draw_probability", "away_probability"]:
            table[column] = table[column].map(lambda value: f"{value:.1%}")
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "match_date": st.column_config.DateColumn("Date"),
            "competition_name": "Competition",
            "fixture": "Fixture",
            "most_likely_score": "Exact score",
            "home_probability": "Home %",
            "draw_probability": "Draw %",
            "away_probability": "Away %",
            "predicted_result": "1X2 pick",
            "actual_result": "Actual",
            "correct": "Correct",
        },
    )
    st.markdown(
        '<p class="footnote">The most likely exact score can be a draw while the 1X2 pick is home, because home probability sums all home-winning scorelines.</p>',
        unsafe_allow_html=True,
    )


def required_files_exist():
    required = [
        PATHS.football_data_matches_file,
        PATHS.model_file,
        PATHS.metrics_file,
        PATHS.backtest_predictions_file,
    ]
    return all(path.is_file() for path in required)


def main():
    init_state()
    inject_styles(st.session_state["theme"])
    render_topbar()

    if not required_files_exist():
        st.error(
            "Missing processed match data, saved model, or backtest reports. "
            "Run tune-model and backtest first."
        )
        st.stop()

    matches = load_matches()
    model = load_saved_model()
    metrics = load_metrics()
    predictions = load_predictions()
    team_crests = load_team_crests()

    page = st.session_state["page"]
    if page == "Predictor":
        prediction_page(matches, model, team_crests)
    elif page == "Performance":
        performance_page(metrics, predictions)
    else:
        explorer_page(predictions)


if __name__ == "__main__":
    main()
