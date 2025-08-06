import streamlit as st
import pandas as pd
import numpy as np
from sklearn.isotonic import IsotonicRegression

# Constants
K = 20
INITIAL_ELO = 1500
HOME_FIELD_ADVANTAGE = 50

def compute_elo(df):
    teams = set(df['home_team']).union(df['away_team'])
    elo = {team: INITIAL_ELO for team in teams}
    records = []
    for _, row in df.sort_values('date').iterrows():
        home, away = row['home_team'], row['away_team']
        home_elo = elo[home] + HOME_FIELD_ADVANTAGE
        away_elo = elo[away]
        expected_home = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
        actual_home = 1 if row['home_score'] > row['away_score'] else 0

        # Update Elo ratings
        elo[home] += K * (actual_home - expected_home)
        elo[away] += K * ((1 - actual_home) - (1 - expected_home))

        records.append({
            'date': row['date'],
            'home_team': home,
            'away_team': away,
            'expected': expected_home,
            'actual': actual_home
        })

    return pd.DataFrame(records), elo

def calibrate(df_preds):
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(df_preds['expected'], df_preds['actual'])
    return iso

def get_pi_model(home, away, elo, iso):
    a_elo = elo[home] + HOME_FIELD_ADVANTAGE
    b_elo = elo[away]
    raw = 1 / (1 + 10 ** ((b_elo - a_elo) / 400))
    return iso.predict([raw])[0]

def main():
    st.title("CFL π_model Generator")
    st.markdown(
        "Upload historical CFL game results to compute and calibrate an Elo model, "
        "then get π_model predictions for upcoming matchups."
    )

    # Step 1: Upload historical data
    hist_file = st.file_uploader("1. Upload cfl_games.csv", type=["csv"])
    if hist_file:
        df = pd.read_csv(hist_file, parse_dates=['date'])
        df_preds, elo = compute_elo(df)
        iso = calibrate(df_preds)
        st.success("✅ Model trained and calibrated!")

        # Step 2: Upload upcoming matchups
        st.header("2. Upcoming Matchups")
        up_file = st.file_uploader(
            "Upload upcoming_games.csv",
            type=["csv"],
            help="Columns: date, home_team, away_team",
            key="upcoming"
        )
        if up_file:
            df_up = pd.read_csv(up_file, parse_dates=['date'])
            df_up['pi_model_home'] = df_up.apply(
                lambda r: get_pi_model(r['home_team'], r['away_team'], elo, iso),
                axis=1
            )

            st.subheader("Calibrated Probabilities (π_model)")
            st.dataframe(df_up[['date', 'home_team', 'away_team', 'pi_model_home']])

            csv = df_up.to_csv(index=False).encode()
            st.download_button(
                "Download results as CSV",
                csv,
                "pi_model_results.csv",
                "text/csv"
            )

    st.sidebar.info(
        "Historical CSV needs columns: date, home_team, away_team, home_score, away_score"
    )

if __name__ == "__main__":
    main()
