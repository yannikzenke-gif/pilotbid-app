"""
PilotBid Pro - Streamlit Application
An intelligent flight bidding assistant for airline pilots
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import google.generativeai as genai
import os
from typing import List, Dict, Any
import json

# Page configuration
st.set_page_config(
    page_title="PilotBid Pro",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #0284c7;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #64748b;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8fafc;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e2e8f0;
    }
    .pairing-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 0.75rem;
        border: 1px solid #e2e8f0;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1);
    }
    .score-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 0.5rem;
        font-weight: bold;
        font-size: 0.875rem;
    }
    .score-high {
        background-color: #d1fae5;
        color: #065f46;
    }
    .score-medium {
        background-color: #dbeafe;
        color: #1e40af;
    }
    .score-low {
        background-color: #fee2e2;
        color: #991b1b;
    }
    .preference-chip {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        margin: 0.25rem;
        font-weight: 500;
    }
    .chip-positive {
        background-color: #d1fae5;
        color: #065f46;
        border: 1px solid #6ee7b7;
    }
    .chip-negative {
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
    }
    .chip-strategy {
        background-color: #d1fae5;
        color: #047857;
        border: 1px solid #6ee7b7;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'pairings' not in st.session_state:
    st.session_state.pairings = None
if 'preferences' not in st.session_state:
    st.session_state.preferences = []
if 'ai_response' not in st.session_state:
    st.session_state.ai_response = ""

# Scoring weights
SCORE_WEIGHTS = {
    'STRATEGY_MONEY': 2,
    'ROUTE': 30,
    'TIME_WINDOW': 20,
    'MAX_DURATION': 15,
    'MAX_LEGS': 15,
    'AVOID_RED_EYE': -50,
    'AVOID_AIRPORT': -100,
    'DAY_OF_WEEK_OFF': -40,
    'SPECIFIC_DATE_OFF': -500,
}

def parse_csv(uploaded_file):
    """Parse the CSV file and return a DataFrame"""
    try:
        df = pd.read_csv(uploaded_file)
        
        # Parse dates
        df['Departure'] = pd.to_datetime(df['Departure'], format='%b %d,%Y %H:%M')
        df['Arrival'] = pd.to_datetime(df['Arrival'], format='%b %d,%Y %H:%M')
        
        # Parse block hours to decimal
        def parse_block_hours(time_str):
            if pd.isna(time_str):
                return 0
            parts = str(time_str).split(':')
            return float(parts[0]) + float(parts[1]) / 60
        
        df['BlockHoursDecimal'] = df['Block hours'].apply(parse_block_hours)
        
        # Extract layovers
        df['Layovers'] = df['Pairing details'].apply(
            lambda x: list(set([s.strip() for s in str(x).split('-') if s.strip()]))
        )
        
        return df
    except Exception as e:
        st.error(f"Error parsing CSV: {str(e)}")
        return None

def rank_pairings(df, preferences):
    """Rank pairings based on preferences"""
    df = df.copy()
    df['Score'] = 0
    df['Matches'] = [[] for _ in range(len(df))]
    
    for idx, row in df.iterrows():
        score = 0
        matches = []
        
        # Calculate flight days
        flight_days = pd.date_range(start=row['Departure'], end=row['Arrival'], freq='D')
        
        for pref in preferences:
            pref_type = pref['type']
            pref_value = pref['value']
            
            if pref_type == 'STRATEGY_MONEY':
                money_points = round(row['BlockHoursDecimal'] * SCORE_WEIGHTS['STRATEGY_MONEY'])
                score += money_points
                if row['BlockHoursDecimal'] > 15:
                    matches.append('High Earnings ($$$)')
            
            elif pref_type == 'SPECIFIC_DATE_OFF':
                date_to_avoid = pd.to_datetime(pref_value)
                has_conflict = any(date_to_avoid.date() == day.date() for day in flight_days)
                if has_conflict:
                    score += SCORE_WEIGHTS['SPECIFIC_DATE_OFF']
                    matches.append(f"Conflicts with {date_to_avoid.strftime('%b %d')} (Violated)")
            
            elif pref_type == 'DAY_OF_WEEK_OFF':
                day_to_avoid = int(pref_value)
                weekday_conflict = any(day.weekday() == (day_to_avoid - 1) % 7 for day in flight_days)
                if weekday_conflict:
                    score += SCORE_WEIGHTS['DAY_OF_WEEK_OFF']
                    matches.append('Works on requested Day Off (Violated)')
                else:
                    score += 10
                    matches.append('Keeps preferred weekday free')
            
            elif pref_type == 'AVOID_RED_EYE':
                arr_hour = row['Arrival'].hour
                if 0 <= arr_hour <= 7:
                    score += SCORE_WEIGHTS['AVOID_RED_EYE']
                    matches.append(f'Red Eye Arrival ({arr_hour}:00)')
            
            elif pref_type == 'MAX_LEGS_PER_DAY':
                total_legs = len(row['Layovers']) + 1
                legs_per_day = total_legs / row['Duration']
                max_legs = int(pref_value)
                if legs_per_day <= max_legs:
                    score += SCORE_WEIGHTS['MAX_LEGS']
                    matches.append(f'Low workload (~{round(legs_per_day)} legs/day)')
            
            elif pref_type == 'ROUTE':
                if pref_value.upper() in str(row['Pairing details']).upper():
                    score += SCORE_WEIGHTS['ROUTE']
                    matches.append(f'Route includes {pref_value}')
            
            elif pref_type == 'TIME_WINDOW':
                start_hour, end_hour = map(int, pref_value.split('-'))
                dep_hour = row['Departure'].hour
                if start_hour <= dep_hour <= end_hour:
                    score += SCORE_WEIGHTS['TIME_WINDOW']
                    matches.append(f'Departure between {start_hour}:00-{end_hour}:00')
            
            elif pref_type == 'MAX_DURATION':
                max_days = int(pref_value)
                if row['Duration'] <= max_days:
                    score += SCORE_WEIGHTS['MAX_DURATION']
                    matches.append(f'Duration under {max_days} days')
            
            elif pref_type == 'AVOID_AIRPORT':
                if pref_value.upper() in str(row['Pairing details']).upper():
                    score += SCORE_WEIGHTS['AVOID_AIRPORT']
                    matches.append(f'Avoids {pref_value} (Violated)')
        
        df.at[idx, 'Score'] = score
        df.at[idx, 'Matches'] = list(set(matches))
    
    return df.sort_values('Score', ascending=False)

def get_ai_response(pairings_df, query, api_key):
    """Get AI response using Gemini"""
    try:
        genai.configure(api_key=api_key)
        
        # Prepare context
        context_pairings = pairings_df.head(30)[['Pairing', 'AC', 'Departure', 'Arrival', 'Duration', 'Pairing details']].to_dict('records')
        
        prompt = f"""
        You are an intelligent assistant for an airline pilot using a bidding app called "PilotBid Pro".
        
        The pilot has filtered their monthly schedule and is asking a question about the remaining available flights.
        
        Here is a sample of the filtered pairings:
        {json.dumps(context_pairings, default=str, indent=2)}

        User Question: "{query}"

        Please provide a helpful, professional, and concise answer. 
        If suggesting specific pairings, refer to them by their Pairing ID.
        Highlight specific pros/cons like "good for maximizing block hours" or "easy turn-around".
        If the list seems empty or irrelevant to the query, advise them to adjust filters.
        """
        
        model = genai.GenerativeModel('gemini-2.0-flash-exp')
        response = model.generate_content(prompt)
        
        return response.text
    except Exception as e:
        return f"Error: {str(e)}"

# Main App
def main():
    # Header
    st.markdown('<div class="main-header">✈️ PilotBid Pro</div>', unsafe_allow_html=True)
    
    if st.session_state.pairings is None:
        st.markdown('<div class="sub-header">The intelligent way to bid. Upload your monthly pairing CSV to get started.</div>', unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader("Upload Pairing CSV", type=['csv'], help="Upload your monthly schedule CSV file")
        
        if uploaded_file is not None:
            with st.spinner('Parsing schedule...'):
                df = parse_csv(uploaded_file)
                if df is not None:
                    st.session_state.pairings = df
                    st.rerun()
    else:
        df = st.session_state.pairings
        
        # Sidebar Filters
        with st.sidebar:
            st.header("🔍 Search & Filter")
            
            search_query = st.text_input("Search destination", placeholder="e.g., MIA, JFK")
            
            st.subheader("⏱️ Duration (Days)")
            max_duration = st.slider("Maximum Duration", 1, 10, 10)
            
            st.subheader("✈️ Aircraft")
            unique_aircraft = sorted(df['AC'].unique())
            selected_aircraft = st.multiselect("Select Aircraft Types", unique_aircraft, default=unique_aircraft)
            
            st.subheader("📅 Dates")
            start_date = st.date_input("Start Date", value=None)
            end_date = st.date_input("End Date", value=None)
            
            if st.button("Reset Filters", use_container_width=True):
                st.rerun()
            
            if st.button("🔄 Reset App", use_container_width=True):
                st.session_state.pairings = None
                st.session_state.preferences = []
                st.session_state.ai_response = ""
                st.rerun()
        
        # Apply filters
        filtered_df = df.copy()
        
        if search_query:
            filtered_df = filtered_df[
                filtered_df['Pairing details'].str.contains(search_query, case=False, na=False) |
                filtered_df['Pairing'].astype(str).str.contains(search_query, case=False, na=False)
            ]
        
        filtered_df = filtered_df[filtered_df['Duration'] <= max_duration]
        filtered_df = filtered_df[filtered_df['AC'].isin(selected_aircraft)]
        
        if start_date:
            filtered_df = filtered_df[filtered_df['Departure'].dt.date >= start_date]
        if end_date:
            filtered_df = filtered_df[filtered_df['Departure'].dt.date <= end_date]
        
        # Apply ranking
        scored_df = rank_pairings(filtered_df, st.session_state.preferences)
        
        # Header stats
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Pairings", len(df))
        with col2:
            st.metric("Filtered Pairings", len(scored_df))
        with col3:
            st.metric("Active Preferences", len(st.session_state.preferences))
        
        # Tabs
        tab1, tab2, tab3 = st.tabs(["📋 Pairings", "📊 Statistics", "🤖 Ask AI"])
        
        with tab1:
            # Preference Manager
            st.subheader("⭐ Priorities & Preferences")
            
            col1, col2, col3 = st.columns([2, 2, 1])
            
            with col1:
                pref_type = st.selectbox(
                    "I want to...",
                    [
                        "SPECIFIC_DATE_OFF",
                        "DAY_OF_WEEK_OFF",
                        "MAX_DURATION",
                        "AVOID_RED_EYE",
                        "MAX_LEGS_PER_DAY",
                        "STRATEGY_MONEY",
                        "ROUTE",
                        "TIME_WINDOW",
                        "AVOID_AIRPORT"
                    ],
                    format_func=lambda x: {
                        "SPECIFIC_DATE_OFF": "Block Specific Date Off",
                        "DAY_OF_WEEK_OFF": "Block Day of Week",
                        "MAX_DURATION": "Limit Trip Duration",
                        "AVOID_RED_EYE": "Avoid Red-Eye Arrivals",
                        "MAX_LEGS_PER_DAY": "Limit Flights per Day",
                        "STRATEGY_MONEY": "Maximize Earnings",
                        "ROUTE": "Prefer Airport/Route",
                        "TIME_WINDOW": "Prefer Departure Time",
                        "AVOID_AIRPORT": "Avoid Airport"
                    }[x]
                )
            
            with col2:
                pref_value = None
                if pref_type == "SPECIFIC_DATE_OFF":
                    pref_value = st.date_input("Date", key="date_input")
                    pref_value = pref_value.strftime('%Y-%m-%d')
                elif pref_type == "DAY_OF_WEEK_OFF":
                    pref_value = st.selectbox("Day", ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"])
                    pref_value = str(["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"].index(pref_value))
                elif pref_type == "TIME_WINDOW":
                    col_a, col_b = st.columns(2)
                    with col_a:
                        start_time = st.selectbox("From", range(24), key="start_time")
                    with col_b:
                        end_time = st.selectbox("To", range(24), key="end_time")
                    pref_value = f"{start_time}-{end_time}"
                elif pref_type in ["STRATEGY_MONEY", "AVOID_RED_EYE"]:
                    st.text("No additional input needed")
                    pref_value = "true"
                elif pref_type in ["ROUTE", "AVOID_AIRPORT", "MAX_DURATION", "MAX_LEGS_PER_DAY"]:
                    pref_value = st.text_input("Value", placeholder="e.g., JFK or 3")
            
            with col3:
                if st.button("➕ Add", use_container_width=True):
                    if pref_value:
                        label = f"{pref_type}: {pref_value}"
                        st.session_state.preferences.append({
                            'id': str(len(st.session_state.preferences)),
                            'type': pref_type,
                            'value': str(pref_value),
                            'label': label
                        })
                        st.rerun()
            
            # Display active preferences
            if st.session_state.preferences:
                st.write("**Active Preferences:**")
                cols = st.columns(4)
                for idx, pref in enumerate(st.session_state.preferences):
                    with cols[idx % 4]:
                        chip_class = "chip-negative" if pref['type'] in ['AVOID_AIRPORT', 'AVOID_RED_EYE', 'SPECIFIC_DATE_OFF'] else "chip-positive"
                        if pref['type'] == 'STRATEGY_MONEY':
                            chip_class = "chip-strategy"
                        
                        col_chip, col_btn = st.columns([3, 1])
                        with col_chip:
                            st.markdown(f'<span class="preference-chip {chip_class}">{pref["label"]}</span>', unsafe_allow_html=True)
                        with col_btn:
                            if st.button("❌", key=f"remove_{idx}"):
                                st.session_state.preferences.pop(idx)
                                st.rerun()
            else:
                st.info("No preferences added. Add rules to rank flights by what matters to you.")
            
            st.divider()
            
            # Display pairings
            if len(scored_df) > 0:
                for idx, row in scored_df.head(20).iterrows():
                    score_class = "score-high" if row['Score'] >= 50 else ("score-medium" if row['Score'] > 0 else "score-low")
                    
                    with st.container():
                        st.markdown('<div class="pairing-card">', unsafe_allow_html=True)
                        
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.markdown(f"**Pairing {row['Pairing']}** - {row['AC']}")
                        with col2:
                            st.markdown(f'<span class="score-badge {score_class}">⭐ Score: {int(row["Score"])}</span>', unsafe_allow_html=True)
                        
                        if row['Matches']:
                            st.markdown("**Matches:** " + ", ".join(row['Matches']))
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.write(f"**Departure:** {row['Departure'].strftime('%b %d, %Y %H:%M')}")
                        with col2:
                            st.write(f"**Arrival:** {row['Arrival'].strftime('%b %d, %Y %H:%M')}")
                        with col3:
                            st.write(f"**Duration:** {row['Duration']} days • {row['Block hours']} BH")
                        
                        st.write(f"**Route:** {row['Pairing details'].replace('-', ' → ')}")
                        
                        st.markdown('</div>', unsafe_allow_html=True)
                
                if len(scored_df) > 20:
                    st.info(f"Showing top 20 of {len(scored_df)} results based on score.")
            else:
                st.warning("No pairings match your filters.")
        
        with tab2:
            st.subheader("📊 Statistics")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Pairings", len(scored_df))
            with col2:
                avg_duration = scored_df['Duration'].mean()
                st.metric("Avg Duration", f"{avg_duration:.1f} days")
            with col3:
                avg_block = scored_df['BlockHoursDecimal'].mean()
                st.metric("Avg Block Hours", f"{avg_block:.1f} hrs")
            
            # Duration distribution
            st.subheader("Trip Duration Distribution")
            duration_counts = scored_df['Duration'].value_counts().sort_index()
            fig1 = px.bar(
                x=duration_counts.index,
                y=duration_counts.values,
                labels={'x': 'Days', 'y': 'Count'},
                color_discrete_sequence=['#0ea5e9']
            )
            st.plotly_chart(fig1, use_container_width=True)
            
            # Aircraft breakdown
            st.subheader("Aircraft Type Breakdown")
            aircraft_counts = scored_df['AC'].value_counts()
            fig2 = px.bar(
                x=aircraft_counts.values,
                y=aircraft_counts.index,
                orientation='h',
                labels={'x': 'Count', 'y': 'Aircraft'},
                color_discrete_sequence=['#0284c7']
            )
            st.plotly_chart(fig2, use_container_width=True)
        
        with tab3:
            st.subheader("🤖 PilotBid Assistant")
            
            # API Key input
            api_key = st.text_input("Gemini API Key", type="password", help="Enter your Google Gemini API key")
            
            query = st.text_area("Ask about these flights...", placeholder="e.g., Which of these have the longest layovers?")
            
            if st.button("Ask", use_container_width=True):
                if not api_key:
                    st.error("Please enter your Gemini API key")
                elif query:
                    with st.spinner("Thinking..."):
                        response = get_ai_response(scored_df, query, api_key)
                        st.session_state.ai_response = response
            
            if st.session_state.ai_response:
                st.markdown("**Response:**")
                st.info(st.session_state.ai_response)

if __name__ == "__main__":
    main()
