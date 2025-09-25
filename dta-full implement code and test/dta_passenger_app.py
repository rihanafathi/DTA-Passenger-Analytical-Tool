import streamlit as st
import pandas as pd
import plotly.express as px
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

# === SOLID PRINCIPLES IMPLEMENTATION ===

# 1. Single Responsibility Principle (SRP) - Each class has ONE responsibility
class DataValidator:
    """Responsible ONLY for data validation"""
    
    def __init__(self, required_columns: List[str]):
        self.required_columns = required_columns
    
    def validate_data(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate data structure and return validation results"""
        errors = []
        
        # Check required columns
        missing_cols = [col for col in self.required_columns if col not in df.columns]
        if missing_cols:
            errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        
        # Check data quality
        if 'passenger_count' in df.columns:
            non_numeric = pd.to_numeric(df['passenger_count'], errors='coerce').isna().sum()
            if non_numeric > 0:
                errors.append(f"Found {non_numeric} non-numeric passenger_count values")
        
        return len(errors) == 0, errors

class DataProcessor:
    """Responsible ONLY for data processing operations"""
    
    @staticmethod
    def clean_and_transform_data(df: pd.DataFrame) -> pd.DataFrame:
        """Clean and transform raw data"""
        if df.empty:
            return df
        
        # Convert data types
        df['passenger_count'] = pd.to_numeric(df['passenger_count'], errors='coerce')
        df['service_disruption'] = pd.to_numeric(df['service_disruption'], errors='coerce')
        
        # Remove invalid records
        df.dropna(subset=['timestamp', 'passenger_count', 'station', 'route', 'borough', 'service_disruption'], inplace=True)
        
        # Add derived columns
        df['hour'] = df['timestamp'].dt.hour
        df['day'] = df['timestamp'].dt.day_name()
        df['month_num'] = df['timestamp'].dt.month
        df['month_name'] = df['timestamp'].dt.month_name()
        df['year'] = df['timestamp'].dt.year
        
        logging.info(f"Data processing completed. {len(df)} records processed.")
        return df

class AnomalyAnalyzer:
    """Responsible ONLY for anomaly detection"""
    
    def __init__(self, threshold_multiplier: float = 2.5):
        self.threshold_multiplier = threshold_multiplier
    
    def detect_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect anomalies in passenger flow patterns"""
        if df.empty:
            logging.info("DataFrame is empty, skipping anomaly calculation.")
            return df.copy()

        df_copy = df.copy()
        df_copy['passenger_count'] = pd.to_numeric(df_copy['passenger_count'], errors='coerce')
        original_rows = len(df_copy)
        df_copy.dropna(subset=['passenger_count'], inplace=True)
        
        if len(df_copy) < original_rows:
            logging.warning(f"Dropped {original_rows - len(df_copy)} rows with non-numeric passenger_count during anomaly calculation.")

        # Calculate baseline expected flow
        baseline = df_copy.groupby(['station', 'hour'])['passenger_count'].median().rename('expected_flow').reset_index()
        merged_df = df_copy.merge(baseline, on=['station', 'hour'], how='left')
        merged_df['expected_flow'] = pd.to_numeric(merged_df['expected_flow'], errors='coerce')
        merged_df['expected_flow'] = merged_df['expected_flow'].fillna(merged_df['passenger_count'])

        # Calculate deviations and anomalies
        merged_df['flow_deviation'] = merged_df['passenger_count'] - merged_df['expected_flow']

        if not merged_df['flow_deviation'].empty and merged_df['flow_deviation'].std() > 0:
            threshold_std = merged_df['flow_deviation'].std()
            merged_df['anomaly'] = merged_df['flow_deviation'].abs() > (self.threshold_multiplier * threshold_std)
        else:
            merged_df['anomaly'] = False

        logging.info(f"Anomaly detection completed. Found {merged_df['anomaly'].sum()} anomalies.")
        return merged_df

# 2. Open/Closed Principle (OCP) - Open for extension, closed for modification
class ChartRenderer(ABC):
    """Abstract base class for rendering charts - CLOSED for modification"""
    
    @abstractmethod
    def render_chart(self, data: pd.DataFrame, **kwargs) -> Any:
        pass

class HourlyBarChartRenderer(ChartRenderer):
    """EXTENDED functionality for hourly bar charts - OPEN for extension"""
    
    def render_chart(self, data: pd.DataFrame, **kwargs) -> plt.Figure:
        
        # Check if the DataFrame is empty to prevent errors
        if data.empty:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.set_title("No Data to Display Hourly Chart")
            return fig
            
        # Group the data and reset the index to prepare it for plotting
        hourly_counts = data.groupby('hour')['passenger_count'].sum().reset_index()
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # FIX: Pass the DataFrame directly and specify columns and hue
        # This resolves the FutureWarning by being explicit about the color mapping.
        sns.barplot(
            data=hourly_counts,
            x='hour',
            y='passenger_count',
            hue='hour',          # Explicitly tell Seaborn what to use for color
            palette='viridis',
            legend=False,        # Hide the redundant legend
            ax=ax
        )
        
        ax.set_title('Passenger Volume by Hour', fontsize=16, fontweight='bold')
        ax.set_xlabel('Hour of Day', fontsize=12)
        ax.set_ylabel('Total Passengers', fontsize=12)
        
        return fig

class HeatmapRenderer(ChartRenderer):
    """EXTENDED functionality for heatmap rendering - OPEN for extension"""
    
    def render_chart(self, data: pd.DataFrame, **kwargs) -> plt.Figure:
        pivot_data = data.pivot_table(values='passenger_count', index='station', columns='hour', aggfunc='sum').fillna(0)
        
        fig, ax = plt.subplots(figsize=(14, 10))
        sns.heatmap(pivot_data, cmap="YlOrRd", ax=ax, annot=False, fmt=".0f", linewidths=0.5)
        ax.set_title('Station vs Hour Passenger Flow Heatmap', fontsize=16, fontweight='bold')
        
        return fig

# 3. Liskov Substitution Principle (LSP) - Derived classes must be substitutable
class AnalysisEngine:
    """Uses different chart renderers interchangeably - LSP compliance"""
    
    def __init__(self):
        # Any ChartRenderer can be substituted here
        self.hourly_renderer = HourlyBarChartRenderer()
        self.heatmap_renderer = HeatmapRenderer()
    
    def analyze_peak_congestion(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze peak congestion using substitutable renderers"""
        if data.empty:
            return {}
        
        # Can use any ChartRenderer implementation
        hourly_chart = self.hourly_renderer.render_chart(data)
        heatmap_chart = self.heatmap_renderer.render_chart(data)
        
        results = {
            'hourly_counts': data.groupby('hour')['passenger_count'].sum(),
            'daily_counts': data.groupby('day')['passenger_count'].sum().reindex([
                'Monday', 'Tuesday', 'Wednesday', 'Thursday', 
                'Friday', 'Saturday', 'Sunday'
            ]).fillna(0),
            'monthly_counts': data.groupby('month_name')['passenger_count'].sum(),
            'top_stations': data.groupby(['station', 'hour'])['passenger_count'].sum()
                           .reset_index().sort_values('passenger_count', ascending=False),
            'hourly_chart': hourly_chart,
            'heatmap_chart': heatmap_chart
        }
        
        return results

# 4. Interface Segregation Principle (ISP) - Focused interfaces
class DataFilterInterface(ABC):
    """Focused interface ONLY for data filtering"""
    @abstractmethod
    def apply_filters(self, data: pd.DataFrame, **kwargs) -> pd.DataFrame:
        pass

class YearBoroughFilter(DataFilterInterface):
    """Specific implementation for year and borough filtering"""
    
    def apply_filters(self, data: pd.DataFrame, year: int = None, boroughs: List[str] = None) -> pd.DataFrame:
        if data.empty:
            return pd.DataFrame()
        
        filtered_data = data.copy()
        
        if year:
            filtered_data = filtered_data[filtered_data['year'] == year]
        
        if boroughs:
            filtered_data = filtered_data[filtered_data['borough'].isin(boroughs)]
        
        logging.info(f"Applied filters: Year={year}, Boroughs={boroughs}. Filtered data contains {len(filtered_data)} records.")
        return filtered_data

# 5. Dependency Inversion Principle (DIP) - Depend on abstractions
class DataManager:
    """High-level module depending on abstractions, not concretions"""
    
    def __init__(self, validator: DataValidator, processor: DataProcessor, 
                 anomaly_analyzer: AnomalyAnalyzer, data_filter: DataFilterInterface):
        # Depends on abstractions (interfaces), not concrete implementations
        self.validator = validator
        self.processor = processor
        self.anomaly_analyzer = anomaly_analyzer
        self.data_filter = data_filter
    
    def process_uploaded_data(self, uploaded_file) -> pd.DataFrame:
        """Process data using injected dependencies"""
        if uploaded_file is None:
            return pd.DataFrame()
        
        try:
            # Load raw data
            df = pd.read_csv(uploaded_file, parse_dates=['timestamp'])
            
            # Validate using injected validator
            is_valid, errors = self.validator.validate_data(df)
            if not is_valid:
                for error in errors:
                    st.error(error)
                return pd.DataFrame()
            
            # Process using injected processor
            processed_data = self.processor.clean_and_transform_data(df)
            logging.info("DTA Data successfully ingested and initially processed.")
            return processed_data
            
        except Exception as e:
            st.error(f"An error occurred during data loading: {e}")
            logging.error(f"Data loading failed: {str(e)}")
            return pd.DataFrame()

# === CONFIGURATION ===
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
st.set_page_config(page_title="DTA Passenger Analytical Tool", page_icon="📊", layout="wide")

# Custom CSS styling
st.markdown("""
    <style>
    .main { padding-top: 2rem; }
    .stMetric { 
        background-color: #f0f2f6; 
        padding: 1rem; 
        border-radius: 0.5rem; 
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stSelectbox { margin-bottom: 1rem; }
    .analysis-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        color: white;
        margin-bottom: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

# === DEPENDENCY INJECTION SETUP (DIP Implementation) ===
@st.cache_resource
def setup_dependencies():
    """Setup dependencies following DIP - inject abstractions, not concretions"""
    required_columns = ['timestamp', 'passenger_count', 'station', 'route', 'transfer_point', 'borough', 'service_disruption']
    
    # Create concrete implementations
    validator = DataValidator(required_columns)
    processor = DataProcessor()
    anomaly_analyzer = AnomalyAnalyzer(threshold_multiplier=2.5)
    data_filter = YearBoroughFilter()
    
    # Inject dependencies into high-level module
    data_manager = DataManager(validator, processor, anomaly_analyzer, data_filter)
    analysis_engine = AnalysisEngine()
    
    return data_manager, analysis_engine

# === ENHANCED DISPLAY FUNCTIONS ===
def display_peak_congestion(data, analysis_engine):
    """Enhanced peak congestion analysis with SOLID principles"""
    st.markdown('<div class="analysis-header"><h2>🚦 Peak Congestion Analysis</h2></div>', unsafe_allow_html=True)
    
    if data.empty:
        st.info("No data available for Peak Congestion Analysis.")
        return

    # Use analysis engine (follows LSP - can substitute any renderer)
    analysis_results = analysis_engine.analyze_peak_congestion(data)
    
    # Display hourly chart using injected renderer
    st.subheader("📊 Passenger Volume by Hour")
    st.pyplot(analysis_results['hourly_chart'])

    # Display top congested stations
    st.subheader("🔥 Top 10 Congested Station-Hour Slots")
    st.dataframe(analysis_results['top_stations'].head(10))

    # Display heatmap using injected renderer
    st.subheader("📍 Station vs Hour Heatmap")
    st.pyplot(analysis_results['heatmap_chart'])
    
    # Daily patterns visualization
    st.subheader("📅 Daily Passenger Patterns")
    daily_fig = px.bar(
        x=analysis_results['daily_counts'].index,
        y=analysis_results['daily_counts'].values,
        labels={'x': 'Day of Week', 'y': 'Total Passengers'},
        title='Passenger Volume by Day of Week',
        color=analysis_results['daily_counts'].values,
        color_continuous_scale='viridis'
    )
    st.plotly_chart(daily_fig, use_container_width=True)

def display_popular_routes(data):
    """Enhanced popular routes analysis"""
    st.markdown('<div class="analysis-header"><h2>🛣️ Popular Routes & Transfer Points</h2></div>', unsafe_allow_html=True)
    
    if data.empty:
        st.info("No data available for Popular Routes & Transfer Points Analysis.")
        return

    # Route analysis
    route_counts = data.groupby('route')['passenger_count'].sum().sort_values(ascending=False).reset_index()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🚍 Most Used Routes")
        if not route_counts.empty:
            st.dataframe(route_counts.head(10))
        else:
            st.info("No route data available.")
    
    with col2:
        st.subheader("📊 Route Usage Visualization")
        if not route_counts.empty:
            fig = px.bar(
                route_counts.head(10), 
                x='passenger_count', 
                y='route',
                orientation='h',
                color='passenger_count',
                color_continuous_scale='plasma',
                title='Top 10 Routes by Passenger Count'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Transfer points analysis
    if 'transfer_point' in data.columns:
        transfer_counts = data.groupby('transfer_point')['passenger_count'].sum().sort_values(ascending=False).reset_index()
        st.subheader("🔄 Busiest Transfer Points")
        st.dataframe(transfer_counts.head(10))

def display_service_disruption(data):
    """Enhanced service disruption analysis"""
    st.markdown('<div class="analysis-header"><h2>⚠️ Service Disruption Detection</h2></div>', unsafe_allow_html=True)
    st.markdown("This section identifies potential service disruptions by detecting anomalous passenger flow patterns.")
    
    if data.empty or 'anomaly' not in data.columns:
        st.info("No data available for Service Disruption Analysis or anomaly detection not performed.")
        return

    # Summary metrics
    total_records = len(data)
    anomaly_records = data['anomaly'].sum()
    anomaly_rate = (anomaly_records / total_records) * 100 if total_records > 0 else 0
    
    col1, col2, col3 = st.columns(3)
    col1.metric("🚨 Total Disruptions", f"{anomaly_records:,}")
    col2.metric("📊 Disruption Rate", f"{anomaly_rate:.2f}%")
    col3.metric("📈 Total Records", f"{total_records:,}")

    # Disruption analysis
    disruption_summary = data[data['anomaly']].groupby(['station', 'hour'])['flow_deviation'].count().reset_index(name='DisruptionCount').sort_values(by='DisruptionCount', ascending=False)
    
    st.subheader("🔍 Top Anomalous Station-Hour Combinations")
    st.dataframe(disruption_summary.head(10))

    # Disruption heatmap
    heatmap_disruption = data.pivot_table(index='station', columns='hour', values='anomaly', aggfunc='sum').fillna(0)
    st.subheader("📊 Service Disruption Heatmap (Station vs Hour)")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(heatmap_disruption, cmap="Reds", ax=ax, annot=True, fmt=".0f", linewidths=.5)
    ax.set_title('Service Disruptions by Station and Hour', fontsize=16, fontweight='bold')
    st.pyplot(fig)

def display_regional_performance(data):
    """Enhanced regional performance analysis"""
    st.markdown('<div class="analysis-header"><h2>🌍 Regional Performance Analysis</h2></div>', unsafe_allow_html=True)
    st.markdown("Insights into passenger trends across different boroughs for strategic improvements.")

    if data.empty:
        st.info("No data available.")
        return

    # Borough performance summary
    perf = (
        data.groupby('borough')['passenger_count']
        .agg(['sum', 'mean', 'std', 'count'])
        .reset_index()
        .rename(columns={
            'sum': 'TotalPassengers',
            'mean': 'AvgPassengersPerRecord',
            'std': 'PassengerVolatility',
            'count': 'DataPoints'
        })
    )
    
    st.subheader("📊 Borough Performance Summary")
    st.dataframe(perf, use_container_width=True)

    # Monthly trends by borough
    monthly = (
        data.groupby(['month_num', 'month_name', 'borough'])['passenger_count']
        .sum()
        .reset_index()
        .sort_values(['borough', 'month_num'])
    )
    
    fig = px.line(
        monthly,
        x='month_name',
        y='passenger_count',
        color='borough',
        markers=True,
        title='📅 Monthly Passenger Trends by Borough',
        labels={'month_name': 'Month', 'passenger_count': 'Passengers'},
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    fig.update_layout(
        xaxis=dict(title='Month'),
        yaxis=dict(title='Passenger Count'),
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.subheader("📅 Monthly Passenger Trend by Borough")
    st.plotly_chart(fig, use_container_width=True)

# === MAIN APPLICATION LOGIC ===
def main_app():
    """Enhanced main application with SOLID principles"""
    
    # Setup dependencies (DIP implementation)
    data_manager, analysis_engine = setup_dependencies()
    
    # Sidebar for data upload
    st.sidebar.header("📂 Data Upload")
    uploaded_file = st.sidebar.file_uploader("Upload DTA Passenger Data CSV File", type=["csv"])

    if uploaded_file is None:
        # Main header with increased font size
     st.markdown("""
    <h1 style='text-align: center; font-size: 48px; color: #2E86C1;'>
        🚉 DTA Passenger Analytical Tool
    </h1>
""", unsafe_allow_html=True)

# Subheader with emphasis and spacing
    st.markdown("""
    <p style='text-align: center; font-size: 22px; margin-top: -10px;'>
        👋 Welcome to the <strong>Delta Transit Authority Passenger Analytical Tool</strong>
    </p>
""", unsafe_allow_html=True)

        

    # Process data using dependency injection
    raw_data = data_manager.process_uploaded_data(uploaded_file)
    if raw_data.empty:
        return

    # Sidebar filters
    st.sidebar.header("🔧 Filter Options")
    unique_years = sorted(raw_data['year'].unique())
    selected_year = st.sidebar.selectbox("Select Year", unique_years, index=len(unique_years) - 1 if unique_years else 0)

    current_year_data = raw_data[raw_data['year'] == selected_year]
    boroughs_for_year = sorted(current_year_data['borough'].unique())
    selected_boroughs = st.sidebar.multiselect("Select Borough(s)", options=boroughs_for_year, default=list(boroughs_for_year))

    if not selected_boroughs:
        st.warning("Please select at least one borough to display data.")
        st.stop()

    # Apply filters using ISP implementation
    filtered_data = data_manager.data_filter.apply_filters(raw_data, year=selected_year, boroughs=selected_boroughs)
    
    # Apply anomaly detection using SRP implementation
    data_with_anomalies = data_manager.anomaly_analyzer.detect_anomalies(filtered_data)

    # Navigation
    st.sidebar.header("🧭 Navigation")
    page = st.sidebar.radio("Go to", ["Home", "Station Search", "Peak Congestion", "Popular Routes", "Service Disruption", "Regional Performance"])

    # Page routing with enhanced functionality
    if page == "Home":
        # Enhanced home page
        st.markdown("<h1 style='text-align: center; color: #2E86C1;'>🚉 DTA Passenger Analytical Tool</h1>", unsafe_allow_html=True)
        st.markdown("### 🎯 Enhanced Analytics Dashboard")
        
        
        # Metrics display
        col1, col2, col3, col4 = st.columns(4)
        total_passengers = filtered_data["passenger_count"].sum()
        total_records = filtered_data.shape[0]
        unique_stations = filtered_data['station'].nunique()
        avg_passengers_per_record = total_passengers / total_records if total_records else 0
        
        col1.metric("🚶‍♂️ Total Passengers", f"{total_passengers:,.0f}")
        col2.metric("📊 Total Records", f"{total_records:,}")
        col3.metric("🏢 Unique Stations", f"{unique_stations:,}")
        col4.metric("📈 Avg Passengers/Record", f"{avg_passengers_per_record:,.2f}")
        
        # Quick insights
        st.markdown("### 📈 Quick Insights")
        if not filtered_data.empty:
            peak_hour = filtered_data.groupby('hour')['passenger_count'].sum().idxmax()
            busiest_station = filtered_data.groupby('station')['passenger_count'].sum().idxmax()
            
            col1, col2 = st.columns(2)
            col1.info(f"🕐 **Peak Hour:** {peak_hour}:00")
            col2.info(f"🏆 **Busiest Station:** {busiest_station}")
        
        st.markdown("---")

    elif page == "Station Search":
        # Enhanced station search
        st.markdown('<div class="analysis-header"><h2>🔎 Station Search and Analysis</h2></div>', unsafe_allow_html=True)
        
        station_table = filtered_data.groupby("station").agg(
            Total_Passengers=("passenger_count", "sum"), 
            Records=("timestamp", "count"),
            Avg_Passengers=("passenger_count", "mean")
        ).sort_values("Total_Passengers", ascending=False).reset_index()
        
        st.markdown("### 📋 Available Stations")
        st.dataframe(station_table, use_container_width=True)

        search_term = st.text_input("🔍 Enter station name (or part of it):", "")
        if search_term:
            matching_stations_df = filtered_data[filtered_data['station'].astype(str).str.contains(search_term, case=False, na=False)]
            if not matching_stations_df.empty:
                st.success(f"Found {matching_stations_df['station'].nunique()} matching station(s).")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("🚶‍♂️ Total Passengers", f"{matching_stations_df['passenger_count'].sum():,.0f}")
                col2.metric("📊 Records Found", f"{len(matching_stations_df):,}")
                col3.metric("📈 Avg Passengers", f"{matching_stations_df['passenger_count'].mean():.2f}")
                
                st.markdown("### 📅 Monthly Passenger Trend")
                monthly_data = matching_stations_df.groupby(matching_stations_df["timestamp"].dt.to_period("M"))["passenger_count"].sum()
                fig = px.line(
                    monthly_data, 
                    x=monthly_data.index.astype(str), 
                    y=monthly_data.values, 
                    markers=True,
                    labels={'x': 'Month', 'y': 'Total Passengers'}, 
                    title=f"Monthly Passenger Trend for '{search_term}'"
                )
                fig.update_traces(line_color="#e70707", line_width=3)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No matching stations found.")

    elif page == "Peak Congestion":
        display_peak_congestion(filtered_data, analysis_engine)
    elif page == "Popular Routes":
        display_popular_routes(filtered_data)
    elif page == "Service Disruption":
        display_service_disruption(data_with_anomalies)
    elif page == "Regional Performance":
        display_regional_performance(filtered_data)

   
    
    st.markdown("Created by Abdul Azeez Fathima Rihana ")

if __name__ == "__main__":
    main_app()