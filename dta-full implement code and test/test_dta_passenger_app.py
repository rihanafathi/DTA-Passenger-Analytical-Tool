import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import sys
import os

# Add the parent directory to sys.path to import the main module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dta_passenger_app import (
    DataValidator, DataProcessor, AnomalyAnalyzer, 
    HourlyBarChartRenderer, HeatmapRenderer, AnalysisEngine,
    YearBoroughFilter, DataManager
)


class TestDataValidator:
    """Unit tests for DataValidator class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.required_columns = ['timestamp', 'passenger_count', 'station', 'route', 'borough']
        self.validator = DataValidator(self.required_columns)
    
    def test_validate_data_success(self):
        """Test successful data validation"""
        # Create valid test data
        test_data = pd.DataFrame({
            'timestamp': [datetime.now(), datetime.now() + timedelta(hours=1)],
            'passenger_count': [100, 150],
            'station': ['Station A', 'Station B'],
            'route': ['Route 1', 'Route 2'],
            'borough': ['Manhattan', 'Brooklyn']
        })
        
        is_valid, errors = self.validator.validate_data(test_data)
        
        assert is_valid == True
        assert len(errors) == 0
    
    def test_validate_data_missing_columns(self):
        """Test validation with missing required columns"""
        # Create data missing required columns
        test_data = pd.DataFrame({
            'timestamp': [datetime.now()],
            'passenger_count': [100]
            # Missing: station, route, borough
        })
        
        is_valid, errors = self.validator.validate_data(test_data)
        
        assert is_valid == False
        assert len(errors) > 0
        assert 'Missing required columns' in errors[0]
    
    def test_validate_data_non_numeric_passenger_count(self):
        """Test validation with non-numeric passenger count"""
        test_data = pd.DataFrame({
            'timestamp': [datetime.now(), datetime.now() + timedelta(hours=1)],
            'passenger_count': ['invalid', '150'],  # Non-numeric value
            'station': ['Station A', 'Station B'],
            'route': ['Route 1', 'Route 2'],
            'borough': ['Manhattan', 'Brooklyn']
        })
        
        is_valid, errors = self.validator.validate_data(test_data)
        
        assert is_valid == False
        assert any('non-numeric passenger_count values' in error for error in errors)
    
    def test_validate_empty_dataframe(self):
        """Test validation with empty DataFrame"""
        test_data = pd.DataFrame()
        
        is_valid, errors = self.validator.validate_data(test_data)
        
        assert is_valid == False
        assert len(errors) > 0


class TestDataProcessor:
    """Unit tests for DataProcessor class"""
    
    def test_clean_and_transform_data_success(self):
        """Test successful data cleaning and transformation"""
        # Create test data
        test_data = pd.DataFrame({
            'timestamp': pd.to_datetime(['2024-01-01 08:00:00', '2024-01-01 09:30:00']),
            'passenger_count': ['100', '150'],  # String numbers
            'station': ['Station A', 'Station B'],
            'route': ['Route 1', 'Route 2'],
            'borough': ['Manhattan', 'Brooklyn'],
            'service_disruption': ['0', '1']
        })
        
        processor = DataProcessor()
        result = processor.clean_and_transform_data(test_data)
        
        # Check data types
        assert result['passenger_count'].dtype in [np.int64, np.float64]
        assert result['service_disruption'].dtype in [np.int64, np.float64]
        
        # Check derived columns
        assert 'hour' in result.columns
        assert 'day' in result.columns
        assert 'month_name' in result.columns
        assert 'year' in result.columns
        
        # Check values
        assert result['hour'].iloc[0] == 8
        assert result['year'].iloc[0] == 2024
    
    def test_clean_and_transform_empty_dataframe(self):
        """Test processing empty DataFrame"""
        processor = DataProcessor()
        result = processor.clean_and_transform_data(pd.DataFrame())
        
        assert result.empty
    
    def test_clean_and_transform_removes_invalid_records(self):
        """Test that invalid records are removed"""
        test_data = pd.DataFrame({
            'timestamp': pd.to_datetime(['2024-01-01 08:00:00', '2024-01-01 09:30:00']),
            'passenger_count': [100, None],  # None value should be removed
            'station': ['Station A', 'Station B'],
            'route': ['Route 1', 'Route 2'],
            'borough': ['Manhattan', 'Brooklyn'],
            'service_disruption': [0, 1]
        })
        
        processor = DataProcessor()
        result = processor.clean_and_transform_data(test_data)
        
        # Should have only 1 record after removing None
        assert len(result) == 1
        assert result['passenger_count'].iloc[0] == 100


class TestAnomalyAnalyzer:
    """Unit tests for AnomalyAnalyzer class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.analyzer = AnomalyAnalyzer(threshold_multiplier=2.0)
    
    def test_detect_anomalies_success(self):
        """Test successful anomaly detection"""
        # Create test data with clear pattern and anomaly
        test_data = pd.DataFrame({
            'timestamp': pd.to_datetime(['2024-01-01 08:00:00'] * 5 + ['2024-01-01 09:00:00'] * 3),
            'passenger_count': [100, 105, 95, 98, 102, 500, 102, 98],  # 500 is anomaly
            'station': ['Station A'] * 5 + ['Station B'] * 3,
            'hour': [8] * 5 + [9] * 3
        })
        
        result = self.analyzer.detect_anomalies(test_data)
        
        # Check that anomaly column exists
        assert 'anomaly' in result.columns
        assert 'flow_deviation' in result.columns
        assert 'expected_flow' in result.columns
        
        # Check that anomalies are detected
        assert result['anomaly'].sum() > 0
    
    def test_detect_anomalies_empty_dataframe(self):
        """Test anomaly detection with empty DataFrame"""
        result = self.analyzer.detect_anomalies(pd.DataFrame())
        
        assert result.empty
    
    def test_detect_anomalies_no_numeric_data(self):
        """Test anomaly detection with non-numeric passenger count"""
        test_data = pd.DataFrame({
            'passenger_count': ['invalid', 'data'],
            'station': ['A', 'B'],
            'hour': [8, 9]
        })
        
        result = self.analyzer.detect_anomalies(test_data)
        
        # Should handle gracefully and return empty or processed data
        assert 'anomaly' in result.columns if not result.empty else True


class TestChartRenderers:
    """Unit tests for Chart Renderer classes"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.test_data = pd.DataFrame({
            'hour': [8, 9, 10, 11, 12],
            'passenger_count': [100, 150, 200, 180, 120],
            'station': ['Station A', 'Station B', 'Station A', 'Station B', 'Station A']
        })
        
        self.hourly_renderer = HourlyBarChartRenderer()
        self.heatmap_renderer = HeatmapRenderer()
    
    def test_hourly_bar_chart_renderer(self):
        """Test hourly bar chart rendering"""
        fig = self.hourly_renderer.render_chart(self.test_data)
        
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) > 0
        plt.close(fig)  # Clean up
    
    def test_heatmap_renderer(self):
        """Test heatmap rendering"""
        fig = self.heatmap_renderer.render_chart(self.test_data)
        
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) > 0
        plt.close(fig)  # Clean up
    
    def test_chart_renderers_with_empty_data(self):
        """Test chart renderers with empty data"""
        empty_data = pd.DataFrame()
        
        # Should handle empty data gracefully
        try:
            fig1 = self.hourly_renderer.render_chart(empty_data)
            if fig1:
                plt.close(fig1)
        except Exception:
            pass  # Expected to handle or raise appropriate error
        
        try:
            fig2 = self.heatmap_renderer.render_chart(empty_data)
            if fig2:
                plt.close(fig2)
        except Exception:
            pass  # Expected to handle or raise appropriate error


class TestYearBoroughFilter:
    """Unit tests for YearBoroughFilter class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.filter = YearBoroughFilter()
        self.test_data = pd.DataFrame({
            'year': [2023, 2023, 2024, 2024, 2024],
            'borough': ['Manhattan', 'Brooklyn', 'Manhattan', 'Queens', 'Brooklyn'],
            'passenger_count': [100, 150, 200, 180, 120]
        })
    
    def test_apply_filters_year_only(self):
        """Test filtering by year only"""
        result = self.filter.apply_filters(self.test_data, year=2024)
        
        assert len(result) == 3  # Only 2024 records
        assert all(result['year'] == 2024)
    
    def test_apply_filters_boroughs_only(self):
        """Test filtering by boroughs only"""
        result = self.filter.apply_filters(self.test_data, boroughs=['Manhattan', 'Brooklyn'])
        
        assert len(result) == 4  # Manhattan and Brooklyn records
        assert all(result['borough'].isin(['Manhattan', 'Brooklyn']))
    
    def test_apply_filters_year_and_boroughs(self):
        """Test filtering by both year and boroughs"""
        result = self.filter.apply_filters(self.test_data, year=2024, boroughs=['Manhattan'])
        
        assert len(result) == 1  # Only 2024 Manhattan records
        assert result['year'].iloc[0] == 2024
        assert result['borough'].iloc[0] == 'Manhattan'
    
    def test_apply_filters_no_filters(self):
        """Test applying no filters"""
        result = self.filter.apply_filters(self.test_data)
        
        assert len(result) == len(self.test_data)
    
    def test_apply_filters_empty_dataframe(self):
        """Test filtering empty DataFrame"""
        result = self.filter.apply_filters(pd.DataFrame())
        
        assert result.empty


class TestAnalysisEngine:
    """Unit tests for AnalysisEngine class"""
    
    def setup_method(self):
        """Setup test fixtures"""
        self.engine = AnalysisEngine()
        self.test_data = pd.DataFrame({
            'hour': [8, 9, 10, 11, 12, 8, 9],
            'day': ['Monday', 'Monday', 'Tuesday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'],
            'month_name': ['January'] * 7,
            'passenger_count': [100, 150, 200, 180, 120, 110, 160],
            'station': ['Station A', 'Station B', 'Station A', 'Station B', 'Station A', 'Station C', 'Station C']
        })
    
    def test_analyze_peak_congestion_success(self):
        """Test successful peak congestion analysis"""
        result = self.engine.analyze_peak_congestion(self.test_data)
        
        # Check return structure
        expected_keys = ['hourly_counts', 'daily_counts', 'monthly_counts', 'top_stations', 'hourly_chart', 'heatmap_chart']
        for key in expected_keys:
            assert key in result
        
        # Check data types
        assert isinstance(result['hourly_counts'], pd.Series)
        assert isinstance(result['daily_counts'], pd.Series)
        assert isinstance(result['top_stations'], pd.DataFrame)
        
        # Clean up plots
        plt.close(result['hourly_chart'])
        plt.close(result['heatmap_chart'])
    
    def test_analyze_peak_congestion_empty_data(self):
        """Test peak congestion analysis with empty data"""
        result = self.engine.analyze_peak_congestion(pd.DataFrame())
        
        assert result == {}


class TestDataManager:
    """Unit tests for DataManager class"""
    
    def setup_method(self):
        """Setup test fixtures with mocked dependencies"""
        self.mock_validator = Mock()
        self.mock_processor = Mock()
        self.mock_analyzer = Mock()
        self.mock_filter = Mock()
        
        self.data_manager = DataManager(
            validator=self.mock_validator,
            processor=self.mock_processor,
            anomaly_analyzer=self.mock_analyzer,
            data_filter=self.mock_filter
        )
    
    @patch('pandas.read_csv')
    @patch('streamlit.error')
    def test_process_uploaded_data_success(self, mock_st_error, mock_read_csv):
        """Test successful data processing"""
        # Setup mocks
        mock_file = Mock()
        test_data = pd.DataFrame({
            'timestamp': ['2024-01-01 08:00:00'],
            'passenger_count': [100]
        })
        mock_read_csv.return_value = test_data
        self.mock_validator.validate_data.return_value = (True, [])
        self.mock_processor.clean_and_transform_data.return_value = test_data
        
        result = self.data_manager.process_uploaded_data(mock_file)
        
        # Verify calls
        mock_read_csv.assert_called_once()
        self.mock_validator.validate_data.assert_called_once()
        self.mock_processor.clean_and_transform_data.assert_called_once()
        
        # Verify result
        assert not result.empty
    
    def test_process_uploaded_data_no_file(self):
        """Test processing with no uploaded file"""
        result = self.data_manager.process_uploaded_data(None)
        
        assert result.empty
    
    @patch('pandas.read_csv')
    @patch('streamlit.error')
    def test_process_uploaded_data_validation_failure(self, mock_st_error, mock_read_csv):
        """Test data processing with validation failure"""
        # Setup mocks
        mock_file = Mock()
        test_data = pd.DataFrame({'invalid': ['data']})
        mock_read_csv.return_value = test_data
        self.mock_validator.validate_data.return_value = (False, ['Validation error'])
        
        result = self.data_manager.process_uploaded_data(mock_file)
        
        # Verify validation was called and error was handled
        self.mock_validator.validate_data.assert_called_once()
        mock_st_error.assert_called()
        assert result.empty


if __name__ == '__main__':
    # Run tests
    pytest.main([__file__, '-v'])