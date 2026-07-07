import pandas as pd
import plotly.express as px

class HotspotAnalyzer:
    def __init__(self, db_module, demo_mode=False):
        self.db = db_module
        self.demo_mode = demo_mode
        
    def get_hotspot_data(self):
        if self.demo_mode:
            data = {
                'Location': ['Central Park', 'Subway Station', 'Main Street', 'Alley 5'],
                'Risk Score': [30, 85, 45, 90],
                'Alerts Count': [2, 15, 4, 20]
            }
            return pd.DataFrame(data)
        else:
            df = self.db.get_alerts_df()
            if df.empty:
                return pd.DataFrame(columns=['Location', 'Risk Score', 'Alerts Count'])
            
            # Aggregate by location
            agg_df = df.groupby('location').agg({
                'risk_score': 'max',
                'id': 'count'
            }).reset_index()
            agg_df.rename(columns={'id': 'Alerts Count', 'location': 'Location', 'risk_score': 'Risk Score'}, inplace=True)
            return agg_df

    def plot_hotspots_bar(self):
        df = self.get_hotspot_data()
        if df.empty:
            return None
        fig = px.bar(df, x='Location', y='Alerts Count', color='Risk Score', title="Alerts by Location")
        return fig
        
    def plot_hotspots_pie(self):
        df = self.get_hotspot_data()
        if df.empty:
            return None
        fig = px.pie(df, names='Location', values='Alerts Count', title="Alert Distribution")
        return fig
