
# Topic ID: IND-02 (Chemical Reagent Optimization)

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

class FlotationDataProcessor:
    def __init__(self, raw_filepath, clean_filepath, output_dir):
        self.raw_filepath = raw_filepath
        self.clean_filepath = clean_filepath
        self.output_dir = output_dir
        self.df = None

        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

# Module 1: Data Ingestion

    def ingest_and_clean_data(self):
        try:
            print(f"Loading data from {self.raw_filepath}...")
            # Note: Kaggle flotation datasets often use commas for decimals
            self.df = pd.read_csv(self.raw_filepath, decimal=',') 
        except FileNotFoundError:
            print(f"CRITICAL ERROR: File {self.raw_filepath} not found. Check your 'data/' folder.")
            return False
        except pd.errors.EmptyDataError:
            print("CRITICAL ERROR: The dataset is empty.")
            return False
        except Exception as e:
            print(f"CRITICAL ERROR during file load: {e}")
            return False

# Module 2: Data Cleaning

        initial_rows = len(self.df)
        self.df.drop_duplicates(inplace=True)
        self.df.dropna(inplace=True) # Drop missing values to prevent calculation errors

        # Convert columns to float where necessary (handling object types)
        for col in self.df.columns:
            if self.df[col].dtype == 'object' and col != 'date':
                try:
                    self.df[col] = self.df[col].astype(float)
                except ValueError:
                    pass # Skip columns that cannot be converted (e.g., pure text strings)

        print(f"Cleaning complete. Dropped {initial_rows - len(self.df)} invalid/duplicate rows.")
        return True
    
# Module 3: Unique Filter

    def apply_unique_filter(self):
        # Example Filter: Only analyzing data where Starch Flow is above a certain operational threshold
        # You can change 'Starch Flow' to a specific date range if you prefer.
        if 'Starch Flow' in self.df.columns:
            threshold = self.df['Starch Flow'].median()
            self.df = self.df[self.df['Starch Flow'] > threshold].copy()
            print(f"Unique Filter Applied: Analyzing {len(self.df)} records where Starch Flow > {threshold:.2f}")
        
        # Save the cleaned and filtered dataset
        self.df.to_csv(self.clean_filepath, index=False)
        print(f"Cleaned dataset saved to {self.clean_filepath}")

# Module 4: NumPy Statistics

    def compute_engineering_statistics(self, reagent_col, target_col):        
        
        if reagent_col not in self.df.columns or target_col not in self.df.columns:
            print("Error: Target columns not found for statistical analysis.")
            return

        print("\n--- ENGINEERING DATA ANALYTICS ---")
        
        # Convert to NumPy arrays for strict compliance
        reagent_data = self.df[reagent_col].to_numpy()
        target_data = self.df[target_col].to_numpy()

        # 1. Descriptive Statistics
        print(f"\nDescriptive Statistics for {reagent_col}:")
        print(f"Mean: {np.mean(reagent_data):.4f}")
        print(f"Median: {np.median(reagent_data):.4f}")
        print(f"Standard Deviation: {np.std(reagent_data):.4f}")
        print(f"Variance: {np.var(reagent_data):.4f}")

        # 2. Correlation Analysis
        correlation_matrix = np.corrcoef(reagent_data, target_data)
        r_value = correlation_matrix[0, 1]
        print(f"\nCorrelation ({reagent_col} vs {target_col}): {r_value:.4f}")
        
        # 3. Comparative Analysis (High Yield vs Low Yield)
        median_yield = np.median(target_data)
        high_yield_mask = target_data >= median_yield
        low_yield_mask = target_data < median_yield
        
        high_yield_reagent_mean = np.mean(reagent_data[high_yield_mask])
        low_yield_reagent_mean = np.mean(reagent_data[low_yield_mask])
        
        print(f"\nComparative Analysis:")
        print(f"Average {reagent_col} during High Yield periods: {high_yield_reagent_mean:.4f}")
        print(f"Average {reagent_col} during Low Yield periods: {low_yield_reagent_mean:.4f}")

# Module 5: Visualization & Animation

    def generate_visualizations(self, reagent_col, target_col):

        print("\nGenerating Visualizations...")
        
        # Add a mock 'Time_Block' column for animation purposes if 'date' isn't easily animatable
        self.df['Time_Block'] = np.repeat(np.arange(1, (len(self.df) // 100) + 2), 100)[:len(self.df)]

        # --- STATIC GRAPHS (Minimum 3) ---
        
        # 1. Static Histogram
        fig_hist = px.histogram(self.df, x=reagent_col, title=f'Distribution of {reagent_col}')
        fig_hist.write_html(f"{self.output_dir}/static_histogram.html")

        # 2. Static Scatter Plot
        fig_scatter = px.scatter(self.df, x=reagent_col, y=target_col, opacity=0.5,
                                 title=f'{reagent_col} vs {target_col}')
        fig_scatter.write_html(f"{self.output_dir}/static_scatter.html")

        # 3. Static Correlation Heatmap
        # Selecting only numeric columns for the heatmap
        numeric_df = self.df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()
        fig_heat = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                             title='System Variable Correlation Heatmap')
        fig_heat.write_html(f"{self.output_dir}/static_heatmap.html")

        # --- ANIMATED GRAPHS (Minimum 2) ---

        # 1. Animated Scatter (System behavior over time blocks)
        # Slicing the dataframe to a smaller size to prevent browser lag during animation rendering
        anim_df = self.df.iloc[::10].copy() 
        fig_anim_scatter = px.scatter(anim_df, x=reagent_col, y=target_col, 
                                      animation_frame="Time_Block", range_x=[anim_df[reagent_col].min(), anim_df[reagent_col].max()],
                                      range_y=[anim_df[target_col].min(), anim_df[target_col].max()],
                                      title=f'Animated System Behavior: {reagent_col} vs {target_col} over Time')
        fig_anim_scatter.write_html(f"{self.output_dir}/animated_scatter.html")

        # 2. Animated Histogram (Distribution shifts over time)
        fig_anim_hist = px.histogram(anim_df, x=target_col, animation_frame="Time_Block",
                                     range_x=[anim_df[target_col].min(), anim_df[target_col].max()],
                                     title=f'Animated Distribution Shift of {target_col}')
        fig_anim_hist.write_html(f"{self.output_dir}/animated_histogram.html")

        print("Visualizations saved to the outputs/ directory.")

if __name__ == "__main__":
    # --- Execution Block ---
    
    # Define paths
    RAW_DATA_PATH = "data/dataset_original.csv"
    CLEAN_DATA_PATH = "data/dataset_cleaned.csv"
    OUTPUT_DIRECTORY = "outputs"
    
    # Initialize Pipeline
    pipeline = FlotationDataProcessor(RAW_DATA_PATH, CLEAN_DATA_PATH, OUTPUT_DIRECTORY)
    
    # Execute Pipeline Steps
    if pipeline.ingest_and_clean_data():
        pipeline.apply_unique_filter()
        
        REAGENT = 'Amina Flow'          
        TARGET_OUTPUT = '% Iron Concentrate'  
        
        # Ensure the columns actually exist before running analytics
        if REAGENT in pipeline.df.columns and TARGET_OUTPUT in pipeline.df.columns:
            pipeline.compute_engineering_statistics(REAGENT, TARGET_OUTPUT)
            pipeline.generate_visualizations(REAGENT, TARGET_OUTPUT)
            print("\nPipeline execution completed successfully.")