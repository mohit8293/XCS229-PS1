import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the CSV data
def plot_csv_data(csv_file):
    # Read the CSV file
    data = pd.read_csv(csv_file)
    
    # Extract the columns
    y = data['y']
    x0 = data['x0']
    x1 = data['x1']
    
    # Create a figure with 3 subplots
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: Scatter plot of x0 vs x1, colored by y
    scatter = axs[0].scatter(x0, x1, c=y, cmap='viridis', s=50, alpha=0.8)
    axs[0].set_xlabel('x0')
    axs[0].set_ylabel('x1')
    axs[0].set_title('Data Points (x0 vs x1, colored by y)')
    axs[0].grid(True, linestyle='--', alpha=0.7)
    plt.colorbar(scatter, ax=axs[0], label='y value')
    
    # Plot 2: Scatter plot of x0 vs y
    axs[1].scatter(x0, y, c=y, cmap='viridis', s=50, alpha=0.8)
    axs[1].set_xlabel('x0')
    axs[1].set_ylabel('y')
    axs[1].set_title('x0 vs y')
    axs[1].grid(True, linestyle='--', alpha=0.7)
    
    # Plot 3: Scatter plot of x1 vs y
    axs[2].scatter(x1, y, c=y, cmap='viridis', s=50, alpha=0.8)
    axs[2].set_xlabel('x1')
    axs[2].set_ylabel('y')
    axs[2].set_title('x1 vs y')
    axs[2].grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('data_visualization.png', dpi=300)
    plt.show()
    
    # Create a 3D plot for additional visualization
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot the points in 3D
    scatter = ax.scatter(x0, x1, y, c=y, cmap='viridis', s=50, alpha=0.8)
    
    ax.set_xlabel('x0')
    ax.set_ylabel('x1')
    ax.set_zlabel('y')
    ax.set_title('3D Visualization of Data')
    
    plt.colorbar(scatter, ax=ax, label='y value')
    plt.tight_layout()
    plt.savefig('data_visualization_3d.png', dpi=300)
    plt.show()
    
    # For binary classification data, create decision boundary visualization
    if set(y) == {0, 1} or set(y) == {0.0, 1.0}:
        print("Detected binary classification data. Plotting decision boundary visualization...")
        
        # Create a mesh grid
        h = 0.02  # step size in the mesh
        x0_min, x0_max = x0.min() - 0.1, x0.max() + 0.1
        x1_min, x1_max = x1.min() - 0.1, x1.max() + 0.1
        xx0, xx1 = np.meshgrid(np.arange(x0_min, x0_max, h),
                               np.arange(x1_min, x1_max, h))
        
        # Plot the data points
        plt.figure(figsize=(10, 8))
        plt.scatter(x0[y == 0], x1[y == 0], color='blue', label='Class 0', alpha=0.8, edgecolors='k')
        plt.scatter(x0[y == 1], x1[y == 1], color='red', label='Class 1', alpha=0.8, edgecolors='k')
        
        plt.xlabel('x0')
        plt.ylabel('x1')
        plt.title('Binary Classification Data')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig('binary_classification_data.png', dpi=300)
        plt.show()

# Sample usage:
plot_csv_data('ds1_a.csv')
plot_csv_data('ds1_b.csv')

# If you want to test with a small sample of data directly from the code:
def create_and_plot_sample_data():
    # Create a sample DataFrame from the data you provided
    data = pd.DataFrame({
        'y': [0.0, 1.0, 0.0, 0.0],
        'x0': [0.6012660321346645, 0.8717253403947561, 0.3725479744663406, 0.013576643104442399],
        'x1': [0.1650910586864833, 0.5273606284195629, 0.4466090687037850, 0.0513577896439381]
    })
    
    # Save to CSV
    data.to_csv('sample_data.csv', index=False)
    
    # Plot the data
    plot_csv_data('sample_data.csv')

# Uncomment the line below to use the sample data
#create_and_plot_sample_data()
