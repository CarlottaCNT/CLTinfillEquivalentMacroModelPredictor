import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from ttkthemes import ThemedTk
import os
import sys
import time
from functools import wraps

def debounce(wait):
    def decorator(fn):
        last_call = [0]
        @wraps(fn)
        def wrapped(*args, **kwargs):
            now = time.time()
            if now - last_call[0] > wait:
                last_call[0] = now
                return fn(*args, **kwargs)
        return wrapped
    return decorator


# Helper function for resource paths
def resource_path(relative_path):
    """
    Get the absolute path to a resource, works for development and for PyInstaller.
    """
    base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)

# Load the model
try:
    model_path = resource_path("model16Var.pkl")
    with open(model_path, 'rb') as f:
        models = pickle.load(f)
except FileNotFoundError:
    print("Error: model16Var.pkl file not found. Please ensure the file is in the correct location.")
    sys.exit(1)
except Exception as e:
    print(f"An unexpected error occurred while loading the model: {e}")
    sys.exit(1)
    
theme = "breeze"

# Visual design tokens
COLORS = {
    "navy": "#102A43",
    "blue": "#176B87",
    "cyan": "#00A8A8",
    "orange": "#F59E0B",
    "coral": "#EF6C57",
    "canvas": "#F3F7FA",
    "paper": "#FFFFFF",
    "soft_blue": "#EAF5FA",
    "soft_orange": "#FFF4DF",
    "line": "#D8E4EB",
    "text": "#172A38",
    "muted": "#647784",
    "success": "#16876B",
}

DISPLAY_NAMES = {
    "L": "Panel length L",
    "H": "Panel height H",
    "Bc": "Column width Bc",
    "Hc": "Column depth Hc",
    "BbFactor": "Beam / column width",
    "HbFactor": "Span / beam depth",
    "CLT_thick": "CLT thickness",
    "rho_beamtop": "Top reinforcement ratio",
    "rho_beambotFactor": "Top / bottom reinforcement",
    "ni": "Axial-load ratio",
    "EleLoad": "Distributed load q",
    "rho_col": "Column reinforcement ratio",
    "fc": "Concrete strength fc",
    "Fy": "Steel yield strength fy",
    "n_screw_beam": "Beam screw count",
    "n_screw_col": "Column screw count",
}

    
# Original variable names
original_var_names = [
    'L', 'H', 'Bc', 'Hc', 'BbFactor', 'HbFactor', 'CLT_thick',
    'rho_beamtop', 'rho_beambotFactor', 'ni', 'EleLoad', 'rho_col',
    'fc', 'Fy', 'n_screw_beam', 'n_screw_col'
]

# Adjusted ranges so min < max
variable_ranges = {
    'L': (4000., 7000., 4000.),
    'H': (3000., 4200., 3000.),
    'Bc': (300., 700., 300.),
    'Hc': (300., 700., 300.),
    'BbFactor': (1., 2., 1),
    'HbFactor': (10., 15., 10),
    'CLT_thick': (60., 150., 60),
    'rho_beamtop': (0.01, 0.04, 0.01),
    'rho_beambotFactor': (1/3, 1, 1/3),
    'ni': (0.05, 0.20, 0.05),
    'EleLoad': (20, 50, 20),
    'rho_col': (0.04, 0.05, 0.045),
    'fc': (-25, -45, -25),
    'Fy': (350, 550, 350),
    'n_screw_beam': (30., 50., 30),
    'n_screw_col': (30., 50., 30)
}

latex_mapping = {
    'L': '$L$', 
    'H': '$H$', 
    'Bc': '$B_{c}$', 
    'Hc': '$H_{c}$', 
    'BbFactor': '$\\dfrac{B_{b}}{B_{c}}$', 
    'HbFactor': '$\\dfrac{L}{H_{b}}$', 
    'CLT_thick': '$T_{CLT}$', 
    'rho_beamtop': '$\\rho_{top}$', 
    'rho_beambotFactor': '$\\dfrac{\\rho_{top}}{\\rho_{bot}}$', 
    'ni': '$\\eta$', 
    'EleLoad': '$q$',  
    'rho_col': '$\\rho_{col}$',
    'fc': '$f_{c}$', 
    'Fy': '$f_{y}$', 
    'n_screw_beam': '$n_{screws,beam}$', 
    'n_screw_col': '$n_{screws,col}$'
}

class WallGUI:

#%% Interface main layout
    def __init__(self, master, original_var_names, models, theme="breeze"):
        if isinstance(master, ThemedTk):
            master.set_theme(theme)
        else:
            raise TypeError("master must be an instance of ThemedTk to use themed styles.")
        
        # Initialize basic attributes
        self.master = master
        self.master.title("Equivalent Macro-model Predictor")
        self.master.geometry("1440x920")
        self.master.minsize(1120, 760)
        self.master.resizable(True, True)
        self.master.configure(background=COLORS["canvas"])
        self.configure_styles()

        self.original_var_names = original_var_names
        self.models = models
        self.current_values = {var: 0 for var in original_var_names}  # Example values
        self.sliders = {}
        self.value_labels = {}
        self.predictions_labels = []

        # Setup main frames and widgets
        self.create_main_frames()
        self.create_canvas()
        self.create_plot()
        self.create_slider_frame()
        self.create_buttons()

        # Configure layout and grid weights
        self.setup_layout()

        # Initialize values and render GUI
        self.reset_parameters()
        self.update_drawing()
        self.master.bind("<Configure>", self.on_window_resize)
        self.set_status("Ready — adjust parameters or run a prediction.", "ready")

    def configure_styles(self):
        """Configure a colorful, consistent ttk design system."""
        style = ttk.Style(self.master)
        style.configure("App.TFrame", background=COLORS["canvas"])
        style.configure("Header.TFrame", background=COLORS["navy"])
        style.configure("HeaderTitle.TLabel", background=COLORS["navy"], foreground="white", font=("Segoe UI", 24, "bold"))
        style.configure("HeaderSubtitle.TLabel", background=COLORS["navy"], foreground="#C7DCE7", font=("Segoe UI", 10))
        style.configure("Card.TLabelframe", background=COLORS["paper"], bordercolor=COLORS["line"], relief="solid", borderwidth=1)
        style.configure("Card.TLabelframe.Label", background=COLORS["paper"], foreground=COLORS["navy"], font=("Segoe UI", 11, "bold"))
        style.configure("Card.TFrame", background=COLORS["paper"])
        style.configure("Parameter.TLabel", background=COLORS["paper"], foreground=COLORS["text"], font=("Segoe UI", 9, "bold"))
        style.configure("Value.TLabel", background=COLORS["soft_blue"], foreground=COLORS["blue"], font=("Consolas", 9, "bold"), padding=(8, 3), anchor="center")
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), foreground="white", background=COLORS["blue"], padding=(16, 10))
        style.map("Primary.TButton", background=[("active", COLORS["cyan"]), ("pressed", COLORS["navy"])], foreground=[("disabled", "#DDE7EC"), ("!disabled", "white")])
        style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"), foreground=COLORS["navy"], background=COLORS["soft_orange"], padding=(12, 9))
        style.map("Accent.TButton", background=[("active", "#FFE3A6")])
        style.configure("Secondary.TButton", font=("Segoe UI", 9, "bold"), foreground=COLORS["blue"], background=COLORS["paper"], padding=(12, 9))
        style.map("Secondary.TButton", background=[("active", COLORS["soft_blue"])])
        style.configure("Status.TLabel", background=COLORS["navy"], foreground="#DCEEF5", padding=(12, 7), font=("Segoe UI", 9))
        style.configure("Treeview", rowheight=28, font=("Segoe UI", 10), background=COLORS["paper"], fieldbackground=COLORS["paper"], foreground=COLORS["text"])
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"), background=COLORS["soft_blue"], foreground=COLORS["navy"])
        style.map("Treeview", background=[("selected", COLORS["blue"])], foreground=[("selected", "white")])
        style.configure("TScale", background=COLORS["paper"], troughcolor=COLORS["line"])

    def set_status(self, message, state="ready"):
        if hasattr(self, "status_label"):
            prefix = {"ready": "●", "working": "◆", "success": "✓", "error": "!"}.get(state, "●")
            self.status_label.config(text=f"  {prefix}  {message}")

    @debounce(0.12)
    def on_window_resize(self, _event=None):
        if hasattr(self, "canvas"):
            self.update_drawing()

    def create_main_frames(self):
        """Create the dashboard shell, header, content area and status bar."""
        self.main_frame = ttk.Frame(self.master, style="App.TFrame", padding=(16, 14, 16, 10))
        self.main_frame.pack(fill="both", expand=True)

        self.header_frame = ttk.Frame(self.main_frame, style="Header.TFrame", padding=(22, 16))
        self.header_frame.pack(fill="x", pady=(0, 14))
        ttk.Label(
            self.header_frame,
            text="Equivalent Macro-model Predictor",
            style="HeaderTitle.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            self.header_frame,
            text="Interactive structural design dashboard · geometry, prediction and export",
            style="HeaderSubtitle.TLabel",
        ).pack(anchor="w", pady=(3, 0))

        self.upper_frame = ttk.Frame(self.main_frame, style="App.TFrame")
        self.upper_frame.pack(fill="both", expand=True, pady=(0, 12))

        self.bottom_frame = ttk.Frame(self.main_frame, style="App.TFrame")
        self.bottom_frame.pack(fill="x")

        self.status_label = ttk.Label(self.main_frame, text="", style="Status.TLabel", anchor="w")
        self.status_label.pack(fill="x", pady=(10, 0))

    def create_canvas(self):
        """Create the canvas for wall visualization."""
        self.canvas_frame = ttk.Labelframe(self.upper_frame, text="  Structural geometry  ", padding=(12, 12), style="Card.TLabelframe")
        self.canvas_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.canvas = tk.Canvas(self.canvas_frame, width=560, height=420, highlightthickness=0, bg=COLORS["paper"])        
        self.canvas.pack(fill="both", expand=True)

    def create_plot(self):
        """Create the plot for force-displacement visualization."""
        self.plot_frame = ttk.Labelframe(self.upper_frame, text="  Predicted response  ", padding=(12, 12), style="Card.TLabelframe")
        self.plot_frame.grid(row=0, column=1, sticky="nsew")
        self.figure, self.ax = plt.subplots(figsize=(5, 4))
        self.plot_canvas = FigureCanvasTkAgg(self.figure, master=self.plot_frame)
        self.plot_widget = self.plot_canvas.get_tk_widget()
        self.plot_widget.pack(fill="both", expand=True)
        self.plot_widget.config(width=500, height=400)

    def create_buttons(self):
        """Create a clear action hierarchy for prediction and data management."""
        self.button_frame = ttk.Frame(self.bottom_frame, style="App.TFrame", padding=(0, 6, 0, 0))
        self.button_frame.grid(row=1, column=0, columnspan=2, sticky="ew")

        actions = [
            ("RUN PREDICTION", self.predict, "Primary.TButton", 0, 3),
            ("View outputs", self.visualize_parameters, "Accent.TButton", 1, 2),
            ("Edit values", self.open_set_variables_window, "Secondary.TButton", 2, 2),
            ("Export CSV", self.export_to_csv, "Secondary.TButton", 3, 2),
            ("Reset", self.reset_parameters, "Secondary.TButton", 4, 1),
        ]
        for text, command, style, column, weight in actions:
            self.button_frame.columnconfigure(column, weight=weight)
            ttk.Button(self.button_frame, text=text, command=command, style=style).grid(
                row=0, column=column, padx=(0 if column == 0 else 7, 0), pady=4, sticky="ew"
            )

    def setup_layout(self):
        """Configure layout and grid weights."""
        # Upper frame for canvas and plot
        self.upper_frame.columnconfigure(0, weight=1)
        self.upper_frame.columnconfigure(1, weight=1)
        self.upper_frame.rowconfigure(0, weight=1)

        # Bottom frame for sliders and buttons
        self.bottom_frame.columnconfigure(0, weight=1)
        self.bottom_frame.rowconfigure(0, weight=1)

#%% Functions for sliders    
    def create_slider_frame(self):
        """Create the slider frame for variable adjustments."""
        self.slider_frame = ttk.Labelframe(self.bottom_frame, text="  Design parameters  ", padding=(14, 12), style="Card.TLabelframe")
        self.slider_frame.grid(row=0, column=0, sticky="nsew", columnspan=2, pady=(0, 4))
        
        # Create sliders
        cols = 4
        for i, var in enumerate(self.original_var_names):
            row, col = divmod(i, cols)
            vmin, vmax, vdefault = variable_ranges[var]

            # Label for the variable
            lbl = ttk.Label(self.slider_frame, text=DISPLAY_NAMES.get(var, var), style="Parameter.TLabel")
            lbl.grid(row=row * 2, column=col * 3, padx=(10, 6), pady=(7, 4), sticky="w")

            # Slider
            slider_var = tk.DoubleVar(value=vdefault)
            slider = ttk.Scale(
                self.slider_frame,
                from_=vmin,
                to=vmax,
                variable=slider_var,
                orient=tk.HORIZONTAL,
                length=165,
                command=lambda val, var=var: self.on_slider_change(var, val)
            )
            slider.grid(row=row * 2, column=col * 3 + 1, padx=6, pady=(7, 10), sticky="ew")

            # Value label
            val_label = ttk.Label(self.slider_frame, text=f"{vdefault:.2f}", style="Value.TLabel", width=9)
            val_label.grid(row=row * 2, column=col * 3 + 2, padx=(4, 10), pady=(7, 10), sticky="ew")

            self.sliders[var] = slider
            self.value_labels[var] = val_label

        for grid_col in range(cols * 3):
            self.slider_frame.columnconfigure(grid_col, weight=1 if grid_col % 3 == 1 else 0)
            
    def snap_to_step(self, var, val, step, vmin, vmax):
        """
        Handle snapping for discrete sliders.
        """
        # Convert the raw slider value to a float
        current_value = float(val)
    
        if step:  # Discrete behavior
            # Snap to the nearest multiple of `step`
            snapped_value = round(current_value / step) * step
    
            # Clamp the snapped value within bounds
            snapped_value = max(vmin, min(snapped_value, vmax))
    
            # Update the slider and label with the snapped value
            self.sliders[var].set(snapped_value)
            self.value_labels[var].config(text=f"{snapped_value:.0f}")
            self.current_values[var] = snapped_value
        else:  # Continuous behavior
            # Simply update the label for continuous values
            self.value_labels[var].config(text=f"{current_value:.2f}")
            self.current_values[var] = current_value
    
        # Optionally update any dependent GUI elements
        self.update_drawing()

    @debounce(0.1)  # Limit updates to 10 per second
    def on_slider_change(self, var, val):
        self.value_labels[var].config(text=f"{float(val):.2f}")
        self.current_values[var] = float(val)
        self.update_drawing()
        
#%% Panel drawing    
    def update_drawing(self):
        self.canvas.delete("all")
        self.canvas.update()    
        # Get necessary slider values
        L_val = self.sliders['L'].get()
        H_val = self.sliders['H'].get()
        Hc_val = self.sliders['Hc'].get()  # Column thickness
        HbFactor_val = self.sliders['HbFactor'].get()
        n_screw_beam_val = int(self.sliders['n_screw_beam'].get())  # Ensure it's an integer
        n_screw_col_val = int(self.sliders['n_screw_col'].get())  # Ensure it's an integer
        Bc_val = self.sliders['Bc'].get()
        ni_val = self.sliders['ni'].get()
        fc_val = self.sliders['fc'].get()
        q_val = self.sliders['EleLoad'].get()    
        # Calculate axial load (N)
        N_val = (Bc_val * Hc_val * fc_val * ni_val) / 1000  # Axial load in kN
        # Compute Hb
        Hb_val = L_val / HbFactor_val          
        # Prevent division by zero for HbFactor
        if HbFactor_val == 0:
            HbFactor_val = 1  # Fallback to prevent crash
            
         
        # Default canvas dimensions if not yet updated
        canvas_width = self.canvas.winfo_width() 
        canvas_height = self.canvas.winfo_height() 
    
        # Calculate frame dimensions
        frame_width = L_val + 2 * Hc_val  # Includes columns on both sides
        frame_height = H_val + 2 * Hb_val  # Includes beams at top and bottom
    
        # Adaptive scaling to fit within 80% of the canvas size
        max_width_scale = 0.8 * canvas_width / frame_width
        max_height_scale = 0.6 * canvas_height / frame_height
        scale = min(max_width_scale, max_height_scale)  # Use the smaller scale
    
        # Calculate scaled frame dimensions
        frame_width_scaled = frame_width * scale
        frame_height_scaled = frame_height * scale
    
        # Add fixed margins (optional)
        margin_x = canvas_width *0.01
        margin_y = canvas_height *0.01
    
        # Center the frame within the canvas
        frame_x1 = (canvas_width - frame_width_scaled) / 2 + margin_x
        frame_y1 = (canvas_height - frame_height_scaled) / 2 + margin_y
        frame_x2 = frame_x1 + frame_width_scaled
        frame_y2 = frame_y1 + frame_height_scaled
    
        # Panel coordinates (centered, with columns and beams around)
        panel_x1 = frame_x1 + (Hc_val * scale)  # Shift by column thickness
        panel_y1 = frame_y1 + (Hb_val * scale)  # Shift by bottom beam thickness
        panel_x2 = panel_x1 + (L_val * scale)  # Add panel length
        panel_y2 = panel_y1 + (H_val * scale)  # Add panel height
    
        # Column coordinates
        # Left column
        left_col_x1 = frame_x1
        left_col_x2 = panel_x1
        left_col_y1 = frame_y1
        left_col_y2 = frame_y2
    
        # Right column
        right_col_x1 = panel_x2
        right_col_x2 = frame_x2
        right_col_y1 = frame_y1
        right_col_y2 = frame_y2
    
        # Beam coordinates
        # Bottom beam
        bottom_beam_x1 = frame_x1
        bottom_beam_x2 = frame_x2
        bottom_beam_y1 = frame_y1
        bottom_beam_y2 = panel_y1
    
        # Top beam
        top_beam_x1 = frame_x1
        top_beam_x2 = frame_x2
        top_beam_y1 = panel_y2
        top_beam_y2 = frame_y2

    
        # Draw panel (center)
        self.canvas.create_rectangle(panel_x1, panel_y1, panel_x2, panel_y2, fill="#F6D78B", outline="#D2A843", width=2)
    
        # Draw columns
        self.canvas.create_rectangle(left_col_x1, left_col_y1, left_col_x2, left_col_y2, fill="#DCE8EE", outline="#AFC3CE")
        self.canvas.create_rectangle(right_col_x1, right_col_y1, right_col_x2, right_col_y2, fill="#DCE8EE", outline="#AFC3CE")
    
        # Draw beams
        self.canvas.create_rectangle(bottom_beam_x1, bottom_beam_y1, bottom_beam_x2, bottom_beam_y2, fill="#DCE8EE", outline="#AFC3CE")
        self.canvas.create_rectangle(top_beam_x1, top_beam_y1, top_beam_x2, top_beam_y2, fill="#DCE8EE", outline="#AFC3CE")
        
        
        # Draw axial load arrows on columns
        for x in [frame_x1, frame_x2]:  # Left and right columns
            arrow_center_x = x + (Hc_val * scale / 2 if x == frame_x1 else -Hc_val * scale / 2)
            arrow_center_y = (frame_y1 + frame_y2) / 2
            self.canvas.create_line(
                arrow_center_x, frame_y1-30, arrow_center_x, frame_y1, arrow=tk.LAST, fill=COLORS["coral"]
            )
            self.canvas.create_text(
                arrow_center_x, frame_y1 - 40, text=f"N = {N_val:.2f} kN", fill=COLORS["coral"], font=("Arial", 10)
            )
        
        # Draw distributed load arrows along beams
        fixed_spacing = 200  # Fixed spacing in mm
        num_arrows = int(L_val / fixed_spacing)  # Dynamic number of arrows based on beam length
        
        # Adjust starting position to center the arrows within the beam's clear span
        clear_span_scaled = L_val * scale
        arrow_spacing_scaled = clear_span_scaled / (num_arrows + 1)
        start_x = frame_x1 + Hc_val * scale + arrow_spacing_scaled / 2
        
        for i in range(num_arrows):
            arrow_x = start_x + i * arrow_spacing_scaled
            arrow_y = frame_y1
            self.canvas.create_line(
                arrow_x, arrow_y - 30, arrow_x, arrow_y, arrow=tk.LAST, fill=COLORS["blue"]
            )
        
        # Annotate distributed load (q)
        self.canvas.create_text(
            (frame_x1 + frame_x2) / 2, frame_y1 - 50, text=f"q = {q_val:.2f} kN/m", fill=COLORS["blue"], font=("Arial", 10))


        # Add measurements
        # Horizontal dimension (Length, L)
        self.canvas.create_line(panel_x1, panel_y2 + 50, panel_x2, panel_y2 + 50, arrow=tk.BOTH, fill=COLORS["muted"])  # Dimension line
        self.canvas.create_text((panel_x1 + panel_x2) / 2, panel_y2 + 65, text=f"L = {L_val:.0f} mm", fill=COLORS["muted"], font=("Arial", 10))
        
        # Vertical dimension (Height, H)
        self.canvas.create_line(panel_x2 + 50, panel_y1, panel_x2 + 50, panel_y2, arrow=tk.BOTH, fill=COLORS["muted"])  # Dimension line
        self.canvas.create_text(panel_x2 + 65, (panel_y1 + panel_y2) / 2, text=f"H = {H_val:.0f} mm", fill=COLORS["muted"], angle=90, font=("Arial", 10))
        
        # Column width (Hc)
        self.canvas.create_line(frame_x1, panel_y2 + 50, panel_x1 + (Hc_val * scale), panel_y2 + 50, arrow=tk.BOTH, fill=COLORS["muted"])
        self.canvas.create_text(frame_x1 + (Hc_val * scale) / 2, panel_y2 + 65, text=f"Hc = {Hc_val:.0f} mm", fill=COLORS["muted"], font=("Arial", 10))
        
        # Beam height (Hb)
        self.canvas.create_line(panel_x2 + 50, frame_y1, panel_x2 + 50, frame_y1 + (Hb_val * scale), arrow=tk.BOTH, fill=COLORS["muted"])
        self.canvas.create_text(panel_x2 + 65, frame_y1 + (Hb_val * scale) / 2, text=f"Hb = {Hb_val:.0f} mm", fill=COLORS["muted"], angle=90,  font=("Arial", 10))

        
        
        # Redraw screws
        self.update_screw_positions(panel_x1, panel_x2, panel_y1, panel_y2, n_screw_beam_val, n_screw_col_val, scale)
           
    def update_screw_positions(self, x1, x2, y1, y2, n_screw_beam, n_screw_col, scale):
        """
        Updates screw positions for beams (horizontal) and columns (vertical).
        """
        # Place screws along beams (top and bottom)
        beam_screw_spacing = (x2 - x1) / (n_screw_beam + 1)  # Horizontal spacing
        for i in range(1, n_screw_beam + 1):
            screw_x = x1 + i * beam_screw_spacing
            # Top beam screws
            self.canvas.create_oval(screw_x - 2, y1 - 2, screw_x + 2, y1 + 2, fill=COLORS["cyan"], outline=COLORS["blue"])
            # Bottom beam screws
            self.canvas.create_oval(screw_x - 2, y2 - 2, screw_x + 2, y2 + 2, fill=COLORS["cyan"], outline=COLORS["blue"])
    
        # Place screws along columns (left and right)
        col_screw_spacing = (y2 - y1) / (n_screw_col + 1)  # Vertical spacing
        for i in range(1, n_screw_col + 1):
            screw_y = y1 + i * col_screw_spacing
            # Left column screws
            self.canvas.create_oval(x1 - 2, screw_y - 2, x1 + 2, screw_y + 2, fill=COLORS["cyan"], outline=COLORS["blue"])
            # Right column screws
            self.canvas.create_oval(x2 - 2, screw_y - 2, x2 + 2, screw_y + 2, fill=COLORS["cyan"], outline=COLORS["blue"])
    
    def update_plot(self, pts):
        self.ax.clear()
        self.figure.patch.set_facecolor(COLORS["paper"])
        self.ax.set_facecolor("#FBFDFE")
        u_vals = [0, pts[0], pts[2], pts[4], pts[6]]  # Displacement values
        f_vals = [0, pts[1]/1000, pts[3]/1000, pts[5]/1000, pts[7]/1000]  # Force values
    
        # Set global font to Times
        plt.rc('font', family='Times New Roman')
    
        # Plot the curve
        self.ax.plot(u_vals, f_vals, linestyle="-", color=COLORS["coral"], linewidth=2.6)
    
        # Annotate each point with its coordinates
        for u, f in zip(u_vals, f_vals):
            self.ax.scatter(u, f, color=COLORS["blue"], edgecolor="white", linewidth=0.8, zorder=5)  # Highlight the point
            self.ax.annotate(
                f"({u:.2f}, {f:.2f})",  # Format the coordinates
                (u, f),  # Point location
                textcoords="offset points",  # Offset for annotation
                xytext=(5, -10),  # Offset in pixels
                va='top', ha="right",  # Vertical and horizontal alignment
                fontsize=10,  # Font size for annotations
                color=COLORS["muted"]
            )
    
        # Configure axis labels and title
        self.ax.set_xlabel("Displacement (mm)", fontsize=12)
        self.ax.set_ylabel("Force (kN)", fontsize=12)
        self.ax.set_title("Predicted Force-Displacement Curve", fontsize=14)
    
        # Add grid to the plot
        self.ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.35)
        for spine_name in ('top', 'right'):
            self.ax.spines[spine_name].set_visible(False)
        for spine_name in ('left', 'bottom'):
            self.ax.spines[spine_name].set_color(COLORS['line'])
        self.ax.tick_params(colors=COLORS['muted'])
        self.figure.tight_layout()
    
        # Redraw the canvas to update the plot
        self.plot_canvas.draw()

        
#%% Prediction and parameters export
    def predict(self):
        self.set_status("Running model prediction...", "working")
        for lbl in self.predictions_labels:
            lbl.destroy()
        self.predictions_labels.clear()
    
        values = {var: self.sliders[var].get() for var in self.original_var_names}
        df_input = pd.DataFrame([values], columns=self.original_var_names)
    
        df_input.rename(columns=latex_mapping, inplace=True)
    
        df_input["$H_{b}$"] = df_input["$L$"] / df_input[r"$\dfrac{L}{H_{b}}$"]
        del df_input[r"$\dfrac{L}{H_{b}}$"]
    
        df_input["$B_{b}$"] = df_input["$B_{c}$"] * df_input[r"$\dfrac{B_{b}}{B_{c}}$"]
        del df_input[r"$\dfrac{B_{b}}{B_{c}}$"]
    
        df_input["$\\rho_{bot}$"] = df_input["$\\rho_{top}$"] * df_input[r"$\dfrac{\rho_{top}}{\rho_{bot}}$"]
        del df_input[r"$\dfrac{\rho_{top}}{\rho_{bot}}$"]
    
        df_input["$J_{b}$"] = ((df_input["$H_{b}$"])**3) * (df_input["$B_{b}$"]) / 12
        del df_input["$H_{b}$"], df_input["$B_{b}$"]
    
        df_input["$J_{c}$"] = ((df_input["$H_{c}$"])**3) * (df_input["$B_{c}$"]) / 12
        del df_input["$H_{c}$"], df_input["$B_{c}$"]
    
        df_input['$spacing_{screws,col}$'] = df_input['$H$'] / (df_input['$n_{screws,col}$'] + 1)
        del df_input['$n_{screws,col}$']
    
        df_input['$spacing_{screws,beam}$'] = df_input['$L$'] / (df_input['$n_{screws,beam}$'] + 1)
        del df_input['$n_{screws,beam}$']
    
        prediction = []
        for i, key in enumerate(self.models.keys()):
            pred = self.models[key].predict(df_input)
            prediction.append(pred[0])
    
        # Generate input matrix
        input_mat = prediction  # Assuming prediction contains K, fy, alpha, fres, mu
        if len(input_mat) >= 5:
            K = input_mat[0]
            fy = input_mat[1]
            alpha = input_mat[2]
            fres = input_mat[3]
            mu = input_mat[4]
    
            uy = fy / K
            fmax = fy
            umax = uy * mu
            ures = umax + ((fres - fmax) / (K * alpha))
            fu = fres
            uu = ures * 2
            pts = [uy, fy, umax, fmax, ures, fres, uu, fu]
    
            # Store predictions for visualization
            self.last_prediction_pts = pts
    
            # Update plot
            self.update_plot(pts)
            self.set_status("Prediction completed successfully.", "success")

            
    def visualize_parameters(self):
        # Call the predict method to calculate outputs
        self.predict()
    
        # Create a new window to display the predicted outputs
        output_window = tk.Toplevel(self.master)
        output_window.title("Predicted Output Parameters")
        output_window.geometry("680x470")
        output_window.configure(background=COLORS["canvas"])
    
        # Add a Treeview widget for better visualization
        tree = ttk.Treeview(output_window, columns=("Parameter", "Value"), show="headings", height=15)
        tree.pack(fill="both", expand=True, padx=10, pady=10)
    
        # Define the headings
        tree.heading("Parameter", text="Parameter")
        tree.heading("Value", text="Value")
    
        # Extract the predicted points from the plot update (pts array)
        parameters = ["uy [mm]", "fy [N]", "umax [mm]", "fmax [N]", "ures [mm]", "fres [N]", "uu [mm]", "fu [N]"]
        try:
            for i, param in enumerate(parameters):
                value = self.last_prediction_pts[i]  # Use the points stored during prediction
                tree.insert("", "end", values=(param, f"{value:.2f}"))
        except AttributeError:
            tree.insert("", "end", values=("Error", "No predictions available"))
    
        # Add a scrollbar for the Treeview
        scrollbar = ttk.Scrollbar(output_window, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
            
    def reset_parameters(self):
        for var, slider in self.sliders.items():
            vmin, vmax, vdefault = variable_ranges[var]
            print(f"Resetting {var} to default {vdefault}")
            self.current_values[var] = vdefault
            slider.set(vdefault)
            self.value_labels[var].config(text=f"{vdefault:.4f}")
        self.update_drawing()


    def export_to_csv(self):
        # Ensure predictions are available
        if not hasattr(self, 'last_prediction_pts'):
            messagebox.showerror("Export unavailable", "Run a prediction before exporting results.")
            return
    
        # Prepare data for export
        parameters = ["uy (Displacement)", "fy (Force)", "umax", "fmax", "ures", "fres", "uu", "fu"]
        data = {param: [self.last_prediction_pts[i]] for i, param in enumerate(parameters)}
    
        # Convert to DataFrame
        df = pd.DataFrame(data)
    
        # Prompt user for file save location
        file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
    
        if file_path:
            # Save DataFrame to CSV
            df.to_csv(file_path, index=False)
            messagebox.showinfo("Export complete", f"Predictions exported to:\n{file_path}")
            self.set_status("CSV export completed.", "success")
  
#%% Variables manual setting                                        
    def open_set_variables_window(self):
        """
        Opens a window to set custom values for variables.
        Fields are pre-filled with current slider values.
        """
        # Create a new window
        set_variables_window = tk.Toplevel(self.master)
        set_variables_window.title("Set Variables")
        set_variables_window.geometry("620x700")
        set_variables_window.configure(background=COLORS["canvas"])
        
        # Create a frame for the inputs
        frame = ttk.Frame(set_variables_window, padding=18, style="App.TFrame")
        frame.pack(fill="both", expand=True)
        
        # Dictionary to store entry widgets and their linked StringVars
        entries = {}
    
        # Iterate through variables and create input fields
        for row, var in enumerate(self.original_var_names):
            vmin, vmax, _ = variable_ranges[var]
            
            # Label for the variable
            lbl = ttk.Label(frame, text=f"{DISPLAY_NAMES.get(var, var)}  ·  {vmin:g}–{vmax:g}")
            lbl.grid(row=row, column=0, padx=5, pady=5, sticky="w")
            
            # Fetch the current value from the slider or central dictionary
            current_value = self.current_values[var]
    
            # Create and explicitly set the value of the StringVar
            var_value = tk.StringVar()
            var_value.set(f"{current_value:.4f}")  # Set initial value as a formatted string
            
            # Create the Entry widget and associate it with the StringVar
            entry = ttk.Entry(frame, textvariable=var_value)
            entry.grid(row=row, column=1, padx=5, pady=5, sticky="ew")
            
            # Store the variable name and its corresponding StringVar for later validation
            entries[var] = var_value
        
        # Update Model button
        update_button = ttk.Button(
            frame,
            text="APPLY VALUES",
            style="Primary.TButton",
            command=lambda: self.validate_and_update(entries, set_variables_window)
        )
        update_button.grid(row=len(self.original_var_names), column=0, columnspan=2, pady=10, sticky="ew")
 
    def validate_and_update(self, entries, window=None):
        """
        Validate user inputs, update current values, sliders, and refresh the GUI.
        """
        for var, var_entry in entries.items():
            try:
                # Retrieve value and validate
                value = float(var_entry.get())
                vmin, vmax, _ = variable_ranges[var]
                if not (vmin <= value <= vmax):
                    raise ValueError(f"{var} must be between {vmin} and {vmax}.")
                
                # Update the central values dictionary
                self.current_values[var] = value
            except ValueError as e:
                messagebox.showerror("Invalid input", f"Error updating {DISPLAY_NAMES.get(var, var)}: {e}")
                return  # Abort if there's an error
    
        # Apply updates to sliders and labels
        for var, value in self.current_values.items():
            self.sliders[var].set(value)  # Update slider position
            self.value_labels[var].config(text=f"{value:.4f}")  # Update displayed value
    
        # Close the window after successful update
        if window:
            window.destroy()
        
        # Refresh the GUI
        self.update_drawing()
        self.predict()
 
#%% run
if __name__ == "__main__":
    # Use ThemedTk with the desired theme
    root = ThemedTk()
    app = WallGUI(root, original_var_names, models, theme=theme)
    root.mainloop()
