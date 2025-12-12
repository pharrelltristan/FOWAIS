import customtkinter as ctk
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
from tkinter import messagebox
from pathlib import Path
from typing import List

# ================= CONFIGURATION =================
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("green")


DONATION_THRESHOLD_DAYS = 3
DISCOUNT_THRESHOLD_FACTOR = 1.6
URGENT_DISCOUNT_DAYS = 7 
URGENT_DISCOUNT_STOCK_FACTOR = 1.25 

# Define paths using pathlib
ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "fowais_brain.pkl"
SCALER_PATH = ARTIFACTS_DIR / "fowais_scaler.pkl"
DATA_PATH = ARTIFACTS_DIR / "supermarket_inventory.csv"

# ================= ITEM ADDITION POPUP CLASS =================
class AddItemToplevel(ctk.CTkToplevel):
    def __init__(self, master, add_item_callback):
        super().__init__(master)
        self.title("Add New Inventory Item")
        self.geometry("400x350")
        
        self.add_item_callback = add_item_callback

        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=2)

        # Labels and Entry Fields
        labels = [
            "Product Name:", 
            "Current Stock:", 
            "Expiry Date (YYYY-MM-DD):", 
            "Total Sales (Last Month):"
        ]
        
        self.entries = {}
        
        for i, text in enumerate(labels):
            ctk.CTkLabel(self, text=text, anchor="w").grid(row=i, column=0, padx=10, pady=5, sticky="w")
            
            entry = ctk.CTkEntry(self)
            entry.grid(row=i, column=1, padx=10, pady=5, sticky="ew")
            self.entries[text] = entry

        
        default_expiry = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")
        self.entries["Expiry Date (YYYY-MM-DD):"].insert(0, default_expiry)
        
        ctk.CTkButton(self, text="Add Item", command=self.submit_data).grid(
            row=len(labels), column=0, columnspan=2, padx=20, pady=20, sticky="ew"
        )
        
        self.after(10, self.lift)

    def submit_data(self):
        try:
            product_name = self.entries["Product Name:"].get()
            stock = int(self.entries["Current Stock:"].get())
            expiry_date_str = self.entries["Expiry Date (YYYY-MM-DD):"].get()
            
      
            datetime.strptime(expiry_date_str, "%Y-%m-%d")
            sales_monthly = int(self.entries["Total Sales (Last Month):"].get())

            if not product_name or stock < 0 or sales_monthly < 0:
                raise ValueError("All fields must be filled correctly.")

            new_item_data = {
                "product_name": product_name,
                "stock_current": stock,
                "expiry_date": expiry_date_str,
                "sales_monthly": sales_monthly,
            }
            
  
            self.add_item_callback(new_item_data)
            self.destroy() 
            
        except ValueError as e:
            messagebox.showerror("Input Error", f"Invalid data input. Please check types and format (e.g., Date format, integer values).\nDetails: {e}")
            
# ================= MAIN APPLICATION CLASS =================
class FowaisSystem(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        
        # --- 1. SETUP & LOADING ---
        self.title("FOWAIS - Food Waste Reduction Intelligent System")
        self.geometry("1300x600") 
        if not self._check_artifacts():
            self.destroy()
            return
        
        try:
            self.model = joblib.load(MODEL_PATH)
            self.scaler = joblib.load(SCALER_PATH)
            self.inventory_df = pd.read_csv(DATA_PATH)
            self._ensure_ai_columns() 
        except Exception as e:
            messagebox.showerror("Load Error", f"Failed to load system components:\n{e}")
            self.destroy()
            return

        # --- 2. UI LAYOUT ---
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.add_item_window = None 

        self._build_sidebar()
        self._build_main_frame()

        self.refresh_table()

    def _ensure_ai_columns(self):
        required_ai_columns = ['sales_monthly'] 
        
        for col in required_ai_columns:
              if col not in self.inventory_df.columns:
                self.inventory_df[col] = 0

        legacy_cols = ['sales_w1', 'sales_w2', 'sales_w3', 'is_holiday_next_week']
        for col in legacy_cols:
              if col not in self.inventory_df.columns:
                  self.inventory_df[col] = 0 

        # Kolom hasil prediksi
        result_cols = ['predicted_demand', 'action_status']
        for col in result_cols:
              if col not in self.inventory_df.columns:
                  self.inventory_df[col] = 'Wait'
                  
        if 'id' not in self.inventory_df.columns:
            self.inventory_df['id'] = range(1, len(self.inventory_df) + 1)


    def _build_sidebar(self) -> None:
        self.sidebar = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        
        ctk.CTkLabel(self.sidebar, text="FOWAIS\nDashboard", 
                     font=ctk.CTkFont(size=20, weight="bold")).grid(row=0, column=0, padx=20, pady=(20, 10))
        
        self.btn_add_item = ctk.CTkButton(self.sidebar, text="➕ Add New Item", command=self.open_add_item_window)
        self.btn_add_item.grid(row=1, column=0, padx=20, pady=10)

        self.btn_scan = ctk.CTkButton(self.sidebar, text="Scan Inventory (IoT)", command=self.refresh_table)
        self.btn_scan.grid(row=2, column=0, padx=20, pady=10)

        self.btn_predict = ctk.CTkButton(self.sidebar, text="Run AI Forecast", 
                                             fg_color="#3B8ED0", command=self.run_ai_prediction)
        self.btn_predict.grid(row=3, column=0, padx=20, pady=10)

        self.btn_donate = ctk.CTkButton(self.sidebar, text="Auto-Route Donations", 
                                             fg_color="#E04F5F", hover_color="#C0392B", 
                                             command=self.process_donations)
        self.btn_donate.grid(row=4, column=0, padx=20, pady=10)

    def open_add_item_window(self) -> None:
        if self.add_item_window is None or not self.add_item_window.winfo_exists():
            self.add_item_window = AddItemToplevel(self, self.add_new_item) 
        else:
            self.add_item_window.focus() 

    def add_new_item(self, data: dict) -> None:
        if self.inventory_df.empty:
            new_id = 1
        else:
            new_id = self.inventory_df['id'].max() + 1
            
        data['id'] = new_id
        
        # Tambahkan kolom default
        data['sales_w1'] = 0 
        data['sales_w2'] = 0
        data['sales_w3'] = 0
        data['is_holiday_next_week'] = 0
        data['predicted_demand'] = 'Wait'
        data['action_status'] = 'Wait'

        df_cols = ['id', 'product_name', 'stock_current', 'expiry_date', 'sales_monthly', 
                   'sales_w1', 'sales_w2', 'sales_w3', 'is_holiday_next_week', 
                   'predicted_demand', 'action_status'] 
        
        new_row = pd.DataFrame([data], columns=df_cols)
        
        self.inventory_df = pd.concat([self.inventory_df, new_row], ignore_index=True)
        self.inventory_df.to_csv(DATA_PATH, index=False) 
        
        messagebox.showinfo("Success", f"Item '{data['product_name']}' (ID: {new_id}) added successfully and saved to CSV.")
        self.refresh_table() 

    def delete_item(self, item_id: int) -> None:
        if messagebox.askyesno("Confirm Delete", f"Are you sure you want to delete item ID {item_id}?"):
            self.inventory_df = self.inventory_df[self.inventory_df['id'] != item_id]
            self.inventory_df.to_csv(DATA_PATH, index=False)
            
            messagebox.showinfo("Success", f"Item ID {item_id} deleted successfully.")
            self.refresh_table()


    def _check_artifacts(self) -> bool:
        """Ensures all necessary files exist."""
        missing = []
        if not MODEL_PATH.exists(): missing.append(str(MODEL_PATH))
        if not SCALER_PATH.exists(): missing.append(str(SCALER_PATH))
        
        if not DATA_PATH.exists(): 
             try:
                 df_cols = ['id', 'product_name', 'stock_current', 'expiry_date', 'sales_monthly',
                            'sales_w1', 'sales_w2', 'sales_w3', 'is_holiday_next_week',
                            'predicted_demand', 'action_status']
                 pd.DataFrame(columns=df_cols).to_csv(DATA_PATH, index=False)
                 messagebox.showwarning("Data Warning", f"Data file {DATA_PATH.name} not found. A new empty one has been created.")
             except Exception as e:
                 messagebox.showerror("Error", f"Could not create data file. Details: {e}")
                 missing.append(str(DATA_PATH))
        
        if missing:
            msg = "Missing required files:\n" + "\n".join(missing) + "\n\nPlease ensure model and scaler files are present."
            messagebox.showerror("Configuration Error", msg)
            return False
        return True

    def _build_main_frame(self) -> None:
        self.main_frame = ctk.CTkScrollableFrame(self, label_text="Real-Time Inventory Status")
        self.main_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.main_frame.grid_columnconfigure(0, weight=1) 

    def refresh_table(self) -> None:
        for widget in self.main_frame.winfo_children():
            widget.destroy()

        headers = ["Product", "Stock", "Expiry", "Days Left", "Sales Monthly", "AI Forecast", "System Action", "Action"]
        
        for i in range(len(headers)):
            self.main_frame.grid_columnconfigure(i, weight=1 if i == 0 else 0) 
        
        # Add Headers
        for idx, h in enumerate(headers):
            ctk.CTkLabel(self.main_frame, text=h, font=ctk.CTkFont(weight="bold")).grid(row=0, column=idx, padx=10, pady=5, sticky="w")

        today = datetime.now()
        
        # Ensure result columns exist
        self.inventory_df['predicted_demand'] = self.inventory_df.get('predicted_demand', '---')
        self.inventory_df['action_status'] = self.inventory_df.get('action_status', 'Wait')
        self.inventory_df['sales_monthly'] = self.inventory_df.get('sales_monthly', 0)
        
        for idx, row in self.inventory_df.iterrows():
            r = idx + 1
            
            try:
                exp_date = datetime.strptime(row['expiry_date'], "%Y-%m-%d")
                days_left = (exp_date - today).days
            except ValueError:
                days_left = 0
                
            day_color = "white"
            if days_left < 0: 
                day_color = "#E04F5F" 
            elif days_left <= DONATION_THRESHOLD_DAYS: 
                day_color = "#E67E22" 
            
            # Kolom Data
            ctk.CTkLabel(self.main_frame, text=str(row['product_name'])).grid(row=r, column=0, padx=10, pady=2, sticky="w")
            ctk.CTkLabel(self.main_frame, text=str(row['stock_current'])).grid(row=r, column=1, padx=10, pady=2, sticky="w")
            ctk.CTkLabel(self.main_frame, text=str(row['expiry_date'])).grid(row=r, column=2, padx=10, pady=2, sticky="w")
            ctk.CTkLabel(self.main_frame, text=f"{days_left} days", text_color=day_color).grid(row=r, column=3, padx=10, pady=2, sticky="w")
            
            # Kolom Sales Monthly
            ctk.CTkLabel(self.main_frame, text=str(row['sales_monthly']), text_color="#64B5F6").grid(row=r, column=4, padx=10, pady=2, sticky="w")
            
            ai_val = row['predicted_demand']
            action = row['action_status']
            
            action_color = "white"
            if action == "AUTO-DONATE": action_color = "#E67E22"
            elif action == "DISPOSE": action_color = "#E04F5F"
            elif action == "DISCOUNT (Urgent Sale)": action_color = "#F4D03F" # Kuning Emas
            elif action == "DISCOUNT (Overstock)": action_color = "#ffee58" # Kuning muda
            elif action == "OPTIMAL": action_color = "#66bb6a" # Hijau

            ctk.CTkLabel(self.main_frame, text=str(ai_val), text_color="#3B8ED0").grid(row=r, column=5, padx=10, pady=2, sticky="w")
            ctk.CTkLabel(self.main_frame, text=str(action), text_color=action_color, 
                         font=ctk.CTkFont(weight="bold")).grid(row=r, column=6, padx=10, pady=2, sticky="w")
                         
            # Tombol Delete
            item_id = row['id']
            ctk.CTkButton(self.main_frame, text="🗑️ Delete", fg_color="#C0392B", hover_color="#9B3A2C", 
                          command=lambda item_id=item_id: self.delete_item(item_id)).grid(row=r, column=7, padx=10, pady=2)


    def run_ai_prediction(self) -> None:
        global DONATION_THRESHOLD_DAYS, DISCOUNT_THRESHOLD_FACTOR, URGENT_DISCOUNT_DAYS, URGENT_DISCOUNT_STOCK_FACTOR
        
        input_cols = ['sales_monthly'] 
        data_to_predict_df = self.inventory_df.dropna(subset=input_cols).copy()
        
        if data_to_predict_df.empty:
            messagebox.showwarning("AI Warning", "No complete data (sales_monthly) to run prediction.")
            return

        data_to_predict = data_to_predict_df[input_cols].values.astype(float)
        
        try:
              data_scaled = self.scaler.transform(data_to_predict)
              predictions = self.model.predict(data_scaled)
        except ValueError as e:
            messagebox.showerror("AI Error", f"Model/Scaler input mismatch. Ensure the loaded model/scaler was trained with a SINGLE feature ('sales_monthly'). Details: {e}")
            return
        
        today = datetime.now()
        
        self.inventory_df['predicted_demand'] = 'Wait'
        self.inventory_df['action_status'] = 'Wait'

        for i, pred_val in enumerate(predictions):
            demand = int(max(0, pred_val))
            
            original_index = data_to_predict_df.index[i]
            row = self.inventory_df.loc[original_index]
            
            try:
                exp_date = datetime.strptime(row['expiry_date'], "%Y-%m-%d")
            except ValueError:
                self.inventory_df.loc[original_index, 'predicted_demand'] = demand
                self.inventory_df.loc[original_index, 'action_status'] = "Error Date"
                continue 

            days_left = (exp_date - today).days
            stock = row['stock_current']
            
            # HITUNG ESTIMASI DEMAND MINGGUAN
            weekly_demand = demand / 4.0 if demand > 0 else 1.0
            
            action_status = ""
            
            if days_left < 0:
                action_status = "DISPOSE"
                
            elif days_left <= DONATION_THRESHOLD_DAYS:
                action_status = "AUTO-DONATE"
                
            elif days_left <= URGENT_DISCOUNT_DAYS and stock > (weekly_demand * URGENT_DISCOUNT_STOCK_FACTOR):
                action_status = "DISCOUNT (Urgent Sale)"
                
            
            elif stock > (demand * DISCOUNT_THRESHOLD_FACTOR):
                action_status = "DISCOUNT (Overstock)"
                
            else:
                action_status = "OPTIMAL"
            
            # Update DataFrame utama
            self.inventory_df.loc[original_index, 'predicted_demand'] = demand
            self.inventory_df.loc[original_index, 'action_status'] = action_status
            
        self.inventory_df['predicted_demand'] = self.inventory_df['predicted_demand'].replace('Wait', '---')
        self.inventory_df['action_status'] = self.inventory_df['action_status'].replace('Wait', '---')
        
        self.refresh_table()
        messagebox.showinfo("FOWAIS AI", "Demand forecasted successfully!")

    def process_donations(self) -> None:
        if 'action_status' not in self.inventory_df.columns:
            messagebox.showwarning("System", "Run AI Forecast first.")
            return

        donations = self.inventory_df[self.inventory_df['action_status'] == "AUTO-DONATE"]
        
        if donations.empty:
            messagebox.showinfo("Donation System", "No critical items found for donation.")
        else:
            items_list = [f"- {r['product_name']} ({r['stock_current']} units) (ID: {r['id']})" for _, r in donations.iterrows()]
            items_str = "\n".join(items_list)
            messagebox.showinfo("Donation Dispatched", 
                                 f"The following items have been routed to 'Panti Asuhan':\n\n{items_str}")

if __name__ == "__main__":
    app = FowaisSystem()
    app.mainloop()