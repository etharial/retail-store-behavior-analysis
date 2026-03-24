import os
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

store_options = ['Supermarket', 'Hypermarket', 'Convenience']
cat_options = ['Staples', 'Snacks', 'Beverages', 'Personal', 'Household', 'Bakery', 'Canned']
pay_options = ['Cash', 'Credit Card', 'E-Wallet', 'GCash']
day_options = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']


def create_synthetic_df(N=1500):
    np.random.seed(42)
    qty = np.random.randint(1, 51, size=N)
    unit_price = np.random.uniform(20, 500, size=N).round(2)
    discount = np.random.choice([0, 5, 10, 15, 20, 25], size=N)
    month = np.random.randint(1, 13, size=N)
    is_weekend = np.random.choice([0, 1], size=N, p=[0.71, 0.29])
    store_type = np.random.choice(store_options, size=N, p=[0.5, 0.3, 0.2])
    product_cat = np.random.choice(cat_options, size=N)
    customer_type = np.random.choice(['Member', 'Normal'], size=N, p=[0.65, 0.35])
    gender = np.random.choice(['Male', 'Female'], size=N, p=[0.47, 0.53])
    payment = np.random.choice(pay_options, size=N)
    day_of_week = np.random.choice(day_options, size=N)

    subtotal = qty * unit_price * (1 - discount / 100)
    disc_amt = qty * unit_price * discount / 100
    tax = subtotal * 0.12
    sales_amount = subtotal + tax

    threshold = np.percentile(sales_amount, 75)
    high_sale = (sales_amount >= threshold).astype(int)

    df = pd.DataFrame({
        'qty': qty,
        'unit_price': unit_price,
        'discount': discount,
        'month': month,
        'is_weekend': is_weekend,
        'store_type': store_type,
        'product_cat': product_cat,
        'customer_type': customer_type,
        'gender': gender,
        'payment': payment,
        'day_of_week': day_of_week,
        'disc_amt': disc_amt,
        'subtotal': subtotal,
        'tax': tax,
        'sales_amount': sales_amount,
        'high_sale': high_sale
    })
    return df


def load_data_or_synthetic():
    # Prefer dataset located next to this script, then current working directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    filenames = ['customer_shopping_behavior.csv', 'retail_store_data.csv']
    candidate_paths = []
    for fn in filenames:
        candidate_paths.append(os.path.join(base_dir, fn))
        candidate_paths.append(os.path.join(os.getcwd(), fn))
        candidate_paths.append(fn)

    expected_cols = set(['qty','unit_price','discount','month','is_weekend','store_type','product_cat','customer_type','gender','payment','day_of_week'])

    def try_map_columns(df, source_path):
        # Try to map common alternative column names to the expected schema
        colmap = {c.lower(): c for c in df.columns}

        def find(*names):
            for n in names:
                if n.lower() in colmap:
                    return colmap[n.lower()]
            return None

        mapped = pd.DataFrame()

        # qty: prefer explicit, else Previous Purchases, else default 1
        qty_col = find('qty', 'quantity', 'previous purchases', 'previous_purchases')
        if qty_col:
            mapped['qty'] = pd.to_numeric(df[qty_col], errors='coerce').fillna(1).astype(int)
        else:
            mapped['qty'] = 1

        # unit_price: look for purchase amount columns
        price_col = find('unit_price', 'purchase amount (usd)', 'purchase amount', 'purchase_amount', 'purchase_amount_usd')
        if price_col:
            mapped['unit_price'] = pd.to_numeric(df[price_col], errors='coerce').fillna(df[price_col].median())
        else:
            mapped['unit_price'] = 0.0

        # discount: if numeric column exists use it, else map Yes/No to 10/0
        disc_col = find('discount', 'discount applied', 'discount_applied')
        if disc_col:
            vals = df[disc_col]
            if pd.api.types.is_numeric_dtype(vals):
                mapped['discount'] = pd.to_numeric(vals, errors='coerce').fillna(0)
            else:
                mapped['discount'] = vals.map(lambda v: 10 if str(v).strip().lower() in ('yes','y','true','1') else 0)
        else:
            mapped['discount'] = 0

        # month: try to extract from a date-like column or map from Season
        month_col = find('month')
        season_col = find('season')
        if month_col:
            mapped['month'] = pd.to_numeric(df[month_col], errors='coerce').fillna(1).astype(int)
        elif season_col:
            season_map = {'winter':1, 'spring':4, 'summer':7, 'fall':10, 'autumn':10}
            mapped['month'] = df[season_col].astype(str).str.lower().map(season_map).fillna(1).astype(int)
        else:
            mapped['month'] = 1

        # is_weekend: default 0 (can't infer)
        mapped['is_weekend'] = 0

        # store_type: try Location or default to Supermarket
        store_col = find('store_type', 'location')
        if store_col:
            mapped['store_type'] = df[store_col].astype(str)
        else:
            mapped['store_type'] = 'Supermarket'

        # product_cat: Category or Item Purchased
        prod_col = find('product_cat', 'category', 'item purchased')
        if prod_col:
            mapped['product_cat'] = df[prod_col].astype(str)
        else:
            mapped['product_cat'] = 'Misc'

        # customer_type: Subscription Status -> Member/Normal
        cust_col = find('customer_type', 'subscription status')
        if cust_col:
            mapped['customer_type'] = df[cust_col].astype(str).map(lambda v: 'Member' if str(v).strip().lower() in ('yes','member','subscribed','true') else 'Normal')
        else:
            mapped['customer_type'] = 'Normal'

        # gender
        gcol = find('gender')
        mapped['gender'] = df[gcol].astype(str) if gcol else 'Male'

        # payment
        pay_col = find('payment', 'payment method')
        mapped['payment'] = df[pay_col].astype(str) if pay_col else 'Cash'

        # day_of_week: default Monday
        mapped['day_of_week'] = 'Monday'

        # additional numeric fields
        # disc_amt, subtotal, tax, sales_amount, high_sale: compute where possible
        mapped['disc_amt'] = mapped['qty'] * mapped['unit_price'] * (mapped['discount'] / 100)
        mapped['subtotal'] = mapped['qty'] * mapped['unit_price'] * (1 - mapped['discount'] / 100)
        mapped['tax'] = mapped['subtotal'] * 0.12
        mapped['sales_amount'] = mapped['subtotal'] + mapped['tax']
        threshold = np.percentile(mapped['sales_amount'].values, 75)
        mapped['high_sale'] = (mapped['sales_amount'] >= threshold).astype(int)

        print(f'Loaded dataset from {source_path} with automatic column mapping. Review mappings if results look odd.')
        return mapped

    for p in candidate_paths:
        if os.path.exists(p):
            try:
                df = pd.read_csv(p)
                # if dataset already contains expected columns, return it
                if expected_cols.issubset(set(df.columns)):
                    print(f'Loaded dataset from {p}')
                    return df
                # else try to map
                mapped = try_map_columns(df, p)
                return mapped
            except Exception as ex:
                raise RuntimeError(f'Failed to load dataset from {p}: {ex}')

    # No dataset found in candidate locations — fail loudly (user requested no synthetic)
    raise FileNotFoundError(
        'No dataset found. Place customer_shopping_behavior.csv (or retail_store_data.csv) in the same folder as retail_app.py.'
    )


df = load_data_or_synthetic()

# Ensure numeric columns contain no NaN and have sensible defaults
df['qty'] = pd.to_numeric(df.get('qty', 1), errors='coerce').fillna(1).astype(int)
df['unit_price'] = pd.to_numeric(df.get('unit_price', 0.0), errors='coerce').fillna(0.0)
df['discount'] = pd.to_numeric(df.get('discount', 0), errors='coerce').fillna(0)
df['month'] = pd.to_numeric(df.get('month', 1), errors='coerce').fillna(1).astype(int)
df['is_weekend'] = pd.to_numeric(df.get('is_weekend', 0), errors='coerce').fillna(0).astype(int)

# Fill categorical defaults
df['store_type'] = df.get('store_type', pd.Series(['Supermarket'] * len(df))).fillna('Supermarket')
df['product_cat'] = df.get('product_cat', pd.Series(['Misc'] * len(df))).fillna('Misc')
df['customer_type'] = df.get('customer_type', pd.Series(['Normal'] * len(df))).fillna('Normal')
df['gender'] = df.get('gender', pd.Series(['Male'] * len(df))).fillna('Male')
df['payment'] = df.get('payment', pd.Series(['Cash'] * len(df))).fillna('Cash')
df['day_of_week'] = df.get('day_of_week', pd.Series(['Monday'] * len(df))).fillna('Monday')

# map categorical variables to indexes with safe fallback (unknown -> 0)
store_enc = df['store_type'].map({v: i for i, v in enumerate(store_options)}).fillna(0).astype(int)
cat_enc = df['product_cat'].map({v: i for i, v in enumerate(cat_options)}).fillna(0).astype(int)
cust_enc = df['customer_type'].map({'Member': 0, 'Normal': 1}).fillna(1).astype(int)
gender_enc = df['gender'].map({'Male': 0, 'Female': 1}).fillna(0).astype(int)
pay_enc = df['payment'].map({v: i for i, v in enumerate(pay_options)}).fillna(0).astype(int)
day_enc = df['day_of_week'].map({v: i for i, v in enumerate(day_options)}).fillna(0).astype(int)

X = np.column_stack([
    df['qty'].astype(float),
    df['unit_price'].astype(float),
    df['discount'].astype(float),
    df['disc_amt'].astype(float),
    df['subtotal'].astype(float),
    df['tax'].astype(float),
    df['month'].astype(float),
    df['is_weekend'].astype(float),
    store_enc.astype(float),
    cat_enc.astype(float),
    cust_enc.astype(float),
    gender_enc.astype(float),
    pay_enc.astype(float),
    day_enc.astype(float)
])
y_reg = pd.to_numeric(df['sales_amount'], errors='coerce').fillna(df['sales_amount'].median()).values
y_clf = pd.to_numeric(df['high_sale'], errors='coerce').fillna(0).astype(int).values

# scale features and train on scaled data
scaler = StandardScaler().fit(X)
X_scaled = scaler.transform(X)

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_scaled, y_reg, test_size=0.2, random_state=42)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_scaled, y_clf, test_size=0.2, random_state=42)

lr_model = LinearRegression()
lr_model.fit(X_train_r, y_train_r)

# Increase max_iter and train classifiers on scaled features to help convergence
log_model = LogisticRegression(max_iter=2000)
log_model.fit(X_train_c, y_train_c)

dt_model = DecisionTreeClassifier(max_depth=6, random_state=42)
dt_model.fit(X_train_c, y_train_c)

rf_model = RandomForestClassifier(n_estimators=100, max_depth=7, random_state=42)
rf_model.fit(X_train_c, y_train_c)

nn_model = MLPClassifier(hidden_layer_sizes=(30, 20), max_iter=400, random_state=42)
nn_model.fit(X_train_c, y_train_c)

# ── UI and predictions

def predict_all():
    try:
        qty_v = float(entry_qty.get())
        unit_price_v = float(entry_price.get())
        discount_v = float(entry_discount.get())
        month_v = int(entry_month.get())
        if month_v < 1 or month_v > 12:
            raise ValueError('Month should be 1-12')
        is_weekend_v = int(var_weekend.get())

        store_enc_v = store_options.index(combo_store.get())
        cat_enc_v = cat_options.index(combo_cat.get())
        cust_enc_v = ['Member', 'Normal'].index(combo_cust.get())
        gender_enc_v = ['Male', 'Female'].index(combo_gender.get())
        pay_enc_v = pay_options.index(combo_pay.get())
        day_enc_v = day_options.index(combo_day.get())

        subtotal_v = qty_v * unit_price_v * (1 - discount_v / 100)
        disc_amt_v = qty_v * unit_price_v * discount_v / 100
        tax_v = subtotal_v * 0.12

        features = np.array([[
            qty_v, unit_price_v, discount_v,
            disc_amt_v, subtotal_v, tax_v,
            month_v, is_weekend_v,
            store_enc_v, cat_enc_v, cust_enc_v,
            gender_enc_v, pay_enc_v, day_enc_v
        ]])

        features_scaled = scaler.transform(features)

        sales_pred = lr_model.predict(features)[0]
        log_pred = 'HIGH Sale' if log_model.predict(features)[0] == 1 else 'LOW Sale'
        dt_pred = 'HIGH Sale' if dt_model.predict(features)[0] == 1 else 'LOW Sale'
        rf_pred = 'HIGH Sale' if rf_model.predict(features)[0] == 1 else 'LOW Sale'
        nn_raw = nn_model.predict_proba(features_scaled)[0][1]
        nn_pred = 'HIGH Sale' if nn_raw >= 0.5 else 'LOW Sale'

        lbl_lr.config(text=f'PHP {sales_pred:,.2f}')
        lbl_log.config(text=log_pred)
        lbl_dt.config(text=dt_pred)
        lbl_rf.config(text=rf_pred)
        lbl_nn.config(text=f'{nn_pred} ({nn_raw:.0%})')

    except Exception as e:
        messagebox.showerror('Input Error', str(e))

# ── Build the window ──
root = tk.Tk()
root.title('Retail Intelligence System')
root.geometry('800x700')
root.configure(bg='#F8FAFC')  # Light gray background
root.resizable(True, True)

# Modern font
modern_font = ('Segoe UI', 10)
bold_font = ('Segoe UI', 12, 'bold')
title_font = ('Segoe UI', 16, 'bold')

# Title bar
title_frame = tk.Frame(root, bg='#1E293B', height=60)
title_frame.pack(fill='x', pady=(0, 20))
title_frame.pack_propagate(False)

tk.Label(title_frame, text='Retail Intelligence System',
         font=title_font, fg='white', bg='#1E293B').pack(pady=15)

tk.Label(title_frame, text='Enter transaction details to get ML predictions',
         font=modern_font, fg='#CBD5E1', bg='#1E293B').pack()

# ── Input Frame ──
input_frame = tk.Frame(root, bg='white', bd=2, relief='solid', padx=20, pady=20)
input_frame.pack(fill='x', padx=30, pady=(0, 20))

# Dropdown options
store_options = ['Supermarket', 'Hypermarket', 'Convenience']
cat_options = ['Staples', 'Snacks', 'Beverages', 'Personal', 'Household', 'Bakery', 'Canned']
pay_options = ['Cash', 'Credit Card', 'E-Wallet', 'GCash']
day_options = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']

def add_field(parent, label, row, col, widget):
    tk.Label(parent, text=label, font=bold_font, bg='white', fg='#374151').grid(row=row, column=col, sticky='w', padx=10, pady=8)
    widget.grid(row=row, column=col+1, padx=10, pady=8, sticky='ew')

# Numeric entries
entry_qty = tk.Entry(input_frame, width=20, font=modern_font, relief='flat', bd=1, bg='#F1F5F9')
entry_price = tk.Entry(input_frame, width=20, font=modern_font, relief='flat', bd=1, bg='#F1F5F9')
entry_discount = tk.Entry(input_frame, width=20, font=modern_font, relief='flat', bd=1, bg='#F1F5F9')
entry_month = tk.Entry(input_frame, width=20, font=modern_font, relief='flat', bd=1, bg='#F1F5F9')
var_weekend = tk.IntVar()

# Dropdowns
combo_store = ttk.Combobox(input_frame, values=store_options, width=18, state='readonly', font=modern_font)
combo_cat = ttk.Combobox(input_frame, values=cat_options, width=18, state='readonly', font=modern_font)
combo_cust = ttk.Combobox(input_frame, values=['Member','Normal'], width=18, state='readonly', font=modern_font)
combo_gender = ttk.Combobox(input_frame, values=['Male','Female'], width=18, state='readonly', font=modern_font)
combo_pay = ttk.Combobox(input_frame, values=pay_options, width=18, state='readonly', font=modern_font)
combo_day = ttk.Combobox(input_frame, values=day_options, width=18, state='readonly', font=modern_font)

# Set defaults
for combo, default in [(combo_store, 'Supermarket'), (combo_cat, 'Staples'), (combo_cust, 'Member'), (combo_gender, 'Male'), (combo_pay, 'Cash'), (combo_day, 'Monday')]:
    combo.set(default)

entry_qty.insert(0, '10')
entry_price.insert(0, '150')
entry_discount.insert(0, '10')
entry_month.insert(0, '6')

# Layout inputs
add_field(input_frame, 'Quantity:', 0, 0, entry_qty)
add_field(input_frame, 'Unit Price (PHP):', 1, 0, entry_price)
add_field(input_frame, 'Discount (%):', 2, 0, entry_discount)
add_field(input_frame, 'Month (1-12):', 3, 0, entry_month)
add_field(input_frame, 'Store Type:', 0, 2, combo_store)
add_field(input_frame, 'Product Category:', 1, 2, combo_cat)
add_field(input_frame, 'Customer Type:', 2, 2, combo_cust)
add_field(input_frame, 'Gender:', 3, 2, combo_gender)
add_field(input_frame, 'Payment:', 4, 2, combo_pay)
add_field(input_frame, 'Day of Week:', 4, 0, combo_day)

tk.Checkbutton(input_frame, text='Weekend?', variable=var_weekend, bg='white', font=modern_font, fg='#374151').grid(row=5, column=0, padx=10, pady=10, sticky='w')

# Predict button
predict_button = tk.Button(root, text='Get Predictions from All 5 Models',
                           command=predict_all, font=bold_font,
                           bg='#3B82F6', fg='white', padx=30, pady=12,
                           relief='flat', cursor='hand2', activebackground='#2563EB')
predict_button.pack(pady=20)

# ── Results Frame ──
results_frame = tk.Frame(root, bg='white', bd=2, relief='solid', padx=20, pady=20)
results_frame.pack(fill='x', padx=30, pady=(0, 20))

tk.Label(results_frame, text='Model Predictions', font=bold_font, bg='white', fg='#1F2937').grid(row=0, column=0, columnspan=2, pady=10)

labels = {}
for i, (model_name, var_name) in enumerate([('Linear Regression', 'lbl_lr'), ('Logistic Regression', 'lbl_log'),
                                           ('Decision Tree', 'lbl_dt'), ('Random Forest', 'lbl_rf'), ('Neural Network', 'lbl_nn')]):
    tk.Label(results_frame, text=model_name + ':', font=modern_font, bg='white', fg='#6B7280').grid(row=i + 1, column=0, sticky='w', padx=10, pady=5)
    lbl = tk.Label(results_frame, text='—', font=modern_font, bg='white', fg='#1F2937', width=30, anchor='w')
    lbl.grid(row=i + 1, column=1, sticky='w', padx=10, pady=5)
    labels[var_name] = lbl

lbl_lr = labels['lbl_lr']
lbl_log = labels['lbl_log']
lbl_dt = labels['lbl_dt']
lbl_rf = labels['lbl_rf']
lbl_nn = labels['lbl_nn']

root.mainloop()
