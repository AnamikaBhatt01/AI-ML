# ==============================
# 1️⃣ Install Required Libraries
# ==============================
!pip install pulp ortools lightgbm pandas numpy tabulate matplotlib networkx scikit-learn seaborn

# ==============================
# 2️⃣ Imports
# ==============================
import pandas as pd
import numpy as np
from pulp import LpMaximize, LpProblem, LpVariable, lpSum
from ortools.sat.python import cp_model
import networkx as nx
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error
from tabulate import tabulate
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# 3️⃣ Generate Realistic Synthetic Data
# ==============================
np.random.seed(42)

stations = ['S'+str(i) for i in range(1,11)]  # 10 stations
trains = ['T'+str(i) for i in range(1,21)]   # 20 trains

train_types = np.random.choice(['passenger','express','freight'], len(trains))
capacities = np.random.randint(100,300,len(trains))
train_df = pd.DataFrame({'train_id':trains,'train_type':train_types,'capacity':capacities})

schedule_data = []
for t, ttype in zip(trains, train_types):
    seq = 1
    base_time = np.random.randint(0,4)
    prev_delay = 0
    for s in stations:
        if ttype=='express':
            delay = int(prev_delay*0.4 + np.random.randint(0,5))
        elif ttype=='passenger':
            delay = int(prev_delay*0.5 + np.random.randint(0,10))
        else:  # freight
            delay = int(prev_delay*0.6 + np.random.randint(0,15))
        schedule_data.append({'train_id':t,
                              'station_id':s,
                              'train_type':ttype,
                              'scheduled_arrival': base_time + seq*2,
                              'scheduled_departure': base_time + seq*2 + 1,
                              'sequence': seq,
                              'prev_delay': prev_delay,
                              'actual_delay': delay})
        prev_delay = delay
        seq += 1
schedule_df = pd.DataFrame(schedule_data)

# ==============================
# 4️⃣ Feature Generation for LightGBM
# ==============================
feature_df = schedule_df.copy()
feature_df['weather'] = np.random.choice(['sunny','rainy','foggy'], len(feature_df))
feature_df['holiday'] = np.random.randint(0,2,len(feature_df))
feature_df['day_of_week'] = np.random.randint(0,7,len(feature_df))
for i in range(1,11):
    feature_df[f'feature_{i}'] = np.random.rand(len(feature_df))

features = ['prev_delay','holiday','day_of_week'] + [f'feature_{i}' for i in range(1,11)] + ['weather']
X = feature_df[features]
y = feature_df['actual_delay']

# Label Encode categorical
categorical_cols = ['weather']
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

# ==============================
# 5️⃣ Train LightGBM Model
# ==============================
lgb_model = lgb.LGBMRegressor(n_estimators=200)
lgb_model.fit(X, y)
y_pred = lgb_model.predict(X)

# Add predicted delay to DataFrame (Key fix for heatmap)
feature_df['predicted_delay'] = y_pred

# Accuracy
r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)
print(f"\nLightGBM R² Score: {r2:.2f}, MAE: {mae:.2f} hours\n")

# ==============================
# 6️⃣ Dynamic Routing Graph with fallback
# ==============================
G = nx.DiGraph()
edges = [(stations[i], stations[i+1], 5+np.random.randint(0,3)) for i in range(len(stations)-1)]
G.add_weighted_edges_from(edges)
G.add_weighted_edges_from([('S1','S3',8), ('S2','S4',6), ('S5','S10',7)])  # extra connections

adjusted_paths = {}
for t in trains:
    delay_avg = np.mean([y_pred[i] for i,row in feature_df.iterrows() if row['train_id']==t])
    if delay_avg > 8:
        G_temp = G.copy()
        if G_temp.has_edge('S5','S6'):
            G_temp.remove_edge('S5','S6')
        try:
            adjusted_paths[t] = nx.dijkstra_path(G_temp, 'S1','S10', weight='weight')
        except nx.NetworkXNoPath:
            adjusted_paths[t] = nx.dijkstra_path(G, 'S1','S10', weight='weight')  # fallback
    else:
        adjusted_paths[t] = nx.dijkstra_path(G, 'S1','S10', weight='weight')

# ==============================
# 7️⃣ ILP: Conflict Handling
# ==============================
prob = LpProblem("Train_Throughput_Conflict", LpMaximize)
x = LpVariable.dicts("train_at_station", ((t,s) for t in trains for s in stations), 0,1,cat='Binary')

total_pred_delay = lpSum([x[t,s]*y_pred[i] for i,(t2,s2) in enumerate(zip(feature_df['train_id'],feature_df['station_id'])) if t2==t])
prob += lpSum([x[t,s] for t in trains for s in stations]) - 0.05*total_pred_delay

for s in stations:
    prob += lpSum([x[t,s] for t in trains]) <= 1

prob.solve()

# ==============================
# 8️⃣ CP: Scheduling
# ==============================
model = cp_model.CpModel()
start_times = {}
for idx,row in feature_df.iterrows():
    t = row['train_id']
    s = row['station_id']
    sched = row['scheduled_arrival']
    pred_delay = int(round(y_pred[idx]))
    start_times[(t,s)] = model.NewIntVar(sched, sched+pred_delay+5, f'start_{t}_{s}')

for t in trains:
    for i in range(len(stations)-1):
        model.Add(start_times[(t,stations[i+1])] >= start_times[(t,stations[i])])

solver = cp_model.CpSolver()
solver.Solve(model)

# ==============================
# 9️⃣ Tabular Output
# ==============================
output_table = []
for idx,row in feature_df.iterrows():
    t = row['train_id']
    s = row['station_id']
    output_table.append([
        t,
        s,
        round(y_pred[idx],2),
        row['actual_delay'],
        adjusted_paths[t],
        solver.Value(start_times[(t,s)]),
        row['scheduled_departure']
    ])
print(tabulate(output_table, headers=['Train','Station','Predicted Delay','Actual Delay','Adjusted Path','CP Start Time','Scheduled Departure'],tablefmt='grid'))

# ==============================
# 🔟 Routes Heatmap
# ==============================
heatmap_data = pd.pivot_table(feature_df, values='predicted_delay', index='train_id', columns='station_id')

plt.figure(figsize=(14,8))
sns.heatmap(heatmap_data, annot=True, fmt=".1f", cmap='Reds')
plt.title('Train Routes Heatmap (Predicted Delays)')
plt.xlabel('Stations')
plt.ylabel('Trains')
plt.show()
