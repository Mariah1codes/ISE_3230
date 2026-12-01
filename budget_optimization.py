import pandas as pd
import numpy as np
import gurobipy as gp
from gurobipy import GRB

# Dataset
df = pd.read_excel("/Users/mariahfrancis/Downloads/archive-2/satisfaction.xlsx",
sheet_name = "satisfaction_v2")

# Age groups
age_labels = ["Under 18", "18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"]

# Satisfaction probabilities
p = [0.4284, 0.4607, 0.4628, 0.5773, 0.6647, 0.6174, 0.4343, 0.2875]

# Age groups bins
age_bins = [-float("inf"), 17, 24, 34, 44, 54, 64, 74, float("inf")]

df["age_group"] = pd.cut(df["Age"], bins = age_bins, labels = age_labels)

# Available passengers
group_data = (df.groupby("age_group", observed = False)
.size()
.reindex(age_labels))

N = group_data.astype(int).tolist()

# Variables
B = 40000
c = 1

# Model
model = gp.Model("Airline_Advertising")

# Decision variables
x = model.addVars(
  8,
  lb = 0,
  ub = N,
  vtype = GRB.INTEGER,
  name = "x"
  )
  
  # Objective function
  model.setObjective(gp.quicksum(p[i] * x[i] for i in range(8)), GRB.MAXIMIZE)
  
  # Budget constraint
  model.addConstr(gp.quicksum(c * x[i] for i in range(8)) <= B, name = "Budget")
  
  # Solve optimization model
  model.optimize()
  
  # Results
if model.Status == GRB.OPTIMAL:
    print("\nOPTIMAL ADVERTISING ALLOCATION")

    for i in range(8):
        targeted = int(round(x[i].X))
        expected = p[i] * targeted
        print(
            age_labels[i],
            "| Available:", N[i],
            "| Probability:", p[i],
            "| Targeted:", targeted,
            "| Expected Satisfied:", round(expected, 0)
        )

    total_targeted = sum(int(round(x[i].X)) for i in range(8))

    print("\nTOTAL RESULTS")
    print("Available Passengers:", sum(N))
    print("Customers Targeted:", total_targeted)
    print("Budget Used:", total_targeted * c)
    print("Expected Satisfied Customers:", round(model.ObjVal, 0))

else:
    print("No optimal solution found. Gurobi status:", model.Status)
